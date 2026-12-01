# -*- coding: UTF-8 -*-
import json
import os
import copy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import config, config_path, config_model
from dataset import NoduleData
from utils import Metric


class GradCAMHook:

    def __init__(self, target_layer):
        self.activations = []
        self.gradients = []
        self.handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        index = len(self.activations)
        self.activations.append(output)
        self.gradients.append(None)

        if output.requires_grad:
            output.register_hook(
                lambda grad, index=index: self._save_gradient(index, grad)
            )

    def _save_gradient(self, index, gradient):
        self.gradients[index] = gradient

    def clear(self):
        self.activations.clear()
        self.gradients.clear()

    def remove(self):
        self.handle.remove()


def _safe_file_name(value):
    """避免病例编号中的路径字符影响输出目录。"""
    value = str(value)
    return ''.join(char if char.isalnum() or char in '-_.' else '_' for char in value)


def _sample_id_tail(value):
    """提取 UID 最后一个点号后的结节编号，例如 121...286_2。"""
    value = os.path.basename(str(value))
    if value.lower().endswith('.npy'):
        value = value[:-4]
    return _safe_file_name(value.rsplit('.', 1)[-1])


def _save_gradcam_outputs(
    image,
    cam,
    output_dir,
    sample_id_tail,
    output_size=512
):
    """分别保存纯 CT 和 Grad-CAM Overlay，不保存单独热力图。"""
    if output_size <= 0:
        raise ValueError('Grad-CAM output size must be positive.')

    # 仅放大保存图像，不改变模型输入及 Grad-CAM 的计算结果。
    image = F.interpolate(
        image[None, None].float(),
        size=(output_size, output_size),
        mode='bilinear',
        align_corners=False
    )[0, 0]
    cam = F.interpolate(
        cam[None, None].float(),
        size=(output_size, output_size),
        mode='bilinear',
        align_corners=False
    )[0, 0]

    image = image.detach().cpu().float().numpy()
    cam = cam.detach().cpu().float().numpy()

    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    heatmap = plt.get_cmap('jet')(cam)[..., :3]
    image_rgb = np.repeat(image[..., None], 3, axis=-1)
    # 不设置注意力阈值；降低热力图权重以保留更多 CT 细节。
    overlay = np.clip(0.7 * image_rgb + 0.3 * heatmap, 0.0, 1.0)

    plt.imsave(
        os.path.join(output_dir, 'ct--{}.png'.format(sample_id_tail)),
        image,
        cmap='gray',
        vmin=0,
        vmax=1
    )
    plt.imsave(
        os.path.join(output_dir, 'overlay--{}_.png'.format(sample_id_tail)),
        overlay
    )


def _build_gradcam(
    cam_hook,
    output_size,
    batch_size,
    slice_count,
):
    if not cam_hook.activations:
        raise RuntimeError('Grad-CAM target layer did not produce any activation.')
    if any(gradient is None for gradient in cam_hook.gradients):
        raise RuntimeError('Some Grad-CAM activations did not receive gradients.')

    if (
        len(cam_hook.activations) == slice_count
        and all(item.size(0) == batch_size for item in cam_hook.activations)
    ):
        # slice_cnn：编码器逐切片调用 S 次，每项为 [B, C, Hf, Wf]。
        activations = torch.stack(cam_hook.activations, dim=1)
        gradients = torch.stack(cam_hook.gradients, dim=1)
    elif (
        len(cam_hook.activations) == 1
        and cam_hook.activations[0].size(0) == batch_size * slice_count
    ):
        # residual：BasicBlock 在一次调用中把切片并入 batch 维。
        feature_channels, feature_h, feature_w = cam_hook.activations[0].shape[1:]
        activations = cam_hook.activations[0].reshape(
            batch_size,
            slice_count,
            feature_channels,
            feature_h,
            feature_w,
        )
        gradients = cam_hook.gradients[0].reshape_as(activations)
    else:
        activation_shapes = [tuple(item.shape) for item in cam_hook.activations]
        raise RuntimeError(
            'Cannot map Grad-CAM activations to slices: batch_size={}, '
            'slice_count={}, activation_shapes={}'.format(
                batch_size, slice_count, activation_shapes
            )
        )

    weights = gradients.mean(dim=(-2, -1), keepdim=True)
    cam = F.relu((weights * activations).sum(dim=2))

    batch_size, slice_count, feature_h, feature_w = cam.shape
    cam = F.interpolate(
        cam.reshape(batch_size * slice_count, 1, feature_h, feature_w),
        size=output_size,
        mode='bilinear',
        align_corners=False,
    ).reshape(batch_size, slice_count, *output_size)

    # 每张直接输入 CNN 的二维切片独立归一化，避免中心切片的响应被
    # 其他切片上更大的响应值压缩成接近全零。
    cam_min = cam.flatten(2).min(dim=2).values[:, :, None, None]
    cam_max = cam.flatten(2).max(dim=2).values[:, :, None, None]
    return (cam - cam_min) / (cam_max - cam_min + 1e-8)


def TestGraph(args, workbook, fold=1):
    teacher_only = getattr(args, 'teacher_only', False)
    if teacher_only and args.graph_model not in ('Transformer', 'kmgnn'):
        raise ValueError(
            '--teacher_only is supported only for Transformer/kmgnn.'
        )
    use_cuda = config['device'].startswith('cuda') and torch.cuda.is_available()
    image_encoder_suffix = (
        '' if args.image_encoder == 'slice_cnn'
        else '_image_encoder_' + args.image_encoder
    )
    device = torch.device(
        "cuda:{}".format(args.gpu[0]) if use_cuda else "cpu"
    )
    if use_cuda:
        torch.cuda.set_device(device)

    if args.cross_validation:
        model_name = os.path.join('fold' + str(fold),
                                  'multimodal_' + str(config_model['multimodal']) +
                                  '_multi_hierarchical_' + str(config_model['multi_hierarchical']) +
                                  '_multitask_' + str(config_model['multitask']),
                                  'src_vocab_size_' + str(config_model['src_vocab_size']) +
                                  '_n_backbone_layers_' + str(config_model['n_backbone_layers']) +
                                  '_d_edge_' + str(config_model['d_edge']) +
                                  '_dist_range_' + str(config_model['dist_range']) +
                                  '_d_multimodal_' + (str(config_model['d_multimodal']) if config_model['multimodal'] else 'False') +
                                  '_n_neighbors_' + (str(config_model['n_neighbors']) if config_model['multi_hierarchical'] else 'False') +
                                  '_n_layers_' + str(config_model['n_layers']) +
                                  '_n_batch_layers' + str(config_model['n_batch_layers'])
                                  + '_batch_size_' + str(config['batch_size'])
                                  + image_encoder_suffix)
    else:
        model_name = os.path.join('split' + str(fold),
                                  'multimodal_' + str(config_model['multimodal']) +
                                  '_multi_hierarchical_' + str(config_model['multi_hierarchical']) +
                                  '_multitask_' + str(config_model['multitask']),
                                  'src_vocab_size_' + str(config_model['src_vocab_size']) +
                                  '_n_backbone_layers_' + str(config_model['n_backbone_layers']) +
                                  '_d_edge_' + str(config_model['d_edge']) +
                                  '_dist_range_' + str(config_model['dist_range']) +
                                  '_d_multimodal_' + (str(config_model['d_multimodal']) if config_model['multimodal'] else 'False') +
                                  '_n_neighbors_' + (str(config_model['n_neighbors']) if config_model['multi_hierarchical'] else 'False') +
                                  '_n_layers_' + str(config_model['n_layers']) +
                                  '_n_batch_layers' + str(config_model['n_batch_layers'])
                                  + '_batch_size_' + str(config['batch_size'])
                                  + image_encoder_suffix)
    # 加载测试集数据。test_lc021=True 时，使用 LIDC 的 split 和数据路径读取独立测试划分。
    eval_args = copy.copy(args)
    if args.test_lc021:
        eval_args.dataset = args.dataset
    split_dataset = eval_args.dataset
    if args.cross_validation:
        split_file = "split" + str(args.split) + ".json"
    else:
        split_file = "split" + str(fold) + ".json"

    with open(os.path.join(config_path[split_dataset]['path_split'], split_file), 'r') as f:
        split = json.load(f)
    data_test = NoduleData(eval_args, split['test'], transform=None)

    test_loader = DataLoader(data_test, batch_size=config['batch_size'], shuffle=False, num_workers=config['num_workers'])
    from models.mugat_kd import Transformer as classify_model
    target_model = classify_model(
        src_vocab_size=config_model['src_vocab_size'],
        n_backbone_layers=config_model['n_backbone_layers'],
        n_feat=config_path[eval_args.dataset]['n_feat'],
        d_edge=config_model['d_edge'],
        d_multimodal=config_model['d_multimodal'],
        dist_range=config_model['dist_range'],
        image_encoder=args.image_encoder,
    )

    checkpoint_suffix = '_teacher_only' if teacher_only else ''
    checkpoint_path = os.path.join(
        args.path_model,
        model_name,
        args.graph_model + args.model_name + checkpoint_suffix + '.pt'
    )
    checkpoint = torch.load(checkpoint_path,
                            map_location=torch.device('cpu'))
    state_dict = checkpoint['state_dict']
    unParalled_state_dict = {}
    for key in state_dict.keys():
        unParalled_state_dict[key.replace("module.", "")] = state_dict[key]

    model_state = target_model.state_dict()
    compatible_state_dict = {}
    skipped_keys = []
    for key, value in unParalled_state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible_state_dict[key] = value
        else:
            skipped_keys.append(key)

    target_model.load_state_dict(compatible_state_dict, strict=False)
    if skipped_keys:
        print("Skipped incompatible checkpoint keys:", skipped_keys)

    save_attention_requested = getattr(args, 'save_attention', True)
    attention_enabled = (
        save_attention_requested
        and args.graph_model in ('Transformer', 'kmgnn')
        and not teacher_only
    )
    if save_attention_requested and teacher_only:
        print('Student/teacher attention export is disabled in teacher-only test mode.')
    if save_attention_requested and not attention_enabled and not teacher_only:
        print(
            'A_img/A_mm saving is only supported for Transformer/kmgnn; '
            'attention saving is disabled for {}.'.format(args.graph_model)
        )

    # A_mm 必须来自训练蒸馏实际使用的冻结教师，而不是最终学生
    # checkpoint 中已经停止更新的内部教师分支。
    teacher_attention_model = None
    if attention_enabled and not config['only_img']:
        teacher_checkpoint_path = os.path.join(
            args.path_model,
            model_name,
            args.graph_model + args.model_name
            + '_best_before_{}.pt'.format(config['teacher_freeze_epoch'])
        )
        if not os.path.exists(teacher_checkpoint_path):
            raise FileNotFoundError(
                'Frozen teacher checkpoint for A_mm was not found: {}'.format(
                    teacher_checkpoint_path
                )
            )
        teacher_checkpoint = torch.load(
            teacher_checkpoint_path,
            map_location=torch.device('cpu')
        )
        teacher_state_dict = {
            key.replace('module.', ''): value
            for key, value in teacher_checkpoint['state_dict'].items()
        }
        teacher_attention_model = copy.deepcopy(target_model)
        teacher_attention_model.load_state_dict(
            teacher_state_dict,
            strict=True
        )
        teacher_attention_model.to(device)
        teacher_attention_model.eval()
        for parameter in teacher_attention_model.parameters():
            parameter.requires_grad_(False)

    target_model.to(device)

    gradcam_enabled = getattr(args, 'gradcam', False)
    if use_cuda and len(args.gpu) > 1:
        if gradcam_enabled:
            # 同一个 hook 在 DataParallel 的多个副本上执行时，特征图会分散在不同 GPU，
            # 无法可靠保持病例和切片顺序。Grad-CAM 测试固定使用主 GPU。
            print('Grad-CAM test uses only GPU {}.'.format(args.gpu[0]))
        else:
            target_model = nn.DataParallel(target_model, device_ids=args.gpu)

    metric = Metric(config['threshold'])
    result = []
    prediction_rows = []

    cam_hook = None
    gradcam_root = None
    attention_root = None
    if attention_enabled:
        attention_root = os.path.join(
            args.path_model,
            model_name,
            'attention'
        )
        os.makedirs(attention_root, exist_ok=True)

    if gradcam_enabled:
        base_model = (
            target_model.module
            if isinstance(target_model, nn.DataParallel)
            else target_model
        )
        try:
            if base_model.Encoder.image_encoder == 'slice_cnn':
                target_layer = base_model.Encoder.src_emb_x.conv_3
            elif base_model.Encoder.image_encoder == 'residual':
                # 第二个 BasicBlock 的最后一个空间卷积，输出为 [B*S,C,H,W]。
                target_layer = base_model.Encoder.src_emb_x[-1].conv2
            else:
                raise ValueError(
                    'Unsupported image encoder for Grad-CAM: {}'.format(
                        base_model.Encoder.image_encoder
                    )
                )
        except (AttributeError, IndexError) as error:
            raise RuntimeError(
                'No Grad-CAM target layer is defined for image encoder {}.'.format(
                    args.image_encoder
                )
            ) from error

        cam_hook = GradCAMHook(target_layer)
        gradcam_root = os.path.join(args.path_model, model_name, 'gradcam')
        os.makedirs(gradcam_root, exist_ok=True)

    target_model.eval()
    gradient_context = torch.enable_grad() if gradcam_enabled else torch.no_grad()
    try:
        with gradient_context:
            for batch_ndx, batch_data in enumerate(test_loader):
                if gradcam_enabled:
                    cam_hook.clear()
                    target_model.zero_grad(set_to_none=True)

                ids = batch_data['id']
                nodule = batch_data['nodule'].float().to(device)
                # [B, X, Y, Z] -> [B, Z, X, Y]，因此 slices_x[:, 16]
                # 就是原始体数据的 [:, :, 16]。
                
                slices_x = nodule.permute(0, 3, 1, 2).contiguous()
                feature = batch_data['feature'].to(device)
                y = batch_data['label'].long().to(device)

                A_img = None
                A_mm = None
                if teacher_only:
                    teacher_outputs = target_model(
                        slices_x,
                        y,
                        feature,
                        is_struct=config['is_struct'],
                        epoch=0,
                        only_img=False,
                        return_teacher_outputs=True,
                        return_teacher_heatmap=False
                    )
                    pred = teacher_outputs['logits']
                elif attention_enabled:
                    pred, A_img = target_model(
                        slices_x,
                        y,
                        feature,
                        is_struct=config['is_struct'],
                        epoch=0,
                        only_img=True,
                        return_student_attention=True
                    )
                    if teacher_attention_model is not None:
                        with torch.no_grad():
                            teacher_outputs = teacher_attention_model(
                                slices_x,
                                y,
                                feature,
                                is_struct=config['is_struct'],
                                epoch=config['teacher_freeze_epoch'],
                                only_img=False,
                                return_teacher_outputs=True,
                                return_teacher_heatmap=False
                            )
                        A_mm = teacher_outputs['slice_attention']
                else:
                    pred, mid3, loss = target_model(
                        slices_x,
                        y,
                        feature,
                        is_struct=config['is_struct'],
                        epoch=30,
                        only_img=config['only_img']
                    )
                pred_label = torch.argmax(pred, dim=1)
                score = torch.softmax(pred, dim=1)[:, 1]




                if gradcam_enabled:
                    # 对每个样本的预测类别 logit 求梯度，解释模型当前的分类决定。
                    target_score = pred.gather(1, pred_label.unsqueeze(1)).sum()
                    target_score.backward()
                    cams = _build_gradcam(
                        cam_hook,
                        slices_x.shape[-2:],
                        batch_size=slices_x.size(0),
                        slice_count=slices_x.size(1),
                    ).detach()
                    cam_hook.clear()
                score = score.detach()

                metric.update(y.tolist(), pred_label.tolist(), score.tolist())
                for sample_index, (
                    sample_id, true_label, positive_score, predicted_label
                ) in enumerate(zip(
                    ids,
                    y.detach().cpu().tolist(),
                    score.detach().cpu().tolist(),
                    pred_label.detach().cpu().tolist(),
                )):
                    prediction_rows.append({
                        "id": sample_id,
                        "label": true_label,
                        "score": positive_score,
                        "pred_label": predicted_label,
                    })

                    if attention_enabled:
                        attention_sample_dir = os.path.join(
                            attention_root,
                            _safe_file_name(sample_id)
                        )
                        os.makedirs(attention_sample_dir, exist_ok=True)
                        sample_tail = _sample_id_tail(sample_id)
                        np.save(
                            os.path.join(
                                attention_sample_dir,
                                'A_img--{}.npy'.format(sample_tail)
                            ),
                            A_img[sample_index].detach().cpu().numpy().astype(
                                np.float32,
                                copy=False
                            )
                        )
                        if A_mm is not None:
                            np.save(
                                os.path.join(
                                    attention_sample_dir,
                                    'A_mm--{}.npy'.format(sample_tail)
                                ),
                                A_mm[sample_index].detach().cpu().numpy().astype(
                                    np.float32,
                                    copy=False
                                )
                            )

                    if gradcam_enabled:
                        sample_dir = os.path.join(
                            gradcam_root, _safe_file_name(sample_id)
                        )
                        os.makedirs(sample_dir, exist_ok=True)
                        # 分别输出中心 CT 切片和 Overlay，不保存单独 Grad-CAM 图。
                        slice_index = slices_x.size(1) // 2
                        _save_gradcam_outputs(
                            slices_x[sample_index, slice_index],
                            cams[sample_index, slice_index],
                            sample_dir,
                            _sample_id_tail(sample_id),
                            output_size=getattr(args, 'gradcam_size', 512),
                        )

                if gradcam_enabled:
                    print(
                        'CT/Overlay batch {}/{} saved to {}'.format(
                            batch_ndx + 1, len(test_loader), gradcam_root
                        )
                    )
    finally:
        if cam_hook is not None:
            cam_hook.remove()

    metric_values = metric.get_metric()
    result = [metric.get_auc()] + metric_values
    metric_names = [
        'auc',
        'accuracy',
        'recall',
        'specificity',
        'precision',
        'f1',
    ]
    metric_result = {
        name: float(value)
        for name, value in zip(metric_names, result)
    }
    print(
        '{} test metrics: {}'.format(
            'Teacher-only' if teacher_only else 'Student',
            metric_result
        )
    )

    if teacher_only:
        metrics_path = os.path.join(
            args.path_model,
            model_name,
            'teacher_only_test_metrics.json'
        )
        with open(metrics_path, 'w', encoding='utf-8') as file:
            json.dump(metric_result, file, indent=2)
        print('Saved teacher-only test metrics:', metrics_path)
    if args.saveresult:

        if args.cross_validation == True:
            worksheet = workbook.add_sheet("fold" + str(fold))
        else:
            worksheet = workbook.add_sheet("test")

        worksheet.write(0, 0, label="编号")
        worksheet.write(0, 1, label="真实标签")
        worksheet.write(0, 2, label="预测score")
        worksheet.write(0, 3, label="预测标签")

        for row_idx, row in enumerate(prediction_rows, start=1):
            worksheet.write(row_idx, 0, label=row["id"])
            worksheet.write(row_idx, 1, label=row["label"])
            worksheet.write(row_idx, 2, label=row["score"])
            worksheet.write(row_idx, 3, label=row["pred_label"])

        # 保存
        prediction_suffix = '_teacher_only' if teacher_only else ''
        workbook.save(
            os.path.join(
                args.path_model,
                model_name,
                'prediction_' + args.model + '_' + args.graph_model
                + prediction_suffix + '.xls'
            )
        )
    return result
