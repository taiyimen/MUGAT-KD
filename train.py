import json
import os
import sys
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from config import config, config_path, config_model
from dataset import NoduleData
from utils import AverageMeter, Metric
import transforms
# import torchvision.transforms as transforms
from torch.utils.data import WeightedRandomSampler
import pprint

def TrainGraph(args, fold=0):
    teacher_only = getattr(args, 'teacher_only', False)
    num_epochs = getattr(args, 'epochs', config['epoch'])
    if num_epochs <= 0:
        raise ValueError('--epochs must be a positive integer.')
    if teacher_only and args.graph_model not in ('Transformer', 'kmgnn'):
        raise ValueError(
            '--teacher_only is supported only for Transformer/kmgnn.'
        )
    print('[Training configuration]')
    for arg in vars(args):
        print(arg, getattr(args, arg))

    print('[General configuration]')
    pprint.pprint(config)

    print('[path configuration]')
    pprint.pprint(config_path[args.dataset])

    print('[Model configuration]')
    pprint.pprint(config_model)
    # 旧编码器沿用原 checkpoint 目录；新编码器使用独立目录，避免权重混用。
    image_encoder_suffix = (
        '' if args.image_encoder == 'slice_cnn'
        else '_image_encoder_' + args.image_encoder
    )
    use_cuda = config['device'].startswith('cuda') and torch.cuda.is_available()
    device = torch.device(
        "cuda:{}".format(args.gpu[0]) if use_cuda else "cpu"
    )
    if use_cuda:
        torch.cuda.set_device(device)
    # 加载训练集和验证集数据
    if 'unbalance' not in args.dataset:
        if args.cross_validation:
            with open(os.path.join(config_path[args.dataset]['path_split'], "split" + str(args.split) + ".json"), 'r') as f:
                split = json.load(f)
        else:
            with open(os.path.join(config_path[args.dataset]['path_split'], "split" + str(fold) + ".json"), 'r') as f:
                split = json.load(f)
    else:
        with open(os.path.join(config_path[args.dataset]['path_split'],
                               "split" + str(args.split) + "_" + args.dataset.split('_')[1] + ".json"), 'r') as f:
            split = json.load(f)
    padding = [4, 6, 8]
    angle = [90, 180, 270]
    if not args.offline_aug:
        transform=transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomZFlip(),
                                            transforms.RandomYFlip(), transforms.TransverseSection(),
                                            transforms.SagittalSection(),
                                            transforms.RandomCrop(32, padding=np.random.choice(padding, 1)[0]),
                                            transforms.RandomRotation(np.random.choice(angle, 1)[0])])
    else:
        transform = None

    from models.mugat_kd import Transformer as classify_model
    target_model = classify_model(
        src_vocab_size=config_model['src_vocab_size'],
        n_backbone_layers=config_model['n_backbone_layers'],
        n_feat=config_path[args.dataset]['n_feat'],
        d_edge=config_model['d_edge'],
        d_multimodal=config_model['d_multimodal'],
        dist_range=config_model['dist_range'],
        image_encoder=args.image_encoder,
    )
    if args.cross_validation == False:
        data_train = NoduleData(args, split['train'], transform=transform)
        data_val = NoduleData(args, split['val'], transform=None)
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
                                  '_n_batch_layers' + str(config_model['n_batch_layers']) +
                                  '_batch_size_' + str(config['batch_size']) +
                                  image_encoder_suffix)
    else:
        datatra = []
        for i in range(1, args.cross_validation_num + 1):
            if i == fold:
                val = split['fold' + str(i)]
                dataval = [i for i in val if 'aug' not in i]
                # datatra = datatra + (split['fold' + str(i)])
            else:
                datatra = datatra + (split['fold' + str(i)])
        data_train = NoduleData(args, datatra, transform=transform)
        data_val = NoduleData(args, dataval, transform=None)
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
                                  '_n_batch_layers' + str(config_model['n_batch_layers']) +
                                  '_batch_size_' + str(config['batch_size']) +
                                  image_encoder_suffix)
    if args.cross_validation:

        weights_train = [
            1 if sam['label'] == 0 else config_path[args.dataset]['sample_weight']
            for sam in data_train
        ]
        sampler_train = WeightedRandomSampler(weights_train,
                                              num_samples=(config_path[args.dataset]['sample_count_train'] // config['batch_size']) * config['batch_size'], replacement=True)
        # weights_val = [config_path[args.dataset]['sample_weight'] if sam['label'] == 0 else 1 for sam in data_val]
        # sampler_val = WeightedRandomSampler(weights_val,
        #                                     num_samples=(config_path[args.dataset]['sample_count_val'] // config['batch_size']) * config['batch_size'], replacement=True)
        sampler_val = None
        shuffle_val = False
        shuffle_train = False
    else:
        weights_train = [config_path[args.dataset]['sample_weight'] if sam['label'] == 0 else 1 for sam in data_train]
        sampler_train = WeightedRandomSampler(weights_train,
                                              num_samples=(config_path[args.dataset]['sample_count_train'] // config['batch_size']) * config['batch_size'], replacement=True)
        shuffle_train = False
        sampler_val = None
        shuffle_val = True
    train_loader = DataLoader(data_train, batch_size=config['batch_size'], shuffle=False, sampler=sampler_train,
                              num_workers=config['num_workers'])
    val_loader = DataLoader(data_val, batch_size=config['batch_size'], shuffle=False, sampler=sampler_val,
                            num_workers=config['num_workers'])
    data_test = NoduleData(args, split['test'], transform=None)
    test_loader = DataLoader(data_test, batch_size=config['batch_size'], shuffle=False, num_workers=config['num_workers'])
    target_model.to(device)
    # target_model = nn.DataParallel(target_model, device_ids=args.gpu)

    ##################################################################################################
    # criterion and optimizer
    if args.LossFunction == "BCELoss":
        criterion = nn.BCELoss()
    else:
        criterion = nn.CrossEntropyLoss()

    # for name, para in target_model.named_parameters():
    #     # 除最后的全连接层外，其他权重全部冻结
    #     if "feat_projection" not in name:
    #         para.requires_grad_(False)
    #         # 或者 para.requires_grad = False
    # pg = [p for p in target_model.parameters() if p.requires_grad]

    if args.optimizer == "Adam":
        optimizer = torch.optim.Adam(target_model.parameters(), args.lr, weight_decay=args.weightdecay)
    else:
        optimizer = torch.optim.SGD(target_model.parameters(), args.lr, momentum=0.9, weight_decay=args.weightdecay,
                                    nesterov=False)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.05)
    soft_func = nn.Softmax(dim=1)
    # sigmoid=nn.Sigmoid()
    ###################################################################################################
    # train the model
    metric_train = Metric(config['threshold'])
    metric_mid_tra = Metric(config['threshold'])
    metric_mid_val = Metric(config['threshold'])
    metric_mid = Metric(config['threshold'])
    metric_val = Metric(config['threshold'])
    train_loss = AverageMeter()
    val_loss = AverageMeter()
    initial_epoch = 0
    best = 0
    best_before_teacher_freeze = float('-inf')
    teacher_freeze_epoch = config['teacher_freeze_epoch']
    mask_distill_epoch = config['mask_distill_epoch']
    early_stop = 0
    save_epoch = 0
    teacher_model = None
    model_dir = os.path.join(args.path_model, model_name)
    teacher_checkpoint = os.path.join(
        model_dir,
        args.graph_model + args.model_name
        + "_best_before_{}.pt".format(teacher_freeze_epoch)
    )

    def get_frozen_teacher_outputs(
        slices_x,
        y,
        feature,
        epoch,
        need_heatmap=False
    ):
        if (
            epoch < teacher_freeze_epoch
            or teacher_model is None
            or config['only_img']
        ):
            return None

        if need_heatmap:
            # The checkpoint teacher stays in eval mode and all of its parameters
            # remain frozen. Grad-CAM only needs a graph from input to conv_feat.
            teacher_input = slices_x.detach().requires_grad_(True)
            grad_context = torch.enable_grad()
        else:
            teacher_input = slices_x.detach()
            grad_context = torch.no_grad()

        with grad_context:
            teacher_outputs = teacher_model(
                teacher_input,
                y,
                feature,
                is_struct=config['is_struct'],
                epoch=epoch,
                only_img=False,
                return_teacher_outputs=True,
                return_teacher_heatmap=need_heatmap
            )
        return {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in teacher_outputs.items()
        }

    checkpoint_suffix = '_teacher_only' if teacher_only else ''
    best_checkpoint = os.path.join(
        model_dir,
        args.graph_model + args.model_name + checkpoint_suffix + '.pt'
    )

    for epoch in range(initial_epoch, num_epochs):
        if (
            not teacher_only
            and epoch == teacher_freeze_epoch
            and not config['only_img']
        ):
            if not os.path.exists(teacher_checkpoint):
                raise FileNotFoundError(
                    "The best checkpoint before epoch {} was not found: {}".format(
                        teacher_freeze_epoch,
                        teacher_checkpoint
                    )
                )
            checkpoint = torch.load(teacher_checkpoint, map_location=device)
            teacher_model = copy.deepcopy(target_model)
            teacher_model.load_state_dict(checkpoint['state_dict'])
            teacher_model.to(device)
            teacher_model.eval()
            for parameter in teacher_model.parameters():
                parameter.requires_grad_(False)
            print(
                "Loaded distillation teacher from epoch {}: {}".format(
                    checkpoint['epoch'] + 1,
                    teacher_checkpoint
                )
            )

        # 训练集
        target_model.train()
        for batch_ndx, batch_data in enumerate(train_loader):
            nodule = batch_data['nodule'].float().to(device)
            slices_x = nodule.permute(0, 3, 1, 2)  
            feature = batch_data['feature'].to(device)
            y = batch_data['label'].long().to(device)
            id = batch_data['id']


            
            if teacher_only:
                teacher_outputs = target_model(
                    slices_x,
                    y,
                    feature,
                    is_struct=config['is_struct'],
                    epoch=epoch,
                    only_img=False,
                    return_teacher_outputs=True,
                    return_teacher_heatmap=False
                )
                pred = teacher_outputs['logits']
                mid3 = pred
                loss = criterion(pred, y)
            else:
                distill_teacher_outputs = get_frozen_teacher_outputs(
                    slices_x,
                    y,
                    feature,
                    epoch,
                    need_heatmap=(
                        epoch >= mask_distill_epoch
                        and config['is_struct']
                    )
                )

                pred,mid3,loss = target_model(
                    slices_x,
                    y,
                    feature,
                    is_struct=config['is_struct'],
                    epoch=epoch,
                    only_img=config['only_img'],
                    distill_teacher_outputs=distill_teacher_outputs
                )
            
            pred_label = torch.argmax(pred, dim=1)          
            score = torch.softmax(pred, dim=1)[:, 1]
            metric_train.update(y.tolist(), pred_label.tolist(), score.tolist())
            if not config['only_img'] and not teacher_only:
                pred_mid = torch.argmax(mid3, dim=1)          
                score_mid = torch.softmax(mid3, dim=1)[:, 1]
                metric_mid_tra.update(y.tolist(), pred_mid.tolist(), score_mid.tolist())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss.update(round(loss.item(), 6))  # 存储每个batch的loss
            # print("label pos rate:", y.float().mean().item())
            # print("pred pos rate:", pred_label.float().mean().item())
            # print("score mean/min/max:", score.mean().item(), score.min().item(), score.max().item())

        if (epoch + 1) % 1 == 0:
            print('==========' * 4)
            train_auc = metric_train.get_auc()
            sys.stdout.flush()
            if teacher_only:
                print(
                    "Epoch [{}/{}] teacher_train_loss: {:.6f}, teacher_train_auc: {:.4f}".format(
                        epoch + 1,
                        num_epochs,
                        train_loss.avg,
                        train_auc
                    )
                )
            elif config['only_img']:
                print(
                    "Epoch [{}/{}] train_loss: {:.6f}, train_auc: {:.4f}".format(
                        epoch + 1,
                        num_epochs,
                        train_loss.avg,
                        train_auc
                    )
                )
            else:
                print(
                    "Epoch [{}/{}] train_loss: {:.6f}, train_auc: {:.4f}, train_auc_mid: {:.4f}".format(
                        epoch + 1,
                        num_epochs,
                        train_loss.avg,
                        train_auc,
                        metric_mid_tra.get_auc()
                    )
                )
            sys.stdout.flush()
            train_loss.reset()
            metric_train.reset()
            metric_mid_tra.reset()

        with torch.no_grad():
            target_model.eval()
            val_loss.reset()
            metric_val.reset()
            metric_mid_val.reset()
            # 验证集
            for batch_ndx, batch_data in enumerate(val_loader):
                nodule = batch_data['nodule'].float().to(device)
                slices_x = nodule.permute(0, 3, 1, 2)    
                feature = batch_data['feature'].to(device)
                y = batch_data['label'].long().to(device)
                if teacher_only:
                    teacher_outputs = target_model(
                        slices_x,
                        y,
                        feature,
                        is_struct=config['is_struct'],
                        epoch=epoch,
                        only_img=False,
                        return_teacher_outputs=True,
                        return_teacher_heatmap=False
                    )
                    pred = teacher_outputs['logits']
                    mid3 = pred
                    loss = criterion(pred, y)
                else:
                    distill_teacher_outputs = get_frozen_teacher_outputs(
                        slices_x, y, feature, epoch
                    )

                    pred,mid3,loss = target_model(
                        slices_x,
                        y,
                        feature,
                        is_struct=config['is_struct'],
                        epoch=epoch,
                        only_img=config['only_img'],
                        distill_teacher_outputs=distill_teacher_outputs
                    )

                            
                pred_label = torch.argmax(pred, dim=1)          
                score = torch.softmax(pred,dim=1)[:, 1]
                metric_val.update(y.tolist(), pred_label.tolist(), score.tolist())
                if not config['only_img'] and not teacher_only:
                    pred_mid = torch.argmax(mid3, dim=1)          
                    score_mid = torch.softmax(mid3, dim=1)[:, 1]
                    metric_mid_val.update(y.tolist(), pred_mid.tolist(), score_mid.tolist())
           
                val_loss.update(round(loss.item(), 6))


            auc = metric_val.get_auc()
            auc_mid = auc if teacher_only else metric_mid_val.get_auc()
            scheduler.step()
            if teacher_only:
                print(
                    "Epoch [{}/{}] teacher_val_loss: {:.6f}, teacher_val_auc: {:.4f}".format(
                        epoch + 1,
                        num_epochs,
                        val_loss.avg,
                        auc
                    )
                )
            elif config['only_img']:
                print(
                    "Epoch [{}/{}] val_loss: {:.6f}, val_auc: {:.4f}".format(
                        epoch + 1,
                        num_epochs,
                        val_loss.avg,
                        auc
                    )
                )
            else:
                print(
                    "Epoch [{}/{}] val_loss: {:.6f}, val_auc: {:.4f}, val_auc_mid: {:.4f}".format(
                        epoch + 1,
                        num_epochs,
                        val_loss.avg,
                        auc,
                        auc_mid
                    )
                )

            # 第一阶段只优化 loss_mid，因此冻结教师按照多模态教师 AUC 选取。
            if (
                not teacher_only
                and
                epoch < teacher_freeze_epoch
                and not config['only_img']
                and auc_mid > best_before_teacher_freeze
            ):
                os.makedirs(model_dir, exist_ok=True)
                best_before_teacher_freeze = auc_mid
                torch.save({
                    'epoch': epoch,
                    'val_auc_mid': auc_mid,
                    'state_dict': target_model.state_dict()
                }, teacher_checkpoint)
                print(
                    "Saved best teacher before epoch {}, epoch: {}, val_auc_mid: {:.4f}".format(
                        teacher_freeze_epoch,
                        epoch + 1,
                        auc_mid
                    )
                )

            if auc > best:
                if not os.path.exists(model_dir):
                    os.makedirs(model_dir)
                print("Saving model, val_loss: {:.6f}, val_auc: {:.4f}, val_auc_mid: {:.4f}".format(val_loss.avg, auc, auc_mid))
                best = auc
                early_stop = 0
                save_epoch = epoch
                checkpoint_data = {
                    'epoch': epoch,
                    'val_auc': auc,
                    'state_dict': target_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()
                }
                if teacher_only:
                    checkpoint_data['teacher_only'] = True
                torch.save(checkpoint_data, best_checkpoint)
            else:
                # if (epoch + 1) % 100 == 0:
                #     print("Validation does not increase from {:.4f}, num_epoch_no_improvement {}".format(best, early_stop + 1))
                early_stop += 1

            if teacher_only:
                # The independent test set is evaluated only through TestGraph
                # after model selection, preventing test-set peeking per epoch.
                continue

            result = []
            metric_test = Metric(config['threshold'])
            metric_mid.reset()
            with torch.no_grad():
                target_model.eval()
                for batch_ndx, batch_data in enumerate(test_loader):
                    nodule = batch_data['nodule'].float().to(device)
                    slices_x = nodule.permute(0, 3, 1, 2)     
                    feature = batch_data['feature'].to(device)
                    y = batch_data['label'].long().to(device)
                    distill_teacher_outputs = get_frozen_teacher_outputs(
                        slices_x, y, feature, epoch
                    )

                    pred,mid3,loss = target_model(
                        slices_x,
                        y,
                        feature,
                        is_struct=config['is_struct'],
                        epoch=epoch,
                        only_img=config['only_img'],
                        distill_teacher_outputs=distill_teacher_outputs
                    )

                        
                    pred_label = torch.argmax(pred, dim=1)          
                    score = torch.softmax(pred, dim=1)[:, 1]
                    if not config['only_img']:
                        pred_mid = torch.argmax(mid3, dim=1)          
                        score_mid = torch.softmax(mid3, dim=1)[:, 1]
                        metric_mid.update(y.tolist(), pred_mid.tolist(), score_mid.tolist())
                        
                    metric_test.update(y.tolist(), pred_label.tolist(), score.tolist())
                    

            result.append(metric_test.get_auc())
            result.append(metric_mid.get_auc())
            result = result + metric_test.get_metric()
            print("TEST RESULT:", result)

            if epoch > num_epochs // 2 and early_stop > config['earlystop']:
                torch.cuda.empty_cache()
                print('Early Stop')
                break

    print('Last saved epoch:', save_epoch, ', best auc is', best)
    torch.cuda.empty_cache()
    return
