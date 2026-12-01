import os
from pathlib import Path

config = {
    'device': 'cuda',
    # 'epoch': 1000,
    # 'earlystop': 200,
    'epoch': 200,

    'teacher_freeze_epoch': 75,
    'attention_distill_epoch': 100,
    'mask_distill_epoch': 150,

    'earlystop': 100,
    'threshold': 0.5,
    'batch_size': 64,
    'num_workers': 8,
    'is_struct':True,
    'only_img':False,

    'distill_loss_weights': {
        'feature': (0.9, 0.1, 0.0, 0.0),
        'attention': (0.8, 0.1, 0.1, 0.0),
        'mask': (0.7, 0.1, 0.1, 0.1),
    },

    'patch_mask': {
        'patch_size': 8,
        'p_high': 0.15,
        'p_mid': 0.35,
        'p_low': 0.65,
        'high_thr': 0.7,
        'low_thr': 0.3,
    },
}

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(
    os.environ.get("MUGAT_KD_DATA_ROOT", PROJECT_ROOT / "data")
).expanduser()





LC015_ROOT = "/media/xiangxu/Models_lcx/data1/LC015Nodule"

LIDC_ROOT = "/media/xiangxu/Models_lcx/data1/newLIDCnodule"


config_path = {
    # LC015
    'lc015': {
        'path': LC015_ROOT,
        'path_label':os.path.join(LC015_ROOT,"feature.xlsx"),
        'path_nodule':os.path.join(LC015_ROOT, "alldata"),
        'path_split': LC015_ROOT,
        'sample_weight': 1,
        'sample_count_train': (136 + 26 * 5) * 4,
        'sample_count_val': (136 + 26 * 5) * 4,
        'n_feat': [5, 2, 2, 2, 26, 3, 2]
    },

    
    # LIDC
    "LIDC": {
        'path': LIDC_ROOT,
        'path_label':os.path.join(LIDC_ROOT,"feature_all.xlsx"),
        'path_nodule':os.path.join(LIDC_ROOT,"newalldata"),
        'path_split':LIDC_ROOT,
        'sample_weight': 1,
        'sample_count_train': 133 * 4 * 4,
        'sample_count_val': 133 * 4,
        # max raw feature values used as embedding indices
        'n_feat': [5, 3, 6, 5, 5, 5, 5, 5, 62]
    }

}


config_model = {
    'src_vocab_size': 32,
    'n_backbone_layers': 1,
    'd_edge': 16,
    'dist_range': 10 + 1,
    'multimodal': True,
    'd_multimodal': 128,
    'multi_hierarchical': True,
    'n_neighbors': 64,
    'n_batch_layers': 1,

    'd_model': 64,  
    'd_ff': 512, 
    'd_k': 64,  
    'n_layers': 4,  
    'n_heads': 8,  

    'multitask': False
}
