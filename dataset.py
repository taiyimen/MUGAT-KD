import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import config_path, config_model


def center_crop_or_pad_3d(img, size=32):
    img = np.asarray(img, dtype=np.float32)
    if img.ndim != 3:
        raise ValueError("Expected a 3D nodule volume, got shape {}".format(img.shape))

    out = np.zeros((size, size, size), dtype=np.float32)
    src_slices = []
    dst_slices = []
    for dim in img.shape:
        if dim >= size:
            start = (dim - size) // 2
            src_slices.append(slice(start, start + size))
            dst_slices.append(slice(0, size))
        else:
            start = (size - dim) // 2
            src_slices.append(slice(0, dim))
            dst_slices.append(slice(start, start + dim))

    out[tuple(dst_slices)] = img[tuple(src_slices)]
    return out


class NoduleData(Dataset):  
    def __init__(self, args, datalist, transform):
        self.args = args
        self.transform = transform  
        self.data = datalist 
        self.args = args
        if self.args.dataset == 'LIDC':
            self.labels = pd.read_excel(
                config_path[self.args.dataset]['path_label'],
                sheet_name=0,
                header=0,
                usecols=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                names=[
                    "id",
                    "internalStructure_label",
                    "calcification_label",
                    "subtlety_label",
                    "sphericity_label",
                    "margin_label",
                    "lobulation_label",
                    "spiculation_label",
                    "texture_label",
                    "length",
                    "malignant",
                ],
            )
        else:
            self.labels = pd.read_excel(
                config_path[self.args.dataset]['path_label'],
                sheet_name=0,
                header=0,
                usecols=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                names=[
                    "id",
                    "position",
                    "burr",
                    "lobed",
                    "PleuralPull",
                    "length",
                    "texture",
                    "malignant",
                    "calcification",
                ],
            )
        
    def __len__(self):  
        return len(self.data)
    def __getitem__(self, index):  
        image_index = self.data[index] 
        img_path = os.path.join(config_path[self.args.dataset]['path_nodule'], image_index + ".npy")  # 获取索引为index的图片的路径名
        # img = np.load(img_path)
        min_val = -1350
        max_val = 150
        img = np.load(img_path)[16:48, 16:48, 16:48]  
        #img = (img - min_val) / (max_val - min_val)
        # img = np.load(img_path)[8:56, 8:56, 8:56]  
        # 通用
        # img = img[np.newaxis, :]  
        img = center_crop_or_pad_3d(img, size=32)
 
        if self.transform:  
            img = self.transform(img)

        img = torch.as_tensor(np.ascontiguousarray(img), dtype=torch.float32).clone()

        id = image_index
        label = self.labels[self.labels["id"] == id]  
        feature = []
        if self.args.dataset == 'LIDC':
            malig = label.iloc[0, 10]
            if config_model['multimodal'] or config_model['multitask']:
                for i in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
                    feature.append(int(label.iloc[0, i]))
        else:
            malig = label.iloc[0, 7]
            if config_model['multimodal'] or config_model['multitask']:
                for index, i in enumerate([1, 2, 3, 4, 5, 6, 8]):
                    if index == 4:
                        feature.append(int(label.iloc[0, i]) - 5)
                    else:
                        feature.append(int(label.iloc[0, i]))

        #img = img.permute(2, 0, 1) 
        #img = pad_or_crop_3d(img)
        feature = torch.tensor(feature, dtype=torch.long)
        label = torch.tensor(malig, dtype=torch.long)
        sample = {'nodule': img, 'label': label, "feature": feature, 'id': id}  # 根据图片和标签创建字典
        return sample  
