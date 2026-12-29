import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import cv2
import torchvision.transforms as transforms
import torchvision.models as models
import torchvision.datasets as datasets
import torchvision.transforms.functional as F
import torchvision.transforms.transforms as transforms
import torchvision.transforms.transforms as transforms
from PIL import Image
from tqdm import tqdm

class CustomDataset(Dataset):
    def __init__(self, read_csv, path, transform=None, columns=None):
        """
        Args:
            read_csv: 是否读取csv文件
            path: 文件路径
            transform: 数据变换
            columns: csv文件的中文件路径对应的列数
        """
        # read_csv: 是否读取csv文件
        if read_csv:
            # 读取csv文件，按照对应的列加载数据
            self.data = pd.read_csv(path)
            # 按照对应的列加载数据
            self.data = self.data[columns]
        else:
            # 直接看文件路径
            files = os.listdir(path)
            self.data = [file for file in files if file.lower().endswith((".png", ".jpg", ".jpeg"))]
            self.data = [os.path.join(path, file) for file in tqdm(self.data)]
        # 数据变换
        self.transform = transform
    # 获取数据集长度
    def __len__(self):
        return min(len(self.data),3000)

    def __getitem__(self, idx):
        img = Image.open(self.data[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

