import torch
import torch.nn as nn
from dataloader.dataloader import CustomDataset
from torch.utils.data import DataLoader
from torch.optim import Adam
import torchvision.transforms as transforms
from models.diffusion import Diffusion
from models.UNet import UNet
import os
from torchvision.utils import save_image
from PIL import Image
diffusion_model = Diffusion()
img = Image.open('./image.png').convert("RGB")
transform = transforms.ToTensor()

img = transform(img)   # CHW
print(img.shape)

img = img.unsqueeze(0) # BCHW
print(img.shape)
x,_,_= diffusion_model.q_sample(img,999)
save_image(x,'t_1000_img.png')