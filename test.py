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

def produce_x_t(batch_size,device):
    return torch.randn((batch_size,3,32,32),device = device)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x_t = produce_x_t(3,device)
    channels = 64
    time_emb_channels = 128
    UNet_model = UNet(channels,time_emb_channels).to(device)
    checkpoint_model = f'./checkpoints/ema_model_latest.pth'
    if os.path.exists(checkpoint_model):
        UNet_model.load_state_dict(
            torch.load(
                checkpoint_model,
                map_location = device
            )
        )
    diffusion_model = Diffusion()
    x = diffusion_model.overall_produce(x_t,UNet_model)
    print("min =", x.min().item())
    print("max =", x.max().item())
    print("mean =", x.mean().item())
    print("std =", x.std().item())

    x = (x + 1) / 2

    x = torch.clamp(
        x,
        0,
        1
    )
    print("after normalize:")
    print("min =", x.min().item())
    print("max =", x.max().item())
    print("mean =", x.mean().item())
    print("std =", x.std().item())
    # --------------------------------
    # 保存图片
    # --------------------------------
    os.makedirs(
        "./results",
        exist_ok=True
    )

    for i in range(x.shape[0]):

        save_image(
            x[i],
            f"./results/ema_generated_{i}.png"
        )

    print("Images saved.")

if __name__ == '__main__':
    main()