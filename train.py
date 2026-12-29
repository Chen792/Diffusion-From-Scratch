import torch
import torch.nn as nn
from dataloader.dataloader import CustomDataset
from models.UNet import UNet
from torch.utils.data import DataLoader
from torch.optim import Adam
import torchvision.transforms as transforms
from models.diffusion import Diffusion,DDIM
import os
from time import time
import matplotlib.pyplot as plt
import copy

@torch.no_grad()
def update_ema_model(ema_model, model, gama=0.999):
    for new_params , params in zip(ema_model.parameters(), model.parameters()):
        new_params.mul_(gama)
        new_params.add_(params, alpha = (1-gama))
    return ema_model

def train(model, diffusion, train_loader, val_loader, criterion, optimizer, device, epochs):
    os.makedirs("./checkpoints", exist_ok=True)
    epoch_losses = []
    ema_model = copy.deepcopy(model)
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time()
        for batch_idx, data in enumerate(train_loader):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time()
            data = data.to(device)
            t = torch.randint(0,diffusion.T,(data.shape[0],),device=device)
            x_t, t, noise = diffusion.q_sample(data,t)
            optimizer.zero_grad()
            output = model(x_t,t)
            loss = criterion(output, noise)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )
            running_loss = running_loss + loss.item()
            optimizer.step()
            ema_model = update_ema_model(ema_model,model)
            if batch_idx % 100 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                end = time()
                print(f"Epoch {epoch} | Batch {batch_idx} | Loss {loss.item():.4f} | noise is {noise.std().item():.4f} | pred_mean={output.mean().item():.4f} | pred_std={output.std().item():.4f} | grad_norm={grad.item():.4f}")
                if val_loader is not None:
                    val_loss = evaluate(model,diffusion, val_loader, criterion, device)
                    print(f"Validation Loss: {val_loss}")
                model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time()
        avg_loss = running_loss / len(train_loader)
        epoch_losses.append(avg_loss)
        print(f"epoch{epoch} has finished, and loss is: {avg_loss:.4f}, it spend {(end_time-start_time):.4f} second")
        if epoch % 20 == 0:
            torch.save(model.state_dict(), f"./checkpoints/model_{epoch}.pth")
            torch.save(ema_model.state_dict(),f"./checkpoints/ema_model_{epoch}.pth")
        torch.save(model.state_dict(), "./checkpoints/model_latest.pth")
        torch.save(ema_model.state_dict(), "./checkpoints/ema_model_latest.pth")

        plt.figure()
        plt.plot(
            range(1, len(epoch_losses) + 1),
            epoch_losses
        )
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("Training Loss")

        os.makedirs('./training_img',exist_ok = True)

        plt.savefig(
            "./training_img/loss_curve.png"
        )

        plt.close()

def evaluate(model,diffusion, val_loader, criterion, device):
    model.eval()
    with torch.no_grad():
        loss = 0.0
        for data in val_loader:
            data = data.to(device)
            t = torch.randint(0,diffusion.T,(data.shape[0],),device=device)
            x_t, t, noise = diffusion.q_sample(data,t)
            output = model(x_t,t)
            loss = loss + criterion(output, noise).item()

    return loss/len(val_loader)

def main():
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    train_dataset = CustomDataset(read_csv=False, path="E:/DataSet/CIFAR-10/train", transform=transform)
    # val_dataset = CustomDataset(read_csv=False, path="/mnt/oscar/code/EyeProject/contrastive-unpaired-translation/datasets/EyeQ/usable/testA", transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=BatchSize, shuffle=False)
    val_loader = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #使用传统DDPM
    # diffusion = Diffusion()

    #使用DDIM
    diffusion = DDIM()
    model = UNet(64,128).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(),lr=1e-4)
    epochs = 200
    train(model,diffusion, train_loader, val_loader, criterion, optimizer, device, epochs)

if __name__ == '__main__':
    main()