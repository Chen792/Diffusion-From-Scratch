import torch
import torch.nn as nn
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from tqdm import tqdm
class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank, alpha):
        super().__init__()

        # 1. 创建原始 Linear 层
        self.linear = nn.Linear(in_features,out_features) #接收shape(k,in_features),输出(k,out_features)
        # 2. 冻结原始 Linear 的参数
        self.linear.requires_grad_(False)

        # 3. 创建可训练的 LoRA 矩阵 A、B
        self.rect_A = nn.Parameter(torch.empty(in_features ,rank))
        self.rect_B = nn.Parameter(torch.empty(rank,out_features))


        # 4. 初始化 A、B
        nn.init.zeros_(self.rect_B)
        nn.init.normal_(self.rect_A,mean = 0.0 , std = 0.01)

        # 5. 保存缩放系数
        self.k = (alpha / rank)

    def forward(self,x):
        return self.linear(x) + x @ self.rect_A @ self.rect_B * self.k
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(matplotlib.get_backend())
    image = torch.randn(1,64,224,224).to(device)
    A = torch.randn(64,2).to(device)
    B = torch.randn(2,64).to(device)
    image = image.permute(0,2,3,1)
    model_rank2 = LoRALinear(64,64,2,2).to(device)
    model_rank1 = LoRALinear(64,64,1,1).to(device)
    model_rank1.linear.load_state_dict(model_rank2.linear.state_dict())
    with torch.no_grad():
        label = image @ A @ B + model_rank1.linear(image)
    epochs = 1000
    loss = nn.MSELoss()
    total_loss1 = 0
    total_loss2 = 0
    loss_list1 = []
    loss_list2 = []
    optimizer_rank1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_rank1.parameters()),lr=0.005, weight_decay = 0.0)
    optimizer_rank2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_rank2.parameters()),lr=0.005, weight_decay = 0.0)
    for i in tqdm(range(epochs)):
        optimizer_rank1.zero_grad()
        optimizer_rank2.zero_grad()
        output_rank1 = model_rank1(image)
        output_rank2 = model_rank2(image)
        epoch_loss1 = loss(output_rank1,label)
        epoch_loss1.backward()
        epoch_loss2 = loss(output_rank2,label)
        epoch_loss2.backward()
        optimizer_rank1.step()
        optimizer_rank2.step()
        total_loss1 += epoch_loss1.item()
        total_loss2 += epoch_loss2.item()
        loss_list1.append(epoch_loss1.item())
        loss_list2.append(epoch_loss2.item())
    plt.figure(figsize=(8, 5))
    plt.plot(loss_list1,color='red',label='rank1')
    plt.plot(loss_list2,color='blue',label='rank2')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LoRA Training Loss")
    plt.grid(True)
    plt.legend()
    plt.savefig("loss_curve.png", dpi=150)
    plt.close()
    with torch.no_grad():
        #推理：
        infer_image = torch.randn(1,64,224,224).to(device)
        infer_image = infer_image.permute(0,2,3,1)
        #不合并：
        output_image_wo_merge = model_rank2(infer_image)

        #合并：
        after_merge_weight = model_rank2.linear.weight.T + model_rank2.k * model_rank2.rect_A @ model_rank2.rect_B
        output_image_w_merge = infer_image @ after_merge_weight + model_rank2.linear.bias

if __name__ == "__main__":
    main()


