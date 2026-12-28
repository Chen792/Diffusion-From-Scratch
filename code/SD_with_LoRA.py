from diffusers import StableDiffusionPipeline,StableDiffusionImg2ImgPipeline,DDPMScheduler
from PIL import Image
import os
from torch.utils.data import Dataset,DataLoader,dataloader
import torch.nn as nn
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
class LoRALinear(nn.Module):
    def __init__(self, module, rank, alpha):
        super().__init__()
        self.module = module
        self.in_feature = module.in_features
        self.out_feature = module.out_features
        self.k =  alpha / rank
        self.rect_A = nn.Parameter(
            module.weight.new_empty(self.in_feature, rank,dtype=torch.float32)
        )

        self.rect_B = nn.Parameter(
            module.weight.new_zeros(rank, self.out_feature,dtype=torch.float32)
        )

        nn.init.normal_(self.rect_A, mean=0.0, std=0.01)
        module.requires_grad_(False)
    
    def forward(self,x):
        base_output = self.module(x)
        return base_output + self.k * (x.float() @ self.rect_A @self.rect_B).to(base_output.dtype)

def LoRA_UNet(unet):
    targets = ["to_q", "to_k", "to_v", "to_out.0"]

    stats = Counter()
    unet.requires_grad_(False)
    matched_module = []
    for name, module in unet.named_modules():

        if isinstance(module, nn.Linear):

            for target in targets:

                if name.endswith(target):

                    if ".attn1." in name:
                        attention_type = "Self-Attention"
                    elif ".attn2." in name:
                        attention_type = "Cross-Attention"
                    else:
                        attention_type = "Other"

                    stats[
                        (attention_type, target,
                        module.in_features, module.out_features)
                    ] += 1

                    print(
                        name,
                        attention_type,
                        module.in_features,
                        module.out_features,
                        module.weight.shape
                    )
                    matched_module.append((name,module))
    for name, module in matched_module:

        lora_layer = LoRALinear(
            module,
            rank=8,
            alpha=8
        )

        # 找到父模块
        parent_name, child_name = name.rsplit(".", 1)

        parent = unet.get_submodule(parent_name)

        # 处理 to_out.0 这种 ModuleList 子模块
        if child_name.isdigit():
            parent[int(child_name)] = lora_layer

        else:
            setattr(parent, child_name, lora_layer)
    print("\nLoRA 注入完成！已修改好UNet")
    return unet
class over_SD_LoRA(nn.Module):
    def __init__(self,pipe):
        super().__init__()
        self.vae = pipe.vae
        self.unet = pipe.unet
        self.unet = LoRA_UNet(self.unet)
        self.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        self.text_encoder = pipe.text_encoder
        self.tokenizer = pipe.tokenizer
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.vae.eval()
        self.text_encoder.eval()
    def forward(self,image,text):
        with torch.no_grad():
            vae_param = next(self.vae.parameters())

            image = image.to(device=vae_param.device,dtype=vae_param.dtype)
            latent_dist = self.vae.encode(image).latent_dist
            latent_img = latent_dist.sample()
            latent_img = latent_img * self.vae.config.scaling_factor
            #对latent_img进行缩小
        unet_param = next(self.unet.parameters())
        noise = torch.randn_like(latent_img)
        timestep = torch.randint(0,self.scheduler.config.num_train_timesteps,(latent_img.shape[0],),device = unet_param.device,dtype = torch.long)
        latent_noise_img = self.scheduler.add_noise(latent_img,noise,timestep).to(unet_param.device,unet_param.dtype)
        text_tokens = self.tokenizer(list(text),max_length = self.tokenizer.model_max_length, padding = 'max_length', truncation = True, return_tensors = 'pt')
        input_ids = text_tokens.input_ids.to(latent_img.device)
        with torch.no_grad():
            text_embeddings = self.text_encoder(input_ids).last_hidden_state.to(unet_param.device,unet_param.dtype)
        pred_noise = self.unet(latent_noise_img, timestep, encoder_hidden_states = text_embeddings).sample
        return pred_noise,noise


class SD_with_LoRA_Dataset(Dataset):

    def __init__(self, path):

        super().__init__()

        self.path = Path(path)
        self.samples = []

        # 图片预处理
        self.transform = transforms.Compose([
            transforms.Resize(512),
            transforms.CenterCrop(512),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5]
            )
        ])

        # 建立图片与 Caption 的对应关系
        for image_path in sorted(self.path.iterdir()):

            if image_path.suffix.lower() != '.png':
                continue

            caption_path = image_path.with_suffix('.txt')

            if not caption_path.exists():
                print("缺少 Caption:", image_path.name)
                continue

            self.samples.append(
                (image_path, caption_path)
            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, caption_path = self.samples[index]

        # 1. 读取图片
        with Image.open(image_path) as img:

            image = img.convert('RGB')

            image = self.transform(image)

        # 2. 读取 Caption
        with open(caption_path, 'r', encoding='utf-8') as f:

            caption = f.read().strip()

        return {
            "pixel_values": image,
            "caption": caption
        }

def train(train_dataset,val_dataset,epochs,model,device):
    model.to(device)

    os.makedirs('../checkpoint',exist_ok = True)
    batch_size = 1
    train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True)
    val_datalaoder = DataLoader(val_dataset, batch_size, shuffle = False)
    optimizer = torch.optim.Adam(filter(lambda p:p.requires_grad,model.parameters()),lr = 1e-4)
    loss = nn.MSELoss()
    loss_list = []
    best_loss = float('inf')
    for epoch in tqdm(range(epochs)):
        print(f'start epoch {epoch}')
        model.train()

        model.vae.eval()
        model.text_encoder.eval()
        total_loss = 0
        for batch in tqdm(train_dataloader):
            print('start batch')
            img = batch['pixel_values'].to(device)
            cap = batch['caption']
            print('数据加载完成')
            optimizer.zero_grad()
            output,noise = model(img,cap)
            print('前向传播完成')
            epoch_loss = loss(output.float(),noise.float())
            epoch_loss.backward()
            print('反向传播完成')
            optimizer.step()
            print('optimizer完成')
            total_loss += epoch_loss.item() * img.size(0)/len(train_dataset)
        loss_list.append(total_loss)
        with torch.no_grad():
            model.eval()
            total_val_loss = 0.0
            for batch in tqdm(val_datalaoder):
                img = batch['pixel_values'].to(device)
                cap = batch['caption']
                pred_noise,noise = model(img,cap)
                val_loss = loss(pred_noise.float(),noise.float()).item() * img.size(0)
                total_val_loss += val_loss/len(val_dataset)
            if total_val_loss < best_loss:
                best_loss = total_val_loss
                lora_state = {
                name: param.detach().cpu()
                for name, param in model.named_parameters()
                if param.requires_grad
                }
                torch.save(
                    lora_state,
                    f'../checkpoint/best_model.pth'
                )
        if (epoch + 1) % 5 == 0:
            lora_state = {
                name: param.detach().cpu()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
            torch.save(
                lora_state,
                f'../checkpoint/model_{epoch+1}.pth'
            )

def test(test_dataset,device,pipe,model,output_dir,mode='LoRA'):
    if mode == 'LoRA':
        lora_state = torch.load('../checkpoint/best_model.pth',map_location='cpu',weights_only=True)
        current_state = model.state_dict()
        current_state.update(lora_state)
        model.load_state_dict(current_state)
        model.eval()
        pipe.unet = model.unet
    pipe.to(device)
    os.makedirs(output_dir,exist_ok = True)
    generator = torch.Generator(device = device).manual_seed(42)
    with torch.no_grad():
        for i in tqdm(range(len(test_dataset))):
            image_path, caption_path = test_dataset.samples[i]

            image_name = image_path.stem

            caption = caption_path.read_text(encoding='utf-8').strip()
            text_tokens = pipe.tokenizer(
            caption,
            max_length=pipe.tokenizer.model_max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
            )

            truncated_caption = pipe.tokenizer.decode(
                text_tokens.input_ids[0],
                skip_special_tokens=True
            )
            image = pipe(prompt = caption,num_inference_steps=30,guidance_scale = 7.5,generator=generator,height=512,width=512).images[0]
            image.save(os.path.join(output_dir,f'{image_name}.png'))
            with open(os.path.join(output_dir,f'{image_name}.txt'),'w',encoding='utf-8') as f:f.write(truncated_caption)




def main():
    train_dataset = SD_with_LoRA_Dataset(f'F:/DataSet/OpenBru/train')
    val_dataset = SD_with_LoRA_Dataset(f'F:/DataSet/OpenBru/val')
    test_dataset = SD_with_LoRA_Dataset(f'F:/DataSet/OpenBru/test')
    epochs = 50
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    model_id = "sd-legacy/stable-diffusion-v1-5"
    model_path = "F:/Astudy/python/stable_diffusion/models/models--sd-legacy--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
    pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16,local_files_only=True,safety_checker = None)
    pipe.set_progress_bar_config(disable=True)
    test(test_dataset,device,pipe,None,'./results/gen_image_official_train_512','official')
    model = over_SD_LoRA(pipe)
    print('strat to train')
    print('===========================================')
    train(train_dataset,val_dataset,epochs,model,device)
    print('finish train')
    print('===========================================')
    print('start test')
    print('==================================')
    test(test_dataset,device,pipe,model,'./results/gen_image_train_512','LoRA')

if __name__=='__main__':
    main()
