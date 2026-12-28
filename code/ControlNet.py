import torch
import torch.nn as nn
from diffusers import StableDiffusionPipeline,StableDiffusionImg2ImgPipeline,DDPMScheduler,ControlNetModel,StableDiffusionControlNetImg2ImgPipeline
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset,DataLoader
from pathlib import Path
class SD_with_Dataset(Dataset):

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

class Zero_Convolution(nn.Module):
    def __init__(self,in_feature,out_feature):
        super().__init__()
        self.zero_Conv = nn.Conv2d(in_feature,out_feature,1)
        nn.init.zeros_(self.zero_Conv.weight)
        nn.init.zeros_(self.zero_Conv.bias)
    def forward(self,x):
        return self.zero_Conv(x)
class ControlNetBlock(nn.Module):
    def __init__(self,in_feature,out_feature):
        super().__init__()
        self.featureNet = nn.Linear(in_feature,out_feature)
        self.Zero_Cov = Zero_Convolution(out_feature,out_feature)
    def forward(self,x):
        x = x.permute(0,2,3,1)
        x = self.featureNet(x)
        x = x.permute(0,3,1,2)
        x = self.Zero_Cov(x)
        return x





if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_id = "sd-legacy/stable-diffusion-v1-5"
    model_path = "F:/Astudy/python/stable_diffusion/models/models--sd-legacy--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
    controlnet = ControlNetModel.from_pretrained(
        "F:/Astudy/python/stable_diffusion/models/control_v11p_sd15_openpose",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True
    )
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(model_path,controlnet=controlnet ,torch_dtype=torch.float16,local_files_only=True,safety_checker = None).to(device)
    img = Image.open(f'F:/Astudy/python/stable_diffusion/img/image.png').convert('RGB')
    pose = Image.open(f'F:/Astudy/python/stable_diffusion/img/controlpose.png').convert('RGB')
    img = img.resize((512,512))
    pose = pose.resize((512,512))
    print("Source size:", img.size)
    print("Pose size:", pose.size)
    generator = torch.Generator(device = device).manual_seed(42)
    prompt1 = ("a highly detailed astronaut wearing a white spacesuit, "
    "realistic photography, "
    "high quality, sharp focus, "
    "detailed spacesuit, "
    "natural lighting, "
    "highly detailed background")
    prompt2 = ("low quality, blurry, low resolution, "
    "bad anatomy, deformed body, "
    "extra arms, extra legs, "
    "extra fingers, missing fingers, "
    "distorted face, malformed hands")
    strengths=[0.8,0.9,0.95]
    scale = [1.0,1.0,1.2]
    for i in range(3):
        results = pipe(prompt=prompt1,
                        negative_prompt = prompt2,
                        image=img,
                        control_image=pose,
                        strength=strengths[i],
                        num_inference_steps=30,
                        guidance_scale=7.5,
                        controlnet_conditioning_scale=scale[i],
                        generator=generator)
        results.images[0].save(f'../img/astronaut_with_pose_strength{strengths[i]}_scale{scale[i]}.png')
    



    


