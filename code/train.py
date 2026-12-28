from diffusers import StableDiffusionPipeline,StableDiffusionImg2ImgPipeline
import torch
from PIL import Image
model_id = "sd-legacy/stable-diffusion-v1-5"
model_path = "E:/Astudy/python/stable_diffusion/models/models--sd-legacy--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16,local_files_only=True)
print(pipe.scheduler)
pipe = pipe.to("cuda")
i2i_pipe = StableDiffusionImg2ImgPipeline(**pipe.components)
# prompt1 = "a photo of an astronaut riding a horse on mars" for t2i
# prompt1 = "an oil painting of an astronaut on Mars" #for i2i

# prompt1 = (
#     "an oil painting of an astronaut standing on the "
#     "surface of Mars, red rocky desert, reddish soil, "
#     "dusty orange sky, distant mountains"
# )
prompt1 = 'art nouveau style , a simple , plain off - white background that is mostly devoid of detail or texture . a slender male nude with a powerful , elongated build and short dark hair . the figure has a distinct feminine profile with a prominent nose , contemplative eyes , and full lips . his anatomy is defined by strong , expressive lines suggesting a combination of strength and vulnerability .'
prompt2 = ""

# prompt2 = "outer space, stars, starry sky, floating, zero gravity"
tokenizer = pipe.tokenizer
input_id1 = tokenizer(prompt1, return_tensors="pt", padding="max_length", max_length=77,truncation=True ).input_ids.to("cuda")
text_embedding1 = pipe.text_encoder(input_id1)[0]
input_id2 = tokenizer(prompt2, return_tensors="pt", padding="max_length", max_length=77, truncation=True ).input_ids.to("cuda")
text_embedding2 = pipe.text_encoder(input_id2)[0]

text_embeddings = torch.concat([text_embedding1, text_embedding2])
# generator = torch.Generator(device = 'cuda').manual_seed(42)
# image = pipe(prompt,guidance_scale = 5,generator = generator,num_inference_steps = 100).images[0]  
# image.save(f"../img/astronaut_rides_horse.png")
unet = pipe.unet
scheduler = pipe.scheduler

height = 512
width = 512
batch_size = 1
device = 'cuda' if torch.cuda.is_available() else 'cpu'

num_inference_steps = 30
strength = 0.9
scheduler.set_timesteps(num_inference_steps,device = device)

init_timestep = min(int(num_inference_steps * strength), num_inference_steps)
t_start = max(num_inference_steps - init_timestep, 0)
noise_step = scheduler.timesteps[t_start * scheduler.order:]
# 下面由你自己实现
rand_generator = torch.Generator(device = 'cuda').manual_seed(43)

#text-to-img
# noise = torch.randn((batch_size,4,height//pipe.vae_scale_factor,width//pipe.vae_scale_factor),generator = rand_generator,device = device, dtype = unet.dtype)
# noise = noise * scheduler.init_noise_sigma


# latent = torch.concat([noise]*2)
guidance_scale = 7.5
with torch.no_grad():
    #t2i
    # for i in scheduler.timesteps:

    #i2i
    original_image = Image.open("../img/astronaut.png").convert("RGB")
    image_tensor = pipe.image_processor.preprocess(
        original_image,
        # height=512,
        # width=512
    ).to(device="cuda", dtype=pipe.vae.dtype)
    # original_image = original_image.resize(
    # (512, 512),
    # Image.Resampling.LANCZOS
    # )
    latent_init = pipe.vae.encode(image_tensor).latent_dist.sample(generator = rand_generator) * pipe.vae.config.scaling_factor
    noise = torch.randn(latent_init.shape,generator = rand_generator,device = device, dtype = unet.dtype)
    noise = scheduler.add_noise(latent_init,noise,noise_step[:1])
    manual_start = noise.detach().clone()
    latent = noise
    for i in noise_step:
        latent_input = torch.concat([latent,latent])
        latent_input = scheduler.scale_model_input(latent_input, i)
        epsilon = unet(latent_input,i,text_embeddings).sample
        epsilon_condition,epsilon_uncondition = epsilon.chunk(2)
        epsilon = epsilon_uncondition + guidance_scale * (epsilon_condition - epsilon_uncondition)
        x_prev = scheduler.step(epsilon,i,latent).prev_sample
        latent = x_prev

    image = pipe.vae.decode(latent / pipe.vae.config.scaling_factor).sample
    image = pipe.image_processor.postprocess(
    image,
    output_type="pil"
    )[0]
    image.save(f"../img/i2i_astronaut_cfg_7.5_{strength}_better_prompt_and_negative.png")

    generator = torch.Generator(
    device="cuda"
    ).manual_seed(43)

    #t2i
    # image_official = pipe(
    #     prompt1,
    #     guidance_scale=7.5,
    #     num_inference_steps=30,
    #     generator=generator,
    #     height=512,
    #     width=512
    # ).images[0]

    #i2i
    image_official = i2i_pipe(
        prompt = prompt1,
        negative_prompt = prompt2,
        strength = strength,
        image = original_image,
        generator = generator,
        num_inference_steps = num_inference_steps,
        guidance_scale = guidance_scale
    ).images[0]

    image_official.save("../img/i2i_astronaut_official.png")