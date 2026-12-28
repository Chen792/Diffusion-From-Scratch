import os
import random
from PIL import Image, ImageDraw, ImageFont

real_dir = 'F:/DataSet/OpenBru/test'
lora_dir = './results/gen_image_train_512'
official_dir = './results/gen_image_official_train_512'

save_path = './results/compare_train_512_3x8.png'

# 1. 获取三个文件夹共有的图片编号
real_ids = {
    os.path.splitext(f)[0]
    for f in os.listdir(real_dir)
    if f.lower().endswith('.png')
}

lora_ids = {
    os.path.splitext(f)[0]
    for f in os.listdir(lora_dir)
    if f.lower().endswith('.png')
}

official_ids = {
    os.path.splitext(f)[0]
    for f in os.listdir(official_dir)
    if f.lower().endswith('.png')
}

common_ids = sorted(
    real_ids & lora_ids & official_ids,
    key=int
)

# 2. 随机抽取 8 张
random.seed(42)

num_samples = min(8, len(common_ids))

selected_ids = random.sample(
    common_ids,
    num_samples
)

print('随机选中的图片编号:', selected_ids)

# 3. 设置画布
img_size = 256
margin = 12
label_width = 90
header_height = 40

rows = ['Real', 'Ours (LoRA)', 'Official SD1.5']

canvas_width = (
    label_width + margin
    + num_samples * (img_size + margin)
)

canvas_height = (
    header_height
    + 3 * (img_size + margin)
    + margin
)

canvas = Image.new(
    'RGB',
    (canvas_width, canvas_height),
    'white'
)

draw = ImageDraw.Draw(canvas)

try:
    font = ImageFont.truetype('arial.ttf', 18)
except OSError:
    font = ImageFont.load_default()

# 4. 逐行、逐列放置图片
directories = [
    real_dir,
    lora_dir,
    official_dir
]

for col, image_id in enumerate(selected_ids):

    x = label_width + margin + col * (img_size + margin)

    draw.text(
        (x + 5, 8),
        f'ID: {image_id}',
        fill='black',
        font=font
    )

    for row, directory in enumerate(directories):

        image_path = os.path.join(
            directory,
            f'{image_id}.png'
        )

        img = Image.open(image_path).convert('RGB')

        img = img.resize(
            (img_size, img_size),
            Image.Resampling.LANCZOS
        )

        y = (
            header_height + margin
            + row * (img_size + margin)
        )

        canvas.paste(img, (x, y))

# 5. 添加行标签
for row, name in enumerate(rows):

    y = (
        header_height + margin
        + row * (img_size + margin)
        + img_size // 2
    )

    draw.text(
        (5, y),
        name,
        fill='black',
        font=font
    )

# 6. 保存
os.makedirs(os.path.dirname(save_path), exist_ok=True)

canvas.save(save_path)

print('对比图已保存:', save_path)