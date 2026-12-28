import pyarrow.parquet as pq
import os
import io
from PIL import Image
import random
import shutil
from pathlib import Path
def collect_all_img_txt():
    count_name = 0
    for file in os.listdir('E:/download'):
        print('we are copinh with',file)
        parquet_path = os.path.join('E:/download',file)
        table = pq.read_table(parquet_path)
        data = table.to_pylist()
        for i in data:
            if 'art_nouveau' in (i['tags'] or []):
                img = Image.open(io.BytesIO(i['image']['bytes'])).convert('RGB')
                img.save(f'F:/DataSet/OpenBru/imgs/{count_name}.png')
                caption = " ".join([
                    i['setting'] or "",
                    i['subject'] or "",
                    i['action'] or ""
                ]).strip()

                with open(
                    f'F:/DataSet/OpenBru/imgs/{count_name}.txt',
                    'w',
                    encoding='utf-8'
                ) as f:
                    f.write("art nouveau style, " + caption)
                count_name += 1

# 保存函数
def save_data(data, split_name, output_dir):

    save_dir = output_dir / split_name
    save_dir.mkdir(parents=True, exist_ok=True)

    for image_path, txt_path in data:

        shutil.copy2(image_path, save_dir / image_path.name)
        shutil.copy2(txt_path, save_dir / txt_path.name)


def classify_dataset():
    # 原始数据目录
    source_dir = Path(r'F:/DataSet/OpenBru/imgs')

    # 划分后保存目录
    output_dir = Path(r'F:/DataSet/OpenBru/split')

    # 固定随机种子，保证划分可复现
    random.seed(42)

    # 支持的图片格式
    image_extensions = {'.png', '.jpg', '.jpeg', '.webp'}

    # 获取图片和 txt 配对
    pairs = []

    for image_path in source_dir.iterdir():

        if image_path.suffix.lower() not in image_extensions:
            continue

        txt_path = image_path.with_suffix('.txt')

        if not txt_path.exists():
            print('缺少 Caption:', image_path.name)
            continue

        pairs.append((image_path, txt_path))

    print('有效图片文本对:', len(pairs))

    # 随机打乱
    random.shuffle(pairs)

    # 按 8:1:1 划分
    total = len(pairs)

    train_num = int(total * 0.8)
    val_num = int(total * 0.1)

    train_data = pairs[:train_num]
    val_data = pairs[train_num:train_num + val_num]
    test_data = pairs[train_num + val_num:]

    save_data(train_data, 'train',output_dir)
    save_data(val_data, 'val',output_dir)
    save_data(test_data, 'test',output_dir)

    print('Train:', len(train_data))
    print('Val:', len(val_data))
    print('Test:', len(test_data))
    print('数据集划分完成！')

if __name__ == '__main__':
    classify_dataset()