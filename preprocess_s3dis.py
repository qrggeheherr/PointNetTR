import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm

# 1. 原始数据路径 (你日志里的那个路径)
#ORIGINAL_ROOT = '/root/autodl-tmp/.autodl/data/S3DIS/Stanford3dDataset_v1.2_Aligned_Version/Stanford3dDataset_v1.2_Aligned_Version'
ORIGINAL_ROOT = 'D:/Python_Project/灌木点云实例分割/data/S3DIS/Stanford3dDataset_v1.2_Aligned_Version/Stanford3dDataset_v1.2_Aligned_Version'
# 2. 输出路径 (我们将处理好的文件存在这里)
#OUTPUT_ROOT = '/root/autodl-tmp/.autodl/data/S3DIS/Stanford3dDataset_v1.2_Aligned_Version/S3DIS_npy'
OUTPUT_ROOT = 'D:/Python_Project/灌木点云实例分割/data/S3DIS_npy'

# S3DIS 类别映射
CLASS_NAMES = [
    'ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door',
    'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter'
]
CLASS2LABEL = {name: i for i, name in enumerate(CLASS_NAMES)}


def collect_point_label(anno_path, out_filename):
    """读取一个房间所有的 txt 注释并合并"""
    points_list = []
    labels_list = []

    # 获取该房间下所有物体的 txt 文件
    txt_files = glob.glob(os.path.join(anno_path, '*.txt'))

    for f in txt_files:
        cls_name = os.path.basename(f).split('_')[0]
        if cls_name not in CLASS2LABEL:
            cls_name = 'clutter'

        # 使用 pandas 读取加速
        try:
            # 原始数据格式: X Y Z R G B (空格分隔)
            data = pd.read_csv(f, sep=' ', header=None).values
        except Exception as e:
            print(f"Skipping error file {f}: {e}")
            continue

        if data.shape[1] >= 6:
            points_list.append(data[:, :6])
            # 生成对应的标签
            labels = np.full((data.shape[0],), CLASS2LABEL[cls_name], dtype=np.float32)
            labels_list.append(labels)

    if len(points_list) == 0:
        return

    # 合并
    all_points = np.concatenate(points_list, axis=0)  # (N, 6)
    all_labels = np.concatenate(labels_list, axis=0)  # (N, )

    # 拼接成 (N, 7) -> XYZRGBL
    save_data = np.concatenate([all_points, all_labels[:, None]], axis=1)

    # 保存为 .npy
    np.save(out_filename, save_data.astype(np.float32))


def main():
    if not os.path.exists(OUTPUT_ROOT):
        os.makedirs(OUTPUT_ROOT)

    print(f"开始处理 S3DIS 数据...")
    print(f"源目录: {ORIGINAL_ROOT}")
    print(f"输出目录: {OUTPUT_ROOT}")

    # 遍历所有 Area (1-6)
    for area_id in range(1, 7):
        area_name = f'Area_{area_id}'
        area_path = os.path.join(ORIGINAL_ROOT, area_name)

        if not os.path.exists(area_path):
            continue

        # 遍历该 Area 下的所有房间 (文件夹)
        room_folders = [d for d in os.listdir(area_path) if os.path.isdir(os.path.join(area_path, d))]

        print(f"正在处理 {area_name} ({len(room_folders)} 个房间)...")
        for room in tqdm(room_folders):
            # 原始数据的标注文件通常在 Annotations 文件夹内
            anno_path = os.path.join(area_path, room, 'Annotations')
            if not os.path.exists(anno_path):
                continue

            # 输出文件名: Area_1_conferenceRoom_1.npy
            out_filename = os.path.join(OUTPUT_ROOT, f'{area_name}_{room}.npy')
            collect_point_label(anno_path, out_filename)

    print("数据预处理完成！")


if __name__ == '__main__':
    main()