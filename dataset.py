import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import os


class S3DISDataset(Dataset):
    def __init__(self, data_root, num_points=4096, split='train', test_area=5, block_size=1.0, padding=0.001):
        self.num_points = num_points
        self.block_size = block_size
        self.padding = padding
        self.split = split

        # 搜索所有 .npy 文件
        all_files = glob.glob(os.path.join(data_root, "*.npy"))

        # 划分训练集和验证集
        if split == 'train':
            self.file_paths = [f for f in all_files if f"Area_{test_area}" not in f]
        else:
            self.file_paths = [f for f in all_files if f"Area_{test_area}" in f]

        print(f"[{split}] 加载了 {len(self.file_paths)} 个房间文件。")
        self.file_paths.sort()

    def __len__(self):
        # 训练时放大 epoch 长度，增加采样多样性
        return len(self.file_paths) * 30 if self.split == 'train' else len(self.file_paths) * 5

    def __getitem__(self, index):
        file_idx = index % len(self.file_paths)
        file_path = self.file_paths[file_idx]

        # 1. 加载数据 [N, 7] (XYZRGB + Label)
        # 建议在内存足够时，在 __init__ 中预加载所有数据到 RAM 以加速
        data = np.load(file_path)
        points = data[:, 0:6]  # XYZRGB
        labels = data[:, 6]  # Label

        N_total = points.shape[0]

        # 2. 随机中心切块采样 (Random Block Sampling)
        while True:
            # 随机选一个中心点
            center = points[np.random.choice(N_total)][:3]

            # 定义 Block 边界
            block_min = center - self.block_size / 2.0
            block_max = center + self.block_size / 2.0

            # 找出 Block 内的点索引
            point_idxs = np.where(
                (points[:, 0] >= block_min[0]) & (points[:, 0] <= block_max[0]) &
                (points[:, 1] >= block_min[1]) & (points[:, 1] <= block_max[1])
            )[0]

            # 确保采样到的点不少于 1024 (避免全是空数据)
            if point_idxs.size > 1024:
                break

        # 3. 采样到固定数量 (num_points)
        if point_idxs.size >= self.num_points:
            selected_idxs = np.random.choice(point_idxs, self.num_points, replace=False)
        else:
            selected_idxs = np.random.choice(point_idxs, self.num_points, replace=True)

        # 4. 获取采样数据
        current_points = points[selected_idxs, :]
        current_labels = labels[selected_idxs]

        # 5. 归一化处理 (Normalization)
        xyz = current_points[:, 0:3]
        rgb = current_points[:, 3:6]

        # 归一化坐标：减去 Block 中心
        xyz_norm = xyz - center

        # RGB 归一化到 [0, 1]
        rgb_norm = rgb / 255.0

        # 拼接特征: [x_norm, y_norm, z_norm, R, G, B]
        final_input = np.concatenate((xyz_norm, rgb_norm), axis=1)

        return torch.from_numpy(final_input).float(), torch.from_numpy(current_labels).long()