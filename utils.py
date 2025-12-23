import numpy as np
import torch
import matplotlib.pyplot as plt
import os

# S3DIS 13类颜色表 (用于输出 .ply 文件可视化)
S3DIS_COLOR_MAP = {
    0: [0, 255, 0],  # ceiling
    1: [0, 0, 255],  # floor
    2: [0, 255, 255],  # wall
    3: [255, 255, 0],  # beam
    4: [255, 0, 255],  # column
    5: [100, 100, 255],  # window
    6: [200, 200, 100],  # door
    7: [170, 120, 200],  # table
    8: [255, 0, 0],  # chair
    9: [200, 100, 100],  # sofa
    10: [10, 200, 100],  # bookcase
    11: [200, 200, 200],  # board
    12: [50, 50, 50]  # clutter
}


class IOStream:
    """同时输出日志到控制台和文件"""

    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


class S3DISMetric:
    """精度评定：计算 mIoU, OA, mAcc"""

    def __init__(self, num_classes=13):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))

    def update(self, preds, targets):
        if isinstance(preds, torch.Tensor): preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor): targets = targets.detach().cpu().numpy()

        preds = preds.flatten()
        targets = targets.flatten()

        # 过滤掉无效标签 (如有)
        valid_mask = (targets >= 0) & (targets < self.num_classes)
        preds = preds[valid_mask]
        targets = targets[valid_mask]

        x = self.num_classes * targets.astype(np.int64) + preds.astype(np.int64)
        bincount = np.bincount(x, minlength=self.num_classes ** 2)
        self.confusion_matrix += bincount.reshape(self.num_classes, self.num_classes)

    def compute(self):
        intersection = np.diag(self.confusion_matrix)
        ground_truth_set = self.confusion_matrix.sum(axis=1)
        predicted_set = self.confusion_matrix.sum(axis=0)
        union = ground_truth_set + predicted_set - intersection
        iou = intersection / (union + 1e-10)
        miou = np.mean(iou)
        oa = np.sum(intersection) / (np.sum(self.confusion_matrix) + 1e-10)
        class_acc = intersection / (ground_truth_set + 1e-10)
        macc = np.mean(class_acc)
        return oa, macc, miou, iou

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))


def plot_history(loss_list, miou_list, oa_list, save_path):
    """训练结果可视化：绘制 Loss 和 Accuracy 曲线"""
    plt.figure(figsize=(10, 5))

    # 绘制 Loss
    plt.subplot(1, 2, 1)
    plt.plot(loss_list, label='Train Loss', color='red')
    plt.title('Loss History')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    # 绘制 Metric
    plt.subplot(1, 2, 2)
    plt.plot(miou_list, label='Val mIoU', color='blue')
    plt.plot(oa_list, label='Val OA', color='green')
    plt.title('Metrics History')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_curves.png'))
    plt.close()


def save_ply_batch(points, labels, preds, epoch, batch_idx, save_path):
    """分割结果可视化：保存为 PLY 文件"""
    # points: [B, N, 6], labels: [B, N], preds: [B, N]
    # 只保存 Batch 中的第一个样本
    pts = points[0].detach().cpu().numpy()  # [N, 6]
    lbl = labels[0].detach().cpu().numpy()  # [N]
    prd = preds[0].detach().cpu().numpy()  # [N]

    xyz = pts[:, 0:3]

    # 生成 GT 颜色
    gt_colors = np.array([S3DIS_COLOR_MAP[l] for l in lbl])
    # 生成 Pred 颜色
    pred_colors = np.array([S3DIS_COLOR_MAP[l] for l in prd])

    # 保存 GT
    _write_ply(os.path.join(save_path, f'ep{epoch}_b{batch_idx}_gt.ply'), xyz, gt_colors)
    # 保存 Pred
    _write_ply(os.path.join(save_path, f'ep{epoch}_b{batch_idx}_pred.ply'), xyz, pred_colors)


def _write_ply(filename, points, colors):
    """写入 PLY 文件的底层辅助函数"""
    header = """ply
format ascii 1.0
element vertex {}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
""".format(len(points))

    with open(filename, 'w') as f:
        f.write(header)
        for i in range(len(points)):
            f.write(
                f"{points[i][0]:.4f} {points[i][1]:.4f} {points[i][2]:.4f} {int(colors[i][0])} {int(colors[i][1])} {int(colors[i][2])}\n")