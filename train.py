import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

# 导入自定义模块
from models.PointNetT import HybridPTv3UNet  # 确保 model1.py 在 models 文件夹下
from dataset import S3DISDataset
from utils import IOStream, S3DISMetric, plot_history, save_ply_batch


def main():
    # ================= 配置参数 =================
    EXP_NAME = 'Hybrid_PTv3_Experiment'
    #DATA_PATH = 'D:/Python_Project/灌木点云实例分割/data/S3DIS_npy'  # 指向你的 npy 文件夹
    DATA_PATH = '/root/autodl-tmp/.autodl/data/S3DIS/Stanford3dDataset_v1.2_Aligned_Version/S3DIS_npy'
    SAVE_DIR = './vis_results_area5'

    BATCH_SIZE =32 #根据显存调整，建议 4-16
    NUM_POINTS = 4096  # 输入点数
    EPOCHS = 50
    LR = 0.001
    WEIGHT_DECAY = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 创建输出目录
    SAVE_DIR = f'outputs/{EXP_NAME}_{int(time.time())}'
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(os.path.join(SAVE_DIR, 'visualizations'), exist_ok=True)

    # 日志记录器
    io = IOStream(os.path.join(SAVE_DIR, 'run.log'))
    io.cprint(f"Device: {DEVICE}")
    io.cprint(f"Batch Size: {BATCH_SIZE}, Points: {NUM_POINTS}")

    # ================= 1. 构建数据集 =================
    train_dataset = S3DISDataset(DATA_PATH, num_points=NUM_POINTS, split='train', test_area=5)
    test_dataset = S3DISDataset(DATA_PATH, num_points=NUM_POINTS, split='test', test_area=5)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=10, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=10)

    # ================= 2. 模型初始化 =================
    model = HybridPTv3UNet(num_classes=13, input_channels=6).to(DEVICE)  # Input=6 (XYZ+RGB)

    # 多卡支持 (可选)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # ================= 3. 损失函数与优化器 =================
    # 使用标准交叉熵，可加入 label smoothing 防止过拟合
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    # ================= 4. 训练测试循环 =================
    metric = S3DISMetric(num_classes=13)
    best_miou = 0.0

    history_loss = []
    history_miou = []
    history_oa = []

    for epoch in range(EPOCHS):
        io.cprint(f"\n=== Epoch [{epoch + 1}/{EPOCHS}] ===")

        # --- Train ---
        model.train()
        train_loss = 0.0

        for points, targets in tqdm(train_loader, desc="Training"):
            points, targets = points.to(DEVICE), targets.to(DEVICE)
            # points: [B, N, 6], targets: [B, N]

            optimizer.zero_grad()
            preds = model(points)  # [B, N, 13]

            # CrossEntropy 需要 [B, C, N]
            preds = preds.permute(0, 2, 1)  # [B, 13, N]

            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_loss = train_loss / len(train_loader)
        scheduler.step()
        io.cprint(f"Train Loss: {avg_loss:.4f}")

        # --- Validation & Visualization ---
        model.eval()
        metric.reset()

        with torch.no_grad():
            for i, (points, targets) in enumerate(tqdm(test_loader, desc="Validation")):
                points, targets = points.to(DEVICE), targets.to(DEVICE)

                preds = model(points)  # [B, N, 13]
                preds = preds.permute(0, 2, 1)

                pred_choice = preds.max(1)[1]  # [B, N]
                metric.update(pred_choice, targets)

                # 每隔几个 epoch 保存一次可视化结果 (只存第一个 batch 的第一张图)
                if i == 0 and (epoch % 5 == 0 or epoch == EPOCHS - 1):
                    save_ply_batch(
                        points, targets, pred_choice,
                        epoch + 1, i,
                        os.path.join(SAVE_DIR, 'visualizations')
                    )

        # --- 精度评定 ---
        oa, macc, miou, iou_list = metric.compute()
        io.cprint(f"Val Results - OA: {oa:.4f} | mAcc: {macc:.4f} | mIoU: {miou:.4f}")

        # 记录历史
        history_loss.append(avg_loss)
        history_miou.append(miou)
        history_oa.append(oa)
        plot_history(history_loss, history_miou, history_oa, SAVE_DIR)

        # --- 保存最佳模型 ---
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'best_model.pth'))
            io.cprint(f"New Best mIoU: {best_miou:.4f} (Saved)")

    io.close()


if __name__ == "__main__":
    main()