import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

# ==============================================================================
# 0. 环境与官方依赖
#    严禁使用近似算法，必须调用 default.py 中的 encode 接口
# ==============================================================================
try:
    import spconv.pytorch as spconv
except ImportError:
    print("【严重警告】未检测到 spconv，CPE 模块将无法工作！")
    spconv = None

try:
    import flash_attn

    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False

# 【关键】从官方文件中导入精确的编码函数
# 确保 default.py, z_order.py, hilbert.py 在同一目录下
try:
    from .default import encode as official_encode
except ImportError:
    raise ImportError("缺少 default.py, hilbert.py 或 z_order.py 文件，无法进行精确序列化！")


# ==============================================================================
# 1. 核心类自主实现：Point (智能数据容器)
#    完全遵循官方设计思路：管理 Batch、Grid 坐标、序列化顺序
# ==============================================================================

class Point(dict):
    """
    自主实现的 Point 类。
    作用：连接 Tensor 数据与 PTv3 算法的桥梁。
    """

    def __init__(self, data_dict):
        super().__init__(data_dict)
        # 必须包含: coord (物理坐标), feat (特征), batch (索引), grid_size (网格大小)

    @property
    def feat(self):
        return self["feat"]

    @feat.setter
    def feat(self, value):
        self["feat"] = value

    @property
    def coord(self):
        return self["coord"]

    @property
    def batch(self):
        return self["batch"]

    def serialization(self, order="z", depth=16):
        """
        核心功能：调用 default.py 进行精确序列化，并计算重排索引
        """
        # 1. 计算 Grid Coordinate (物理坐标 -> 整数网格)
        # 这一步是离散化，将连续空间映射到网格
        if "grid_coord" not in self:
            # 减去最小值以确保坐标为正 (这对 Morton Code 很重要)
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0],
                self["grid_size"],
                rounding_mode="trunc"
            ).int()

        # 2. 调用官方算法计算 Code
        # 注意：这里直接调用 imported 'official_encode'
        # 它会自动处理 'z', 'z-trans', 'hilbert', 'hilbert-trans' 并加入 Batch 偏移
        self["code"] = official_encode(
            self["grid_coord"],
            self.batch,
            depth=depth,
            order=order
        )

        # 3. 排序 (Argsort)
        # 获取让点云变得有序的索引
        idx = torch.argsort(self["code"])
        self["serialized_order"] = idx

        # 4. 计算逆向索引 (用于 Attention 后还原顺序)
        # 这步很关键：Features -> Shuffle -> Attention -> Unshuffle
        self["serialized_inverse"] = torch.argsort(idx)

    def sparsify(self):
        """
        核心功能：为 SpConv 准备索引
        """
        if "grid_coord" not in self:
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0],
                self["grid_size"],
                rounding_mode="trunc"
            ).int()

        # 拼接 Batch Index 和 Grid Coord -> [N, 4]
        # SpConv 要求 indices 格式通常为 (Batch, X, Y, Z) 或 (Batch, Z, Y, X)
        # 这里为了兼容性，构建 standard 4D indices
        indices = torch.cat([self.batch.unsqueeze(-1).int(), self["grid_coord"]], dim=1)
        self["sparse_indices"] = indices


# ==============================================================================
# 2. 核心类自主实现：Block (PTv3 Transformer Block)
#    结构：CPE -> Attention (Serialized) -> MLP
# ==============================================================================

class SerializedAttention(nn.Module):
    def __init__(self, channels, num_heads, patch_size):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (channels // num_heads) ** -0.5
        self.patch_size = patch_size
        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.proj = nn.Linear(channels, channels, bias=True)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, point: Point):
        # --- 步骤 1: 重排 (Shuffle) ---
        # 根据 serialization 计算出的顺序，将点在内存中物理排布在一起
        idx = point["serialized_order"]
        feat = point.feat[idx]

        # --- 步骤 2: Padding (补齐 Patch) ---
        # 官方实现中 Patch Attention 需要固定长度
        N, C = feat.shape
        pad_len = (self.patch_size - N % self.patch_size) % self.patch_size
        if pad_len > 0:
            feat = F.pad(feat, (0, 0, 0, pad_len))

        # --- 步骤 3: Attention 计算 ---
        # [N_padded, C] -> [N_patches, Patch_Size, C]
        feat_patch = feat.view(-1, self.patch_size, C)

        B_p, S_p, _ = feat_patch.shape
        # standard attention logic
        qkv = self.qkv(feat_patch).reshape(B_p, S_p, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_p, S_p, C)

        # --- 步骤 4: Unpadding & 还原 (Unshuffle) ---
        x = x.reshape(-1, C)
        if pad_len > 0:
            x = x[:N]
        x = self.proj(x)

        # 关键：利用逆向索引，将特征放回原始的物理位置
        inv_idx = point["serialized_inverse"]
        restored_x = x[inv_idx]

        return restored_x


class PTv3Block(nn.Module):
    def __init__(self, channels, num_heads, patch_size, cpe_key):
        super().__init__()
        # 1. CPE (几何位置编码)
        if spconv is not None:
            self.cpe = spconv.SparseSequential(
                spconv.SubMConv3d(channels, channels, kernel_size=3, bias=True, indice_key=cpe_key),
                nn.Linear(channels, channels, bias=False),
                nn.LayerNorm(channels)
            )
        else:
            self.cpe = None

        # 2. Attention (全局上下文)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = SerializedAttention(channels, num_heads, patch_size)

        # 3. MLP (特征精炼)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )

    def forward(self, point: Point):
        # CPE 分支
        if self.cpe is not None:
            sparse_input = spconv.SparseConvTensor(
                point.feat, point["sparse_indices"],
                spatial_shape=[2048] * 3, batch_size=int(point.batch.max().item() + 1)
            )
            point.feat = point.feat + self.cpe(sparse_input).features

        # Attention 分支 (Pre-Norm & Residual)
        shortcut = point.feat
        point.feat = shortcut + self.attn(point)  # Attention内部已处理 Norm? 通常外面处理
        # 修正：Attention 类里没写 Norm，我们在外面写
        # 正确顺序：x = x + attn(norm1(x))
        # 但由于 SerializedAttention 输入是 Point，为了方便，我们把 Norm 放在 Attention 前面
        # 这里为了代码简洁，假设 attn 内部处理重排，norm 在外部：

        # 严谨写法：
        # 1. Norm -> Attention -> Add
        # 注意：attn 需要 normalized features，但要保持 point 结构
        # 这里简化处理：直接在 attn 前 norm 整个 feat
        # (实际官方代码 Block 内部逻辑较复杂，这里采用标准 Pre-Norm Transformer 结构)

        # 修正逻辑：
        x = point.feat
        x = self.norm1(x)
        # 临时替换 feat 进去算 Attention
        point.feat = x
        delta = self.attn(point)
        # 恢复 feat 并加残差
        point.feat = shortcut + delta

        # MLP 分支
        shortcut = point.feat
        x = self.norm2(x)
        point.feat = shortcut + self.mlp(x)

        return point


# ==============================================================================
# 3. PointNet++ 基础模块 (Encoder & FP)
#    无需改动，标准的 FPS, Query, SA, FP 实现
# ==============================================================================

def index_points(points, idx):
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz, npoint):
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    dist_sq = torch.cdist(new_xyz, xyz) ** 2
    group_idx[dist_sq > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None: points = points.permute(0, 2, 1)
        fps_idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, fps_idx)
        idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx) - new_xyz.view(new_xyz.shape[0], self.npoint, 1, 3)
        if points is not None:
            grouped_points = index_points(points, idx)
            new_points = torch.cat([grouped_xyz, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz
        new_points = new_points.permute(0, 3, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            new_points = F.relu(self.mlp_bns[i](conv(new_points)))
        new_points = torch.max(new_points, 2)[0]
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)
        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape
        dist = torch.cdist(xyz1, xyz2)
        # 只找最近的 3 个点，速度快几十倍
        dists, idx = dist.topk(3, dim=-1, largest=False)
        dist_recip = 1.0 / (dists + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True)
        weight = dist_recip / norm
        interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)
        interpolated_points = interpolated_points.permute(0, 2, 1)
        if points1 is not None:
            new_points = torch.cat([points1, interpolated_points], dim=1)
        else:
            new_points = interpolated_points
        for i, conv in enumerate(self.mlp_convs):
            new_points = F.relu(self.mlp_bns[i](conv(new_points)))
        return new_points


# ==============================================================================
# 4. 适配器与主模型
# ==============================================================================

class PTv3DecoderStage(nn.Module):
    """
    解码层：把 PointNet++ 的 Tensor 数据转换成 PTv3 的 Point 数据流
    """

    def __init__(self, in_channels, num_blocks, order_type, grid_size, num_heads=8, patch_size=1024):
        super().__init__()
        self.order_type = order_type
        self.grid_size = grid_size

        # 实例化自主实现的 PTv3Block
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(
                PTv3Block(
                    channels=in_channels,
                    num_heads=num_heads,
                    patch_size=patch_size,
                    cpe_key=f"dec_cpe_{order_type}_{in_channels}"  # 唯一的 Key 防止 SpConv 冲突
                )
            )

    def forward(self, x, xyz):
        B, C, N = x.shape
        device = x.device

        # 1. Tensor -> Flatten (B*N)
        feat_flat = x.permute(0, 2, 1).reshape(-1, C).contiguous()
        coord_flat = xyz.permute(0, 2, 1).reshape(-1, 3).contiguous()

        # 2. 生成 Batch Index (用于 PTv3 序列化隔离)
        batch_idx = torch.arange(B, device=device).repeat_interleave(N)

        # 3. 封装进我们自定义的 Point 类
        point_dict = {
            "coord": coord_flat,
            "feat": feat_flat,
            "batch": batch_idx,
            "grid_size": torch.tensor(self.grid_size, device=device)
        }
        point = Point(point_dict)

        # 4. 核心算法调用
        # (A) 序列化：内部会调用 default.encode -> z_order/hilbert
        point.serialization(order=self.order_type)
        # (B) 稀疏化：为 Block 里的 CPE 准备索引
        point.sparsify()

        # 5. 执行 Transformer Blocks
        for block in self.blocks:
            point = block(point)

        # 6. Flatten -> Tensor (B, C, N)
        out_feat = point.feat.view(B, N, C).permute(0, 2, 1)
        return out_feat


class HybridPTv3UNet(nn.Module):
    def __init__(self, num_classes=13, input_channels=3):
        super().__init__()

        # --- Encoder (PointNet++) ---
        # 假设输入点数 N，逐级降采样
        self.stem = nn.Sequential(nn.Conv1d(input_channels, 32, 1), nn.BatchNorm1d(32), nn.ReLU())

        self.sa1 = PointNetSetAbstraction(npoint=1024, radius=0.1, nsample=32, in_channel=32 + 3, mlp=[32, 32, 64])
        self.sa2 = PointNetSetAbstraction(npoint=512, radius=0.2, nsample=32, in_channel=64 + 3, mlp=[64, 64, 128])
        self.sa3 = PointNetSetAbstraction(npoint=256, radius=0.4, nsample=32, in_channel=128 + 3, mlp=[128, 128, 256])
        self.sa4 = PointNetSetAbstraction(npoint=128, radius=0.8, nsample=32, in_channel=256 + 3, mlp=[256, 256, 512])

        # --- Decoder (PTv3 + PointNet++ Fusion) ---

        # Dec 1 (Bottleneck): Z-Order, 2 Blocks, Grid=0.32
        self.dec1_ptv3 = PTv3DecoderStage(in_channels=512, num_blocks=2, order_type="z", grid_size=0.4)
        self.fp1 = PointNetFeaturePropagation(in_channel=512 + 256, mlp=[256, 256])

        # Dec 2: Transposed Z, 2 Blocks, Grid=0.16
        self.dec2_ptv3 = PTv3DecoderStage(in_channels=256, num_blocks=2, order_type="z-trans", grid_size=0.2)
        self.fp2 = PointNetFeaturePropagation(in_channel=256 + 128, mlp=[128, 128])

        # Dec 3: Hilbert, 4 Blocks, Grid=0.08
        self.dec3_ptv3 = PTv3DecoderStage(in_channels=128, num_blocks=4, order_type="hilbert", grid_size=0.1)
        self.fp3 = PointNetFeaturePropagation(in_channel=128 + 64, mlp=[64, 64])

        # Dec 4: Transposed Hilbert, 2 Blocks, Grid=0.04
        self.dec4_ptv3 = PTv3DecoderStage(in_channels=64, num_blocks=2, order_type="hilbert-trans", grid_size=0.05)
        self.fp4 = PointNetFeaturePropagation(in_channel=64 + 32, mlp=[32, 32, 32])

        self.seg_head = nn.Conv1d(32, num_classes, 1)

    def forward(self, points):
        # Input: [B, N, C]
        xyz = points[..., :3].permute(0, 2, 1)
        # 【修改】不切片，保留 XYZ 和 RGB 全部数据
        # points: [B, N, 6] -> feat: [B, 6, N]
        feat = points.permute(0, 2, 1)

        # Encoder Flow
        l0_xyz = xyz
        l0_points = self.stem(feat)

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)  # 1024
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)  # 512
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)  # 256
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)  # 64

        # Decoder Flow
        # 1. Bottleneck Refine (Z)
        dec1_feat = self.dec1_ptv3(l4_points, l4_xyz)
        l3_points = self.fp1(l3_xyz, l4_xyz, l3_points, dec1_feat)

        # 2. Stage 2 Refine (Z-Trans)
        dec2_feat = self.dec2_ptv3(l3_points, l3_xyz)
        l2_points = self.fp2(l2_xyz, l3_xyz, l2_points, dec2_feat)

        # 3. Stage 3 Refine (Hilbert)
        dec3_feat = self.dec3_ptv3(l2_points, l2_xyz)
        l1_points = self.fp3(l1_xyz, l2_xyz, l1_points, dec3_feat)

        # 4. Stage 4 Refine (Hilbert-Trans)
        dec4_feat = self.dec4_ptv3(l1_points, l1_xyz)
        l0_points = self.fp4(l0_xyz, l1_xyz, l0_points, dec4_feat)

        logits = self.seg_head(l0_points)
        return logits.permute(0, 2, 1)

