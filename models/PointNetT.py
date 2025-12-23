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

def offset2bincount(offset: torch.Tensor) -> torch.Tensor:
    # offset: (B,) cumulative count, e.g. [n0, n0+n1, ...]
    return torch.diff(F.pad(offset, (1, 0), value=0))

def batch2offset(batch: torch.Tensor) -> torch.Tensor:
    # batch: (N,) int64
    B = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
    bincount = torch.bincount(batch, minlength=B)
    return torch.cumsum(bincount, dim=0).to(torch.int32)

def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    bincount = offset2bincount(offset).to(torch.long)
    return torch.arange(len(bincount), device=offset.device).repeat_interleave(bincount)
# ==============================================================================
# 1. 核心类自主实现：Point (智能数据容器)
#    完全遵循官方设计思路：管理 Batch、Grid 坐标、序列化顺序
# ==============================================================================

class Point(dict):
    def __init__(self, data_dict):
        super().__init__(data_dict)
        # 官方约定：batch/offset 二者有其一即可，自动补齐 :contentReference[oaicite:6]{index=6}
        if "batch" not in self and "offset" in self:
            self["batch"] = offset2batch(self["offset"]).to(torch.long)
        elif "offset" not in self and "batch" in self:
            self["offset"] = batch2offset(self["batch"])

    @property
    def feat(self): return self["feat"]
    @feat.setter
    def feat(self, v): self["feat"] = v

    @property
    def coord(self): return self["coord"]
    @property
    def batch(self): return self["batch"]
    @property
    def offset(self): return self["offset"]
    @property
    def grid_coord(self): return self["grid_coord"]

    def serialization(self, order=("z",), depth=None, shuffle_orders=False):
        # 1) grid_coord
        if "grid_coord" not in self:
            assert {"coord", "grid_size"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0],
                self["grid_size"],
                rounding_mode="trunc"
            ).int()

        # 2) depth 自适应（官方逻辑）
        if depth is None:
            depth = int(self.grid_coord.max()).bit_length()
        self["serialized_depth"] = depth
        assert depth <= 16  # 官方约束 :contentReference[oaicite:8]{index=8}
        assert depth * 3 + len(self.offset).bit_length() <= 63  # 官方约束 :contentReference[oaicite:9]{index=9}

        # 3) code / order / inverse 为 (k, n) 结构 :contentReference[oaicite:10]{index=10}
        if isinstance(order, str):
            order = (order,)
        code = [official_encode(self.grid_coord, self.batch, depth=depth, order=o) for o in order]
        code = torch.stack(code)  # (k, n)
        order_idx = torch.argsort(code, dim=1)  # (k, n)

        n = code.shape[1]
        inverse = torch.zeros_like(order_idx).scatter_(
            dim=1,
            index=order_idx,
            src=torch.arange(n, device=order_idx.device).repeat(code.shape[0], 1),
        )

        if shuffle_orders:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order_idx = order_idx[perm]
            inverse = inverse[perm]

        self["serialized_code"] = code
        self["serialized_order"] = order_idx
        self["serialized_inverse"] = inverse

    def sparsify(self, pad=96):
        # 官方：sparse_shape 基于 grid_coord 动态生成，避免固定 [2048]^3 :contentReference[oaicite:11]{index=11}
        if "grid_coord" not in self:
            assert {"coord", "grid_size"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0],
                self["grid_size"],
                rounding_mode="trunc"
            ).int()

        sparse_shape = (torch.max(self.grid_coord, dim=0).values + pad).tolist()
        self["sparse_shape"] = sparse_shape
        indices = torch.cat([self.batch.unsqueeze(-1).int(), self.grid_coord.int()], dim=1).contiguous()
        self["sparse_indices"] = indices

        if spconv is not None:
            bs = int(self.batch.max().item()) + 1
            self["sparse_conv_feat"] = spconv.SparseConvTensor(
                features=self.feat,
                indices=indices,
                spatial_shape=sparse_shape,
                batch_size=bs,
            )

# ==============================================================================
# 2. 核心类自主实现：Block (PTv3 Transformer Block)
#    结构：CPE -> Attention (Serialized) -> MLP
# ==============================================================================

class SerializedAttention(nn.Module):
    def __init__(self, channels, num_heads, patch_size_max=1024, order_index=0,
                 attn_drop=0.0, proj_drop=0.0, enable_flash=False):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.scale = (channels // num_heads) ** -0.5
        self.order_index = order_index
        self.enable_flash = enable_flash  # 这里建议 False：无需 flash_attn，也能按官方逻辑避免跨样本 patch
        self.patch_size_max = patch_size_max
        self.patch_size = 0 if not enable_flash else patch_size_max

        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.proj = nn.Linear(channels, channels, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    @torch.no_grad()
    def get_padding_and_inverse(self, point: Point):
        # 官方缓存键 :contentReference[oaicite:13]{index=13}
        pad_key, unpad_key, cu_key = "pad", "unpad", "cu_seqlens_key"
        if pad_key in point and unpad_key in point and cu_key in point:
            return point[pad_key], point[unpad_key], point[cu_key]

        offset = point.offset
        bincount = offset2bincount(offset)
        K = self.patch_size

        bincount_pad = (torch.div(bincount + K - 1, K, rounding_mode="trunc") * K)
        mask_pad = bincount > K  # 官方：仅当点数大于 patch_size 才 pad :contentReference[oaicite:14]{index=14}
        bincount_pad = (~mask_pad) * bincount + mask_pad * bincount_pad

        _offset = F.pad(offset, (1, 0))
        _offset_pad = F.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
        pad = torch.arange(_offset_pad[-1], device=offset.device)
        unpad = torch.arange(_offset[-1], device=offset.device)

        cu_seqlens = []
        for i in range(len(offset)):
            unpad[_offset[i]:_offset[i+1]] += _offset_pad[i] - _offset[i]
            if bincount[i] != bincount_pad[i]:
                # 官方：pad 的部分用该样本最后一个完整 patch 的尾部复制填充 :contentReference[oaicite:15]{index=15}
                pad[_offset_pad[i+1] - K + (bincount[i] % K): _offset_pad[i+1]] = \
                    pad[_offset_pad[i+1] - 2*K + (bincount[i] % K): _offset_pad[i+1] - K]
            pad[_offset_pad[i]:_offset_pad[i+1]] -= _offset_pad[i] - _offset[i]
            cu_seqlens.append(torch.arange(_offset_pad[i], _offset_pad[i+1], step=K,
                                           dtype=torch.int32, device=offset.device))

        point[pad_key] = pad
        point[unpad_key] = unpad
        point[cu_key] = F.pad(torch.cat(cu_seqlens), (0, 1), value=_offset_pad[-1])
        return point[pad_key], point[unpad_key], point[cu_key]

    def forward(self, point: Point):
        # 关键：关闭 flash 时，按官方做法把 patch_size 自动缩到当前 batch 内最小点数
        if not self.enable_flash:
            self.patch_size = min(int(offset2bincount(point.offset).min().item()), self.patch_size_max)

        H, K, C = self.num_heads, self.patch_size, self.channels
        pad, unpad, _ = self.get_padding_and_inverse(point)

        order = point["serialized_order"][self.order_index][pad]
        inverse = unpad[point["serialized_inverse"][self.order_index]]

        qkv = self.qkv(point.feat)[order]  # (N', 3C)
        q, k, v = qkv.reshape(-1, K, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)   # (Npatch, H, K, K)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        feat = (attn @ v).transpose(1, 2).reshape(-1, C)

        feat = feat[inverse]
        feat = self.proj_drop(self.proj(feat))
        point.feat = feat
        return point



class PTv3Block(nn.Module):
    def __init__(self, channels, num_heads, patch_size_max, cpe_key, order_index=0):
        super().__init__()
        self.channels = channels

        # CPE：按官方思路，依赖 point.sparse_conv_feat + indice_key :contentReference[oaicite:18]{index=18}
        if spconv is not None:
            self.cpe_conv = spconv.SubMConv3d(
                channels, channels, kernel_size=3, bias=True, indice_key=cpe_key
            )
            self.cpe_fc = nn.Linear(channels, channels, bias=False)
            self.cpe_ln = nn.LayerNorm(channels)
        else:
            self.cpe_conv = None

        self.norm1 = nn.LayerNorm(channels)
        self.attn = SerializedAttention(
            channels=channels,
            num_heads=num_heads,
            patch_size_max=patch_size_max,
            order_index=order_index,
            enable_flash=False,  # 建议先关掉，先稳定训练
        )

        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, point: Point):
        # --- CPE ---
        if self.cpe_conv is not None:
            if "sparse_conv_feat" not in point:
                point.sparsify()
            s = point["sparse_conv_feat"]
            s = self.cpe_conv(s)
            cpe_feat = self.cpe_ln(self.cpe_fc(s.features))
            point.feat = point.feat + cpe_feat
            point["sparse_conv_feat"] = s.replace_feature(point.feat)

        # --- Attention (Pre-Norm) ---
        shortcut = point.feat
        point.feat = self.norm1(point.feat)
        point = self.attn(point)
        point.feat = shortcut + point.feat

        # --- MLP (Pre-Norm) ---
        shortcut = point.feat
        x = self.norm2(point.feat)
        point.feat = shortcut + self.mlp(x)

        # 官方：Block 末尾把 sparse_conv_feat 的 feature 同步 :contentReference[oaicite:19]{index=19}
        if spconv is not None and "sparse_conv_feat" in point:
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(point.feat)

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
    def __init__(self, in_channels, num_blocks, order_type, grid_size,
                 num_heads=8, patch_size=1024):
        super().__init__()
        self.order_type = order_type
        self.grid_size = float(grid_size)

        self.blocks = nn.ModuleList()
        cpe_key = f"dec_stage_{order_type}_{in_channels}"
        for i in range(num_blocks):
            self.blocks.append(
                PTv3Block(
                    channels=in_channels,
                    num_heads=num_heads,
                    patch_size_max=patch_size,
                    cpe_key=cpe_key,
                    order_index=0,  # 本 stage 只有一个 order
                )
            )

    def forward(self, x, xyz):
        B, C, N = x.shape
        device = x.device

        feat_flat = x.permute(0, 2, 1).reshape(-1, C).contiguous()
        coord_flat = xyz.permute(0, 2, 1).reshape(-1, 3).contiguous()
        batch_idx = torch.arange(B, device=device).repeat_interleave(N)

        point = Point({
            "coord": coord_flat,
            "feat": feat_flat,
            "batch": batch_idx,
            "grid_size": self.grid_size,
            # offset 会在 Point.__init__ 里自动由 batch 生成 :contentReference[oaicite:21]{index=21}
        })

        point.serialization(order=(self.order_type,), depth=None, shuffle_orders=False)
        point.sparsify(pad=96)

        for block in self.blocks:
            point = block(point)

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
        self.dec1_ptv3 = PTv3DecoderStage(in_channels=512, num_blocks=2, order_type="z", grid_size=0.32)
        self.fp1 = PointNetFeaturePropagation(in_channel=512 + 256, mlp=[256, 256])

        # Dec 2: Transposed Z, 2 Blocks, Grid=0.16
        self.dec2_ptv3 = PTv3DecoderStage(in_channels=256, num_blocks=2, order_type="z-trans", grid_size=0.16)
        self.fp2 = PointNetFeaturePropagation(in_channel=256 + 128, mlp=[128, 128])

        # Dec 3: Hilbert, 4 Blocks, Grid=0.08
        self.dec3_ptv3 = PTv3DecoderStage(in_channels=128, num_blocks=4, order_type="hilbert", grid_size=0.08)
        self.fp3 = PointNetFeaturePropagation(in_channel=128 + 64, mlp=[64, 64])

        # Dec 4: Transposed Hilbert, 2 Blocks, Grid=0.04
        self.dec4_ptv3 = PTv3DecoderStage(in_channels=64, num_blocks=2, order_type="hilbert-trans", grid_size=0.04)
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


