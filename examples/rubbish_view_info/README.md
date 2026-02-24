# Pi3X 推理结果说明

## 文件说明

| 文件 | 说明 |
|------|------|
| camera_poses.npy | 相机位姿矩阵, shape: (6, 4, 4) |
| view_XX.ply | 第 XX 个视角的点云 |
| combined.ply | 合并后的点云 |
| full_data.npz | 完整数据 |

## full_data.npz 内容

```python
data = np.load('full_data.npz')

data['points']        # (M, 3) 世界坐标系下的 3D 点
data['colors']        # (M, 3) RGB 颜色
data['view_idx']      # (M,) 第几个视角 (0, 1, 2, ...)
data['pixel_coords']  # (M, 2) 像素坐标 (u, v)
data['camera_poses']  # (N, 4, 4) 相机位姿矩阵
data['confidence']    # (N, H, W) 置信度图
```

## 像素到 3D 点的映射

```python
import numpy as np

data = np.load('full_data.npz')

# 查找特定像素对应的 3D 点
target_view = 0      # 视角索引
target_u = 100       # 像素列
target_v = 200       # 像素行

# 方法 1: 通过保存的数据查找
mask = (data['view_idx'] == target_view)
view_pixel_coords = data['pixel_coords'][mask]

# 找到匹配像素的索引
matching_idx = np.where(
    (view_pixel_coords[:, 0] == target_u) & 
    (view_pixel_coords[:, 1] == target_v)
)[0]

if len(matching_idx) > 0:
    point_3d = data['points'][mask][matching_idx[0]]
    print(f"3D point: {point_3d}")

# 方法 2: 直接从 local_points 获取 (更高效)
# local_points[view_idx, v, u] = (x, y, z) 相机坐标系
local_points = data['local_points']  # 需要从模型输出获取
```

## 坐标系统

- **相机位姿**: OpenCV 格式 (Right-Down-Forward)
- **local_points**: 相机坐标系下的 3D 坐标
- **points**: 世界坐标系下的 3D 坐标 (通过 camera_poses 转换)
