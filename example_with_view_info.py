"""
Pi3X Inference with Full View Information
保存每个像素的 3D 坐标、相机位姿、置信度等信息
"""
import torch
import argparse
import numpy as np
import os
from pi3.utils.basic import load_multimodal_data, write_ply
from pi3.utils.geometry import depth_edge
from pi3.models.pi3x import Pi3X


def save_view_data(output_dir, imgs, res, masks):
    """
    保存每个视角的详细数据
    
    输出:
    - 每个视角的 PLY 文件 (包含像素坐标信息)
    - 相机位姿 .npy
    - 所有数据的 .npz 汇总
    """
    os.makedirs(output_dir, exist_ok=True)
    
    num_views = imgs.shape[1]
    H, W = imgs.shape[2], imgs.shape[3]
    
    # 保存相机位姿
    camera_poses = res['camera_poses'][0].cpu().numpy()  # (N, 4, 4)
    np.save(os.path.join(output_dir, 'camera_poses.npy'), camera_poses)
    print(f"Saved camera poses: {camera_poses.shape}")
    
    # 获取世界坐标点云 (和 example_mm.py 一样)
    world_points = res['points'][0].cpu().numpy()  # (N, H, W, 3)
    local_points = res['local_points'][0].cpu().numpy()  # (N, H, W, 3)
    conf = torch.sigmoid(res['conf'][..., 0]).cpu().numpy()  # (N, H, W)
    colors = imgs[0].permute(0, 2, 3, 1).cpu().numpy()  # (N, H, W, 3)
    
    all_points = []
    all_colors = []
    all_view_idx = []
    all_pixel_coords = []
    all_local_points = []
    
    for view_idx in range(num_views):
        view_mask = masks[view_idx].cpu().numpy()  # (H, W)
        
        # 世界坐标 (用于合并点云)
        pts_world = world_points[view_idx][view_mask]  # (M, 3)
        # 相机坐标 (用于单独视角)
        pts_local = local_points[view_idx][view_mask]  # (M, 3)
        col = colors[view_idx][view_mask]  # (M, 3)
        
        # 像素坐标 (u, v)
        y_coords, x_coords = np.where(view_mask)
        pixel_coords = np.stack([x_coords, y_coords], axis=1)  # (M, 2)
        
        # 保存单独视角的点云 (相机坐标)
        view_ply_path = os.path.join(output_dir, f'view_{view_idx:02d}.ply')
        write_ply(pts_local, col, view_ply_path)
        
        # 收集世界坐标数据 (用于合并)
        all_points.append(pts_world)
        all_colors.append(col)
        all_view_idx.append(np.full(len(pts_world), view_idx))
        all_pixel_coords.append(pixel_coords)
        all_local_points.append(pts_local)
        
        print(f"View {view_idx}: {len(pts_world)} valid points, saved to {view_ply_path}")
    
    # 合并所有视角 (使用世界坐标)
    all_points = np.concatenate(all_points, axis=0)
    all_colors = np.concatenate(all_colors, axis=0)
    all_view_idx = np.concatenate(all_view_idx, axis=0)
    all_pixel_coords = np.concatenate(all_pixel_coords, axis=0)
    all_local_points = np.concatenate(all_local_points, axis=0)
    
    # 保存合并的点云 (带视角索引)
    combined_ply_path = os.path.join(output_dir, 'combined.ply')
    write_ply(all_points, all_colors, combined_ply_path)
    print(f"Saved combined point cloud: {len(all_points)} points")
    
    # 保存完整数据到 NPZ
    npz_path = os.path.join(output_dir, 'full_data.npz')
    np.savez_compressed(
        npz_path,
        points=all_points,              # (M, 3) 世界坐标
        colors=all_colors,              # (M, 3) RGB
        view_idx=all_view_idx,          # (M,) 视角索引
        pixel_coords=all_pixel_coords,  # (M, 2) 像素坐标 (u, v)
        camera_poses=camera_poses,      # (N, 4, 4) 相机位姿
        confidence=conf,                # (N, H, W) 置信度
    )
    print(f"Saved full data to {npz_path}")
    
    # 生成使用说明
    readme = f"""# Pi3X 推理结果说明

## 文件说明

| 文件 | 说明 |
|------|------|
| camera_poses.npy | 相机位姿矩阵, shape: {camera_poses.shape} |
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
    print(f"3D point: {{point_3d}}")

# 方法 2: 直接从 local_points 获取 (更高效)
# local_points[view_idx, v, u] = (x, y, z) 相机坐标系
local_points = data['local_points']  # 需要从模型输出获取
```

## 坐标系统

- **相机位姿**: OpenCV 格式 (Right-Down-Forward)
- **local_points**: 相机坐标系下的 3D 坐标
- **points**: 世界坐标系下的 3D 坐标 (通过 camera_poses 转换)
"""
    
    with open(os.path.join(output_dir, 'README.md'), 'w') as f:
        f.write(readme)
    
    print(f"\n✅ All data saved to: {output_dir}")
    return {
        'num_views': num_views,
        'num_points': len(all_points),
        'image_size': (H, W)
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run inference with Pi3X and save full view information.")
    
    parser.add_argument("--data_path", type=str, default='examples/skating.mp4',
                        help="Path to the input image directory or a video file.")
    parser.add_argument("--output_dir", type=str, default='output_with_view_info',
                        help="Directory to save output files.")
    parser.add_argument("--interval", type=int, default=-1,
                        help="Interval to sample image. Default: 1 for images dir, 10 for video")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Path to the model checkpoint file.")
    parser.add_argument("--device", type=str, default='cuda',
                        help="Device to run inference on.")
                         
    args = parser.parse_args()
    if args.interval < 0:
        args.interval = 10 if args.data_path.endswith('.mp4') else 1
    print(f'Sampling interval: {args.interval}')

    # 1. Prepare model
    print(f"Loading model...")
    device = torch.device(args.device)
    if args.ckpt is not None:
        model = Pi3X().to(device).eval()
        if args.ckpt.endswith('.safetensors'):
            from safetensors.torch import load_file
            weight = load_file(args.ckpt)
        else:
            weight = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(weight, strict=False)
    else:
        model = Pi3X.from_pretrained("yyfz233/Pi3X").to(device).eval()

    # 2. Prepare input data
    poses = None
    depths = None
    intrinsics = None

    conditions = dict(
        intrinsics=intrinsics,
        poses=poses,
        depths=depths
    )

    imgs, conditions = load_multimodal_data(args.data_path, conditions, interval=args.interval, device=device) 

    # 3. Infer
    print("Running model inference...")
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    
    with torch.no_grad():
        with torch.amp.autocast('cuda' if torch.cuda.is_available() else 'cpu', dtype=dtype):
            res = model(
                imgs=imgs, 
                **conditions
            )

    # 4. Process mask
    masks = torch.sigmoid(res['conf'][..., 0]) > 0.1
    non_edge = ~depth_edge(res['local_points'][..., 2], rtol=0.03)
    masks = torch.logical_and(masks, non_edge)[0]

    # 5. Save with view information
    info = save_view_data(args.output_dir, imgs, res, masks)
    print(f"\nSummary: {info['num_views']} views, {info['num_points']} points, image size: {info['image_size']}")
