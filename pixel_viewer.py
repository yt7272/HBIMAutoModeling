import os
import numpy as np
import gradio as gr
from PIL import Image


class Pixel3DViewer:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.data = np.load(os.path.join(data_dir, 'full_data.npz'))
        self.camera_poses = np.load(os.path.join(data_dir, 'camera_poses.npy'))
        
        points = self.data['points']
        colors = (self.data['colors'] * 255).astype(np.uint8)
        view_idx = self.data['view_idx']
        pixel_coords = self.data['pixel_coords']
        
        # 图片实际尺寸
        self.img_height = pixel_coords[:, 1].max() + 1
        self.img_width = pixel_coords[:, 0].max() + 1
        
        self.view_data = {}
        for v in range(8):
            mask = view_idx == v
            self.view_data[v] = {
                'points': points[mask],
                'colors': colors[mask],
                'pixel_coords': pixel_coords[mask],
            }
        
        self.image_dir = self._find_image_dir(data_dir)
    
    def _find_image_dir(self, data_dir):
        data_dir_name = os.path.basename(data_dir).replace('_view_info_v2', '').replace('_view_info', '')
        possible_dirs = [
            os.path.join('examples', data_dir_name),
            os.path.join('examples', data_dir_name.replace('_v2', '')),
            'examples/house',
            'examples/skating.mp4',
            'examples/parkour',
        ]
        for path in possible_dirs:
            if os.path.exists(path):
                return path
        return 'examples/house'
    
    def get_views(self):
        return list(self.view_data.keys())
    
    def get_image_for_view(self, view_idx):
        img_path = os.path.join(self.image_dir, f'image_{view_idx}.png')
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_dir, sorted(os.listdir(self.image_dir))[view_idx])
        img = Image.open(img_path)
        # 缩放到 NPZ 中存储的尺寸
        img = img.resize((self.img_width, self.img_height), Image.Resampling.LANCZOS)
        return img
    
    def get_clicked_point(self, view_idx, click_data, display_size=None):
        if view_idx is None:
            return "请先选择视角", "点击图片获取坐标"
        
        view_idx = int(view_idx)
        
        if click_data is None:
            return "请先在图片上点击", "点击图片获取坐标"
        
        vd = self.view_data[view_idx]
        click_x = int(click_data[0])
        click_y = int(click_data[1])
        
        # 如果有显示尺寸，缩放坐标到原始尺寸
        if display_size is not None:
            display_w, display_h = display_size
            scale_x = self.img_width / display_w
            scale_y = self.img_height / display_h
            click_x = int(click_x * scale_x)
            click_y = int(click_y * scale_y)
        
        pixel_coords = vd['pixel_coords']
        points = vd['points']
        
        dist = np.sqrt((pixel_coords[:, 0] - click_x)**2 + (pixel_coords[:, 1] - click_y)**2)
        nearest_idx = np.argmin(dist)
        
        point_3d = points[nearest_idx]
        
        info = f"""## 点击结果

| 属性 | 值 |
|------|-----|
| 视角 | {view_idx} |
| 像素坐标 (u, v) | ({click_x}, {click_y}) |
| 世界坐标 (x, y, z) | ({point_3d[0]:.4f}, {point_3d[1]:.4f}, {point_3d[2]:.4f}) |
| 距离最近点 | {dist[nearest_idx]:.2f} pixel |
"""
        
        point_str = f"({point_3d[0]:.4f}, {point_3d[1]:.4f}, {point_3d[2]:.4f})"
        
        return info, point_str


def create_app(data_dir):
    viewer = Pixel3DViewer(data_dir)
    
    with gr.Blocks(title="Pi3X Pixel -> 3D Viewer") as app:
        gr.Markdown("# Pi3X: 像素 -> 3D 点查询器")
        gr.Markdown("选择视角 -> 点击图片中的像素 -> 获取对应 3D 坐标")
        
        with gr.Row():
            with gr.Column(scale=1):
                view_slider = gr.Slider(
                    minimum=0, 
                    maximum=len(viewer.get_views())-1, 
                    step=1, 
                    value=0,
                    label="视角 (View Index)",
                    interactive=True
                )
                image_click = gr.Image(
                    type="pil",
                    label="点击图片获取 3D 坐标",
                    interactive=True,
                )
            
            with gr.Column(scale=1):
                click_info = gr.Markdown("点击图片后显示结果")
                point_output = gr.Textbox(label="3D 坐标 (x, y, z)", lines=2)
                gr.Markdown("""
                ### 使用说明
                1. 拖动滑块选择视角 (0-7)
                2. 点击图片上的任意位置
                3. 系统会找到最近的 3D 点并显示坐标
                
                **坐标系统**: OpenCV 格式
                """)
        
        def update_image(view_idx):
            img = viewer.get_image_for_view(int(view_idx))
            return img, "选择视角后点击图片"
        
        def on_click(evt: gr.SelectData):
            view_idx = view_slider.value
            click_data = evt.index
            info, point_str = viewer.get_clicked_point(view_idx, click_data)
            return info, point_str
        
        view_slider.change(update_image, view_slider, [image_click, click_info])
        image_click.select(on_click, None, [click_info, point_output])
        
        app.load(lambda: (viewer.get_image_for_view(0), "选择视角后点击图片"), outputs=[image_click, click_info])
    
    return app


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='examples/house_view_info')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    
    app = create_app(args.data_dir)
    app.launch(server_name="0.0.0.0", server_port=args.port, share=True)
