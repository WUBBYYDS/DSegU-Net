"""
Style Transfer + Pupil Segmentation Pipeline
核心思路：风格化图像 -> 分割 -> 椭圆拟合 -> 绘制在原始图像上
"""

import os
import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import sys
import argparse
import yaml
import gc

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

# 导入风格迁移模块
from src.pipeline.style_transfer import StyleTransferPipeline

# 导入分割模型
from UNET7 import U_Net

import torchvision.transforms as transforms
from skimage.measure import label, regionprops


class StyleBasedPupilSegmentation:
    """
    基于风格迁移的瞳孔分割
    """

    def __init__(self,
                 style_config_path: str,
                 segmentation_model_path: str,
                 device: str = 'cuda'):
        """
        初始化管道
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 加载风格迁移模型
        print("Loading style transfer model...")
        with open(style_config_path, 'r') as f:
            style_config = yaml.safe_load(f)

        # 强制使用256x256以减少显存
        style_config['image_size'] = 256
        self.style_transfer = StyleTransferPipeline(style_config)

        # 加载分割模型
        print("Loading segmentation model...")
        self.segmentation_model = U_Net(img_ch=3, output_ch=1).to(self.device)
        self.segmentation_model.load_state_dict(
            torch.load(segmentation_model_path, map_location=self.device)
        )
        self.segmentation_model.eval()

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

        print(f"Pipeline initialized on {self.device}")

    def fit_ellipse(self, mask):
        """
        从分割mask中拟合椭圆
        """
        labeled_mask = label(mask)
        regions = regionprops(labeled_mask)

        if len(regions) == 0:
            return None, None

        largest = max(regions, key=lambda x: x.area)
        y0, x0 = largest.centroid
        orientation = largest.orientation
        minor_axis = largest.minor_axis_length
        major_axis = largest.major_axis_length

        return (int(x0), int(y0)), (major_axis / 2, minor_axis / 2, np.degrees(orientation))

    def draw_ellipse(self, image, ellipse_params, color=(0, 255, 0), thickness=2):
        """
        在图像上绘制椭圆
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        vis = image.copy()
        center, (a, b, angle) = ellipse_params

        if center is not None:
            cv2.ellipse(vis, center, (int(b), int(a)), -angle, 0, 360, color, thickness)
            cv2.circle(vis, center, 3, color, -1)

        return vis

    def process_image(self,
                      image_path: str,
                      style_path: str,
                      output_path: str = None,
                      save_stylized: bool = False):
        """
        处理单张图像
        """
        print(f"\n{'=' * 60}")
        print(f"Processing: {Path(image_path).name}")
        print(f"{'=' * 60}")

        # 1. 加载原始图像
        print("[1/6] Loading original image...")
        original_image = Image.open(image_path).convert('RGB')
        original_size = original_image.size  # (width, height)
        original_np = np.array(original_image)
        print(f"  Original size: {original_size}")

        # 2. 将原始图像缩放到256x256用于风格化和分割
        print("[2/6] Resizing to 256x256 for style transfer...")
        image_256 = original_image.resize((256, 256), Image.Resampling.LANCZOS)

        # 3. 风格化 (输出256x256)
        print("[3/6] Applying style transfer...")

        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            temp_path = tmp_file.name
            image_256.save(temp_path)

        try:
            stylized_tensor = self.style_transfer.stylize(
                content_image=temp_path,
                style_image=style_path,
                output_path=None
            )
        finally:
            os.unlink(temp_path)

        # 风格化图像 (256x256)
        stylized_np_256 = stylized_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        stylized_np_256 = (stylized_np_256 * 255).astype(np.uint8)
        print(f"  Stylized size: {stylized_np_256.shape[:2]}")

        # 4. 分割（在256x256上进行）
        print("[4/6] Performing pupil segmentation...")
        stylized_pil = Image.fromarray(stylized_np_256)
        stylized_tensor_256 = self.transform(stylized_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            seg_output = self.segmentation_model(stylized_tensor_256)
            seg_mask_256 = (seg_output > 0.5).float().cpu().numpy().squeeze()

        # 清理显存
        del stylized_tensor_256
        torch.cuda.empty_cache()
        gc.collect()

        # 5. 【关键】将分割mask缩放到原始尺寸
        print("[5/6] Resizing mask to original size...")
        seg_mask_original = cv2.resize(seg_mask_256.astype(np.float32), original_size, interpolation=cv2.INTER_NEAREST)

        # 6. 【关键】在原始尺寸的mask上拟合椭圆
        print("[6/6] Fitting ellipse on original mask...")
        ellipse_center, ellipse_axes = self.fit_ellipse(seg_mask_original)

        if ellipse_center is None:
            print("  Warning: No pupil detected!")
            result_image = original_np
        else:
            print(f"  Pupil detected at center: {ellipse_center}")
            print(f"  Axes: {ellipse_axes[0]:.1f} x {ellipse_axes[1]:.1f}")
            print(f"  Angle: {ellipse_axes[2]:.1f}°")

            # 在原始图像上绘制椭圆
            result_image = self.draw_ellipse(original_np, (ellipse_center, ellipse_axes), color=(0, 255, 0),
                                             thickness=3)

        # 将风格化图像缩放到原始尺寸（用于保存）
        stylized_np_original = cv2.resize(stylized_np_256, original_size, interpolation=cv2.INTER_LANCZOS4)

        # 保存结果
        if output_path:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

            result_pil = Image.fromarray(result_image)
            result_pil.save(output_path)
            print(f"\nResult saved to: {output_path}")

            if save_stylized:
                stylized_save_path = output_path.replace('.jpg', '_stylized.jpg').replace('.png', '_stylized.png')
                Image.fromarray(stylized_np_original).save(stylized_save_path)
                print(f"Stylized image saved to: {stylized_save_path}")

        return result_image, (
        ellipse_center, ellipse_axes), stylized_np_original, seg_mask_original, seg_mask_256, stylized_np_256

    def visualize_pipeline(self, image_path: str, style_path: str, output_path: str):
        """
        生成完整的可视化流程图
        """
        import matplotlib.pyplot as plt

        print("\n" + "=" * 80)
        print("GENERATING PIPELINE VISUALIZATION")
        print("=" * 80)

        # 处理图像
        result_image_original, ellipse_params, stylized_np_original, seg_mask_original, seg_mask_256, stylized_np_256 = self.process_image(
            image_path=image_path,
            style_path=style_path,
            output_path=None,
            save_stylized=False
        )

        # 加载原始图像
        original_image = Image.open(image_path).convert('RGB')
        original_np = np.array(original_image)
        original_size = original_np.shape[:2][::-1]

        # 加载风格图像并缩放到原始尺寸
        style_image = Image.open(style_path).convert('RGB')
        style_np = np.array(style_image)
        style_resized = cv2.resize(style_np, original_size, interpolation=cv2.INTER_LANCZOS4)

        # 在256x256的风格化图像上绘制椭圆（用于显示图5）
        # 注意：需要将椭圆参数从原始尺寸缩放到256x256
        if ellipse_params[0] is not None:
            scale_x = 256 / original_size[0]
            scale_y = 256 / original_size[1]
            center_256 = (int(ellipse_params[0][0] * scale_x), int(ellipse_params[0][1] * scale_y))
            axes_256 = (ellipse_params[1][0] * scale_x, ellipse_params[1][1] * scale_y, ellipse_params[1][2])
            ellipse_256 = (center_256, axes_256)
            stylized_with_ellipse_256 = self.draw_ellipse(stylized_np_256, ellipse_256, color=(0, 255, 0), thickness=2)
            stylized_with_ellipse = cv2.resize(stylized_with_ellipse_256, original_size,
                                               interpolation=cv2.INTER_LANCZOS4)
        else:
            stylized_with_ellipse = stylized_np_original

        # 创建可视化
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 第一行
        axes[0, 0].imshow(original_np)
        axes[0, 0].set_title(f'1. Original Image')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(style_resized)
        axes[0, 1].set_title(f'2. Style Image')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(stylized_np_original)
        axes[0, 2].set_title(f'3. Stylized Image')
        axes[0, 2].axis('off')

        # 第二行
        axes[1, 0].imshow(seg_mask_original, cmap='gray')
        axes[1, 0].set_title(f'4. Pupil Segmentation Mask')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(stylized_with_ellipse)
        axes[1, 1].set_title(f'5. Ellipse on Stylized')
        axes[1, 1].axis('off')

        axes[1, 2].imshow(result_image_original)
        axes[1, 2].set_title(f'6. Final Result (Ellipse on Original)')
        axes[1, 2].axis('off')

        plt.suptitle('Style Transfer for Improved Pupil Segmentation Pipeline', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Pipeline visualization saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Style-based Pupil Segmentation Pipeline")

    parser.add_argument('--image', type=str, required=True, help='输入图像路径')
    parser.add_argument('--style', type=str, required=True, help='风格图像路径')
    parser.add_argument('--seg_model', type=str, required=True, help='分割模型权重路径')
    parser.add_argument('--output', type=str, default='./output', help='输出目录或文件路径')
    parser.add_argument('--style_config', type=str, default='configs/default_config.yaml', help='风格迁移配置文件')
    parser.add_argument('--batch_dir', type=str, default=None, help='批量处理目录')
    parser.add_argument('--save_stylized', action='store_true', help='保存风格化图像')
    parser.add_argument('--visualize', action='store_true', help='生成管道可视化图')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pipeline = StyleBasedPupilSegmentation(
        style_config_path=args.style_config,
        segmentation_model_path=args.seg_model
    )

    if args.batch_dir:
        print("Batch processing not implemented in this version")
    else:
        if args.visualize:
            output_path = args.output if args.output.endswith(('.png', '.jpg')) else os.path.join(args.output,
                                                                                                  'pipeline_visualization.png')
            pipeline.visualize_pipeline(
                image_path=args.image,
                style_path=args.style,
                output_path=output_path
            )
        else:
            output_path = args.output if args.output.endswith(('.png', '.jpg')) else os.path.join(args.output,
                                                                                                  'result.jpg')
            result, ellipse, _, _, _, _ = pipeline.process_image(
                image_path=args.image,
                style_path=args.style,
                output_path=output_path,
                save_stylized=args.save_stylized
            )

            if ellipse[0] is not None:
                print(f"\n✓ Pupil detected! Center: {ellipse[0]}")
            else:
                print(f"\n✗ No pupil detected!")

    print(f"\nDone!")


if __name__ == "__main__":
    main()