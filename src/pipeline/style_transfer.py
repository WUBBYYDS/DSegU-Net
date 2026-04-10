"""
Style Transfer Module for DSegU-Net
Based on StyleID: DDIM inversion + attention injection
Directly uses ldm modules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import copy
from PIL import Image
from torchvision import transforms
from omegaconf import OmegaConf
import os
import sys
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import from ldm
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


class FeatureStore:
    """Store attention features during DDIM inversion"""

    def __init__(self, num_steps: int, gamma: float, tau: float):
        self.num_steps = num_steps
        self.feat_maps = [{
            'config': {
                'gamma': gamma,
                'T': tau,
                'timestep': i,
            }
        } for i in range(num_steps)]
        self.idx_time_dict = {}
        self.time_idx_dict = {}

    def init_time_mapping(self, timesteps: np.ndarray):
        """Initialize time step mapping"""
        time_range = np.flip(timesteps)
        for i, t in enumerate(time_range):
            self.idx_time_dict[int(t)] = i
            self.time_idx_dict[i] = int(t)

    def save_feature(self, feature_map: torch.Tensor, filename: str, time: int):
        """Save feature map at specific timestep"""
        cur_idx = self.idx_time_dict[time]
        self.feat_maps[cur_idx][filename] = feature_map

    def get_features(self) -> List:
        """Get all stored features"""
        return copy.deepcopy(self.feat_maps)


class StyleTransfer(nn.Module):
    """
    Training-free style transfer via DDIM inversion and attention injection.
    Based on official StyleID implementation.
    """

    def __init__(self, config: Dict):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config

        # Model parameters
        self.ddim_steps = config.get('ddim_steps', 50)
        self.ddim_eta = config.get('ddim_eta', 0.0)
        self.gamma = config.get('gamma', 0.75)
        self.tau = config.get('tau', 1.5)
        self.start_step = config.get('start_step', 49)  # Starting step for injection
        self.target_layers = config.get('target_layers', [6, 7, 8, 9, 10, 11])
        self.image_size = config.get('image_size', 256)

        # StyleID specific options
        self.without_init_adain = config.get('without_init_adain', False)
        self.without_attn_injection = config.get('without_attn_injection', False)

        # Load pretrained diffusion model
        self._load_model()

        # Feature storage
        self.feat_store = None
        self.unet_model = None

        self.cached_style_path = None
        self.cached_style_z_enc = None
        self.cached_style_features = None
        self.cached_style_img = None

        # Precompute time schedules
        self._init_schedule()

        print(f"StyleTransfer initialized on {self.device}")
        print(f"  gamma={self.gamma}, tau={self.tau}, steps={self.ddim_steps}")
        print(f"  without_init_adain={self.without_init_adain}")
        print(f"  without_attn_injection={self.without_attn_injection}")

    def _load_model(self):
        """Load pretrained LDM from checkpoint"""
        config_path = self.config.get('model_config', 'models/ldm/stable-diffusion-v1/v1-inference.yaml')
        ckpt_path = self.config.get('ckpt', 'models/ldm/stable-diffusion-v1/sd-v1-4.ckpt')

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Model config not found: {config_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        print(f"Loading model from {ckpt_path}")

        # Load config
        model_config = OmegaConf.load(config_path)

        # Load checkpoint
        pl_sd = torch.load(ckpt_path, map_location="cpu")
        if "state_dict" in pl_sd:
            sd = pl_sd["state_dict"]
        elif "sd" in pl_sd:
            sd = pl_sd["sd"]
        else:
            sd = pl_sd

        # Instantiate model
        self.model = instantiate_from_config(model_config.model)
        self.model.load_state_dict(sd, strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Get submodules
        self.unet = self.model.model.diffusion_model
        self.unet_model = self.model.model.diffusion_model
        self.vae = self.model.first_stage_model
        self.cond_stage = self.model.cond_stage_model

        print("Model loaded successfully")

    def _init_schedule(self):
        """Initialize DDIM sampling schedule"""
        self.sampler = DDIMSampler(self.model)
        self.sampler.make_schedule(
            ddim_num_steps=self.ddim_steps,
            ddim_eta=self.ddim_eta,
            verbose=False
        )

        # Create time mappings
        time_range = np.flip(self.sampler.ddim_timesteps)
        self.idx_time_dict = {int(t): i for i, t in enumerate(time_range)}
        self.time_idx_dict = {i: int(t) for i, t in enumerate(time_range)}

    def load_image(self, image_path: str) -> torch.Tensor:
        """
        Load and preprocess image to [-1, 1] range

        Args:
            image_path: Path to image

        Returns:
            Image tensor [1, 3, H, W] in range [-1, 1]
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = Image.open(image_path).convert('RGB')
        x, y = img.size

        # Center crop to square
        crop_size = min(x, y)
        img = transforms.CenterCrop(crop_size)(img)

        # Resize
        img = img.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)

        # Convert to tensor and normalize to [-1, 1]
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        img = 2. * img - 1.

        return img

    def save_image(self, tensor: torch.Tensor, path: str):
        """
        Save image tensor to file

        Args:
            tensor: Image tensor in range [-1, 1] or [0, 1]
            path: Output path
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Convert to [0, 1] if in [-1, 1]
        if tensor.min() < 0:
            tensor = (tensor + 1) / 2

        # Convert to numpy and save
        img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        img = (img * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(img).save(path)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """
        Encode image to latent space

        Args:
            image: Image tensor [1, 3, H, W] in range [-1, 1]

        Returns:
            Latent tensor [1, C, H//f, W//f]
        """
        with torch.no_grad():
            image = image.to(self.device)
            z = self.model.encode_first_stage(image)
            z = self.model.get_first_stage_encoding(z)
        return z

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to image space

        Args:
            latent: Latent tensor [1, C, H, W]

        Returns:
            Image tensor [1, 3, H*8, W*8] in range [0, 1]
        """
        with torch.no_grad():
            x = self.model.decode_first_stage(latent)
            x = torch.clamp((x + 1.0) / 2.0, min=0.0, max=1.0)
        return x

    def save_feature_maps(self, blocks, i: int, feature_type: str = "output_block"):
        """
        Extract and save attention features from U-Net blocks

        Args:
            blocks: U-Net blocks
            i: Current timestep index
            feature_type: Type of block ('output_block' or 'input_block')
        """
        block_idx = 0
        for block in blocks:
            if len(block) > 1 and "SpatialTransformer" in str(type(block[1])):
                if block_idx in self.target_layers:
                    # Get attention q, k, v from self-attention
                    transformer = block[1].transformer_blocks[0]

                    # These are tensors in the original implementation
                    if hasattr(transformer.attn1, 'q') and isinstance(transformer.attn1.q, torch.Tensor):
                        q = transformer.attn1.q
                        k = transformer.attn1.k
                        v = transformer.attn1.v

                        # Get current timestep
                        current_time = self.time_idx_dict.get(i, i)

                        # Save features
                        self.feat_store.save_feature(q, f"{feature_type}_{block_idx}_self_attn_q", current_time)
                        self.feat_store.save_feature(k, f"{feature_type}_{block_idx}_self_attn_k", current_time)
                        self.feat_store.save_feature(v, f"{feature_type}_{block_idx}_self_attn_v", current_time)
            block_idx += 1

    def ddim_sampler_callback(self, pred_x0, xt, i):
        """Callback during DDIM sampling to save features"""
        self.save_feature_maps(self.unet.output_blocks, i, "output_block")
        self.feat_store.save_feature(xt, 'z_enc', self.time_idx_dict.get(i, i))

    @torch.no_grad()
    def ddim_inversion(self,
                       latent: torch.Tensor,
                       save_features: bool = False) -> Tuple[torch.Tensor, List]:
        """
        DDIM inversion to extract features (following official StyleID)

        Args:
            latent: Input latent [B, C, H, W]
            save_features: Whether to save attention features

        Returns:
            z_enc: Inverted latent
            features: List of features at each timestep
        """
        # Initialize feature store if saving
        if save_features:
            self.feat_store = FeatureStore(self.ddim_steps, self.gamma, self.tau)
            self.feat_store.init_time_mapping(self.sampler.ddim_timesteps)

        # Get unconditional conditioning
        uc = self.model.get_learned_conditioning([""])

        # Calculate end step
        end_step = self.time_idx_dict.get(self.ddim_steps - 1 - self.start_step, None)

        # Perform inversion
        if save_features:
            z_enc, _ = self.sampler.encode_ddim(
                latent.clone(),
                num_steps=self.ddim_steps,
                unconditional_conditioning=uc,
                end_step=end_step,
                callback_ddim_timesteps=self.ddim_steps,
                img_callback=self.ddim_sampler_callback
            )
            # Get z_enc from stored features (official implementation)
            z_enc = self.feat_store.feat_maps[0].get('z_enc', z_enc)
            features = self.feat_store.get_features()
        else:
            z_enc, _ = self.sampler.encode_ddim(
                latent.clone(),
                num_steps=self.ddim_steps,
                unconditional_conditioning=uc,
                end_step=end_step,
                callback_ddim_timesteps=None,
                img_callback=None
            )
            features = []

        return z_enc, features

    @staticmethod
    def adain(content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """
        Adaptive Instance Normalization (following official StyleID)

        Args:
            content: Content latent
            style: Style latent

        Returns:
            Stylized latent with style statistics
        """
        cnt_mean = content.mean(dim=[0, 2, 3], keepdim=True)
        cnt_std = content.std(dim=[0, 2, 3], keepdim=True)
        sty_mean = style.mean(dim=[0, 2, 3], keepdim=True)
        sty_std = style.std(dim=[0, 2, 3], keepdim=True)

        output = ((content - cnt_mean) / (cnt_std + 1e-8)) * sty_std + sty_mean
        return output

    def merge_features(self, content_features: List, style_features: List) -> Optional[List]:
        """
        Merge content and style features following official StyleID logic

        Args:
            content_features: Features from content image
            style_features: Features from style image

        Returns:
            Merged features for generation
        """
        if not content_features or not style_features:
            return None

        # Initialize merged feature maps
        merged = [{
            'config': {
                'gamma': self.gamma,
                'T': self.tau,
                'timestep': i,
            }
        } for i in range(self.ddim_steps)]

        # Merge features according to official implementation
        for i in range(len(merged)):
            # Only inject after start_step
            if i < (self.ddim_steps - self.start_step):
                continue

            if i >= len(content_features) or i >= len(style_features):
                continue

            cnt_feat = content_features[i]
            sty_feat = style_features[i]

            # Official StyleID merging: query uses content, key/value uses style
            for key in sty_feat.keys():
                if key == 'config':
                    continue

                if key.endswith('q'):
                    # Query: use content features (no gamma blending)
                    if key in cnt_feat:
                        merged[i][key] = cnt_feat[key]
                elif key.endswith('k') or key.endswith('v'):
                    # Key/Value: use style features
                    merged[i][key] = sty_feat[key]

        return merged

    @torch.no_grad()
    def stylize(self,
                content_image: Union[str, torch.Tensor],
                style_image: Union[str, torch.Tensor],
                output_path: Optional[str] = None) -> torch.Tensor:
        """
        Main style transfer function following official StyleID

        Args:
            content_image: Path to content image or image tensor
            style_image: Path to style image or image tensor
            output_path: Optional path to save result

        Returns:
            Stylized image tensor [1, 3, H, W] in range [0, 1]
        """
        print("\n" + "=" * 60)
        print("Starting Style Transfer")
        print("=" * 60)

        # 1. Load images
        print("\n[1/5] Loading images...")
        if isinstance(content_image, str):
            content_img = self.load_image(content_image).to(self.device)
            print(f"  Content: {content_image}")
        else:
            content_img = content_image.to(self.device)

        if isinstance(style_image, str):
            style_img = self.load_image(style_image).to(self.device)
            print(f"  Style: {style_image}")
        else:
            style_img = style_image.to(self.device)

        # 2. Encode to latent space
        print("[2/5] Encoding to latent space...")
        content_z = self.encode(content_img)
        style_z = self.encode(style_img)

        # 3. DDIM inversion with feature extraction
        print("[3/5] Extracting content features via DDIM inversion...")
        content_z_enc, content_features = self.ddim_inversion(content_z, save_features=True)

        print("[3/5] Extracting style features via DDIM inversion...")
        style_z_enc, style_features = self.ddim_inversion(style_z, save_features=True)

        # 4. AdaIN initialization (following official implementation)
        print("[4/5] Applying AdaIN initialization...")
        if self.without_init_adain:
            init_z = content_z_enc
            print("  AdaIN disabled")
        else:
            init_z = self.adain(content_z_enc, style_z_enc)
            print("  AdaIN applied to inverted latents")

        # 5. Merge features
        print("[4/5] Merging content and style features...")
        if self.without_attn_injection:
            merged_features = None
            print("  Attention injection disabled")
        else:
            merged_features = self.merge_features(content_features, style_features)
            print("  Attention injection enabled")

        # 6. Generate with feature injection
        print("[5/5] Generating stylized image with DDIM sampling...")
        shape = [content_z_enc.shape[1], content_z_enc.shape[2], content_z_enc.shape[3]]

        samples_ddim, _ = self.sampler.sample(
            S=self.ddim_steps,
            batch_size=1,
            shape=shape,
            verbose=False,
            unconditional_conditioning=self.model.get_learned_conditioning([""]),
            eta=self.ddim_eta,
            x_T=init_z,
            injected_features=merged_features,
            start_step=self.start_step,
        )

        # 7. Decode to image space
        print("[5/5] Decoding to image space...")
        result = self.decode(samples_ddim)

        # 8. Save if requested
        if output_path:
            self.save_image(result, output_path)
            print(f"\nResult saved to: {output_path}")

        print("\n" + "=" * 60)
        print("Style Transfer Complete!")
        print("=" * 60)

        return result

    def batch_stylize(self,
                      content_dir: str,
                      style_path: str,
                      output_dir: str,
                      save_comparisons: bool = True):
        """
        Batch process multiple content images with single style image (with caching)
        """
        print("\n" + "=" * 60)
        print("Starting Batch Style Transfer")
        print("=" * 60)

        # Create output directories
        stylized_dir = os.path.join(output_dir, 'stylized')
        comp_dir = os.path.join(output_dir, 'comparisons') if save_comparisons else None

        os.makedirs(stylized_dir, exist_ok=True)
        if save_comparisons:
            os.makedirs(comp_dir, exist_ok=True)

        # 检查是否可以使用缓存的风格特征
        use_cache = (self.cached_style_path == style_path and
                     self.cached_style_features is not None)

        if use_cache:
            print(f"\n[1/4] Using cached style image: {style_path}")
            style_img = self.cached_style_img
            style_z_enc = self.cached_style_z_enc
            style_features = self.cached_style_features
        else:
            # Load style image once
            print(f"\n[1/4] Loading style image: {style_path}")
            style_img = self.load_image(style_path).to(self.device)
            style_z = self.encode(style_img)

            # Extract style features once
            print("[2/4] Extracting style features (one-time)...")
            style_z_enc, style_features = self.ddim_inversion(style_z, save_features=True)

            # Cache style features
            self.cached_style_path = style_path
            self.cached_style_img = style_img
            self.cached_style_z_enc = style_z_enc
            self.cached_style_features = style_features
            print(f"  Style features cached for future use")

        # Get all content images
        content_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
            content_paths.extend(Path(content_dir).glob(ext))

        content_paths = sorted([str(p) for p in content_paths])
        print(f"\n[3/4] Found {len(content_paths)} content images")

        # Process each content image
        successful = 0
        for i, content_path in enumerate(content_paths, 1):
            try:
                print(f"\n[{i}/{len(content_paths)}] Processing: {Path(content_path).name}")

                # Load content
                content_img = self.load_image(content_path).to(self.device)
                content_z = self.encode(content_img)

                # Extract content features
                content_z_enc, content_features = self.ddim_inversion(content_z, save_features=True)

                # AdaIN initialization
                if self.without_init_adain:
                    init_z = content_z_enc
                else:
                    init_z = self.adain(content_z_enc, style_z_enc)

                # Merge features
                if self.without_attn_injection:
                    merged_features = None
                else:
                    merged_features = self.merge_features(content_features, style_features)

                # Generate
                shape = [content_z_enc.shape[1], content_z_enc.shape[2], content_z_enc.shape[3]]
                samples_ddim, _ = self.sampler.sample(
                    S=self.ddim_steps,
                    batch_size=1,
                    shape=shape,
                    verbose=False,
                    unconditional_conditioning=self.model.get_learned_conditioning([""]),
                    eta=self.ddim_eta,
                    x_T=init_z,
                    injected_features=merged_features,
                    start_step=self.start_step,
                )

                # Decode
                result = self.decode(samples_ddim)

                # Save result
                basename = Path(content_path).stem
                style_name = Path(style_path).stem
                out_path = os.path.join(stylized_dir, f"{basename}_stylized_{style_name}.png")
                self.save_image(result, out_path)

                # Save comparison if requested
                if save_comparisons:
                    comp_path = os.path.join(comp_dir, f"{basename}_comparison.png")
                    self._save_comparison(content_img, result, comp_path, style_img)

                successful += 1

            except Exception as e:
                print(f"  Error processing {content_path}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n[4/4] Batch processing complete!")
        print(f"  Successfully processed: {successful}/{len(content_paths)} images")
        print(f"  Results saved to: {output_dir}")
        print("=" * 60)

    def clear_cache(self):
        """清除缓存的风格特征"""
        self.cached_style_path = None
        self.cached_style_z_enc = None
        self.cached_style_features = None
        self.cached_style_img = None
        print("Style cache cleared")

    def _save_comparison(self, content, stylized, path, style=None):
        """
        Save vertical comparison: content | stylized | (optional style)

        Args:
            content: Content image tensor [1, 3, H, W] in [-1, 1]
            stylized: Stylized image tensor [1, 3, H, W] in [0, 1]
            path: Output path
            style: Optional style image tensor
        """

        def to_numpy(img):
            if img.min() < 0:  # Convert from [-1, 1] to [0, 1]
                img = (img + 1) / 2
            img = img.squeeze(0).permute(1, 2, 0).cpu().numpy()
            img = (img * 255).clip(0, 255).astype(np.uint8)
            return img

        content_np = to_numpy(content)
        stylized_np = to_numpy(stylized)

        if style is not None:
            style_np = to_numpy(style)
            # Vertical stack: content | stylized | style
            comparison = np.vstack([content_np, stylized_np, style_np])
        else:
            # Vertical stack: content | stylized
            comparison = np.vstack([content_np, stylized_np])

        # Save
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(comparison).save(path)


# Simple wrapper for backward compatibility
class StyleTransferPipeline(StyleTransfer):
    """Wrapper class for backward compatibility"""
    pass