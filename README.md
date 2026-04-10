# DSegU-Net: Diffusion-Driven Style Transfer for Visible-Light Pupil Segmentation

## Setup

```bash
# Create conda environment
conda create -n StyleID python=3.8
conda activate StyleID

# Install dependencies
pip install -r requirements.txt

```
## Usage
```
python test_single_pupil_segmentation.py \
    --image ./data/content.jpg \
    --style ./data/style.jpg \
    --seg_model ./models/DSegU-Net.pth \
    --output ./output/visualization.png \
    --visualize
```


