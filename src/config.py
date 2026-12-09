from pathlib import Path
DATA_ROOT = Path('/content/drive/MyDrive/CrackDataset/CrackDataset')
RGB_DIR = DATA_ROOT/'rgb'
MASK_DIR = DATA_ROOT/'BW'
SEED = 42
CONFIG = {'pipeline':'C','threshold':'otsu','blur_kernel':3,'morph_size':3,'morph_shape':'ellipse','min_area':4}
