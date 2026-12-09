from pathlib import Path
import cv2, numpy as np, pandas as pd
from .config import RGB_DIR, MASK_DIR
EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
def index_dir(folder):
 p=Path(folder)
 if not p.exists(): raise FileNotFoundError(p)
 return {x.stem.lower():x for x in p.iterdir() if x.suffix.lower() in EXT}
def build_pairs(rgb_dir=RGB_DIR,mask_dir=MASK_DIR):
 a,b=index_dir(rgb_dir),index_dir(mask_dir); keys=sorted(a.keys()&b.keys())
 report={'rgb':len(a),'masks':len(b),'matched':len(keys),'unmatched_rgb':sorted(a.keys()-b.keys()),'unmatched_masks':sorted(b.keys()-a.keys())}
 return pd.DataFrame([{'key':k,'image':str(a[k]),'mask':str(b[k])} for k in keys]),report
def load_pair(image_path,mask_path):
 bgr=cv2.imread(str(image_path)); m=cv2.imread(str(mask_path),0)
 if bgr is None or m is None: raise ValueError(f'Cannot read {image_path} / {mask_path}')
 rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
 if m.shape!=rgb.shape[:2]: m=cv2.resize(m,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
 return rgb,cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(m>0).astype('uint8')
def split_pairs(pairs,test_fraction=.30,seed=42):
 rng=np.random.default_rng(seed); ix=rng.permutation(len(pairs)); cut=round(len(ix)*(1-test_fraction))
 return pairs.iloc[ix[:cut]].reset_index(drop=True),pairs.iloc[ix[cut:]].reset_index(drop=True)
