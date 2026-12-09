from pathlib import Path
import cv2, numpy as np, pandas as pd
from .config import RGB_DIR, MASK_DIR, MAX_SIDE, SEED
EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
def index_dir(folder):
 p=Path(folder)
 if not p.exists(): raise FileNotFoundError(f'Dataset folder not found: {p}')
 return {x.name.lower():x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXT}
def build_pairs(rgb_dir=RGB_DIR,mask_dir=MASK_DIR):
 a,b=index_dir(rgb_dir),index_dir(mask_dir); common=sorted(a.keys()&b.keys())
 report={'rgb':len(a),'masks':len(b),'matched':len(common),'unmatched_rgb':sorted(a.keys()-b.keys()),'unmatched_masks':sorted(b.keys()-a.keys())}
 return pd.DataFrame([{'key':Path(a[k]).stem,'image':str(a[k]),'mask':str(b[k])} for k in common]),report
def load_pair(image_path,mask_path,max_side=MAX_SIDE):
 bgr=cv2.imread(str(image_path)); m=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
 if bgr is None or m is None: raise ValueError(f'Cannot read {image_path} / {mask_path}')
 rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
 if m.shape!=rgb.shape[:2]: m=cv2.resize(m,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
 if max_side:
  h,w=rgb.shape[:2]; scale=min(1.,float(max_side)/max(h,w))
  if scale<1:
   size=(max(1,round(w*scale)),max(1,round(h*scale)))
   rgb=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA); m=cv2.resize(m,size,interpolation=cv2.INTER_NEAREST)
 gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); gt=(m>0).astype('uint8')
 return rgb,gray,gt
def load_manifest(csv_path,rgb_dir=RGB_DIR,mask_dir=MASK_DIR):
 df=pd.read_csv(csv_path); ri=index_dir(rgb_dir); mi=index_dir(mask_dir); rows=[]
 for _,r in df.iterrows():
  ik=Path(str(r['image'])).name.lower(); mk=Path(str(r['mask'])).name.lower()
  if ik not in ri or mk not in mi: raise FileNotFoundError(f'Manifest pair missing: {ik} / {mk}')
  rows.append({'key':Path(ik).stem,'image':str(ri[ik]),'mask':str(mi[mk])})
 return pd.DataFrame(rows)
def split_pairs(pairs,test_fraction=.30,seed=SEED):
 rng=np.random.default_rng(seed); ix=rng.permutation(len(pairs)); cut=round(len(ix)*(1-test_fraction))
 return pairs.iloc[ix[:cut]].reset_index(drop=True),pairs.iloc[ix[cut:]].reset_index(drop=True)
