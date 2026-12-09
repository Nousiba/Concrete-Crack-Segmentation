import argparse
from pathlib import Path
import cv2
from src.pipeline import run_pipeline

def main():
 p=argparse.ArgumentParser(description='Classical concrete crack segmentation')
 p.add_argument('image',help='Path to an RGB concrete image')
 p.add_argument('--pipeline',choices=['A','B','C'],default='C')
 p.add_argument('--output',default='outputs/predicted_mask.png')
 args=p.parse_args(); bgr=cv2.imread(args.image)
 if bgr is None: raise FileNotFoundError(args.image)
 rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); mask,area,stages=run_pipeline(rgb,{'pipeline':args.pipeline})
 out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(out),mask*255)
 print(f'Pipeline: {args.pipeline}\nCrack area: {area:.3f}%\nMask saved: {out}')
if __name__=='__main__': main()
