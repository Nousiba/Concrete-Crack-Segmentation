import time
import pandas as pd
from .data import load_pair
from .pipeline import run_pipeline
from .metrics import iou,precision_recall

def evaluate_pairs(pairs,config=None):
 rows=[]
 for _,r in pairs.iterrows():
  rgb,_,gt=load_pair(r.image,r.mask); start=time.perf_counter(); pred,area,_=run_pipeline(rgb,config); elapsed=time.perf_counter()-start
  p,rec=precision_recall(pred,gt); rows.append({'image':r.get('key',r.image),'iou':iou(pred,gt),'precision':p,'recall':rec,'crack_area_percent':area,'time_s':elapsed})
 df=pd.DataFrame(rows)
 summary={'n_images':len(df),'mean_iou':float(df.iou.mean()),'std_iou':float(df.iou.std(ddof=1)) if len(df)>1 else 0.0,'best_image':str(df.loc[df.iou.idxmax(),'image']),'best_iou':float(df.iou.max()),'worst_image':str(df.loc[df.iou.idxmin(),'image']),'worst_iou':float(df.iou.min()),'mean_time_s':float(df.time_s.mean())}
 return df,summary
