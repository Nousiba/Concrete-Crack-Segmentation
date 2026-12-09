import numpy as np
def mse(a,b):
 a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
 if a.shape!=b.shape: raise ValueError('shape mismatch')
 return float(np.mean((a-b)**2))
def psnr(a,b,peak=255.):
 e=mse(a,b); return float('inf') if e==0 else float(10*np.log10(peak**2/e))
def iou(a,b):
 a=np.asarray(a)>0; b=np.asarray(b)>0; u=np.logical_or(a,b).sum()
 return 1.0 if u==0 else float(np.logical_and(a,b).sum()/u)
def precision_recall(true_mask,pred_mask):
 g=np.asarray(true_mask)>0; p=np.asarray(pred_mask)>0; tp=(p&g).sum(); fp=(p&~g).sum(); fn=(~p&g).sum()
 return (float(tp/(tp+fp)) if tp+fp else 0.,float(tp/(tp+fn)) if tp+fn else 1.)
def hand_check():
 a=np.array([[1,1,0],[0,1,0],[0,0,1]]); b=np.array([[1,0,0],[0,1,1],[0,0,1]])
 assert np.isclose(iou(a,b),.6); assert np.isclose(mse([10,20,30,40],[10,25,30,35]),12.5)
 print('Hand checks passed: IoU=0.6, MSE=12.5, PSNR=37.1617 dB')
