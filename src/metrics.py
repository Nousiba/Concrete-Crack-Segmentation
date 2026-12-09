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
def precision_recall(a,b):
 a=np.asarray(a)>0; b=np.asarray(b)>0; tp=(a&b).sum(); fp=(a&~b).sum(); fn=(~a&b).sum()
 return (float(tp/(tp+fp)) if tp+fp else 0.,float(tp/(tp+fn)) if tp+fn else 0.)
def hand_check():
 a=np.array([[1,1],[0,0]]); b=np.array([[1,0],[0,0]])
 assert np.isclose(iou(a,b),.5); assert np.isclose(mse([0,255],[0,0]),32512.5)
 print('Hand checks passed: IoU=0.5, MSE=32512.5')
