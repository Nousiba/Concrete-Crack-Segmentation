import cv2, numpy as np
def negative(x): return 255-np.asarray(x,dtype=np.uint8)
def gamma(x,gamma=.8): return np.uint8(np.clip(255*(np.asarray(x,dtype=float)/255)**gamma,0,255))
def contrast_stretch(x):
 x=np.asarray(x,dtype=float); lo,hi=np.percentile(x,[1,99]); return np.zeros_like(x,dtype=np.uint8) if hi<=lo else np.uint8(np.clip((x-lo)*255/(hi-lo),0,255))
def hist_equalize_numpy(x):
 x=np.asarray(x,dtype=np.uint8); h=np.bincount(x.ravel(),minlength=256); c=h.cumsum(); nz=c[c>0]
 if len(nz)==0 or c[-1]==nz[0]: return x.copy()
 lut=np.clip(np.round((c-nz[0])*255/(c[-1]-nz[0])),0,255).astype('uint8'); return lut[x]
def hist_equalize_cv(x): return cv2.equalizeHist(np.asarray(x,dtype='uint8'))
def mean_blur(x,k=3): return cv2.blur(x,(k,k),borderType=cv2.BORDER_REFLECT)
def gaussian_blur(x,k=3): return cv2.GaussianBlur(x,(k,k),0,borderType=cv2.BORDER_REFLECT)
def median_blur(x,k=3): return cv2.medianBlur(x,k)
