import cv2, numpy as np
def add_noise(gray,kind='gaussian',level=10,seed=42):
 rng=np.random.default_rng(seed); x=np.asarray(gray,dtype=float)
 if kind=='gaussian': y=x+rng.normal(0,level,x.shape)
 elif kind=='salt_pepper':
  y=x.copy(); n=max(1,int(level*x.size)); ids=rng.choice(x.size,min(n,x.size),replace=False); y.flat[ids[:n//2]]=0; y.flat[ids[n//2:]]=255
 elif kind=='speckle': y=x+x*rng.normal(0,level,x.shape)
 elif kind=='poisson': y=rng.poisson(np.maximum(x,0)*level/255)*255/max(level,1)
 else: raise ValueError(kind)
 return np.uint8(np.clip(y,0,255))
def restore(x,method='median',k=3):
 if method=='mean': return cv2.blur(x,(k,k),borderType=cv2.BORDER_REFLECT)
 if method=='gaussian': return cv2.GaussianBlur(x,(k,k),0,borderType=cv2.BORDER_REFLECT)
 if method=='median': return cv2.medianBlur(x,k)
 raise ValueError(method)
