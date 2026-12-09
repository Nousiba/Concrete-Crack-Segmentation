import cv2, numpy as np
def otsu_numpy(gray):
 x=np.asarray(gray,dtype=np.uint8); hist=np.bincount(x.ravel(),minlength=256).astype(float); p=hist/x.size; w=np.cumsum(p); mu=np.cumsum(p*np.arange(256)); mt=mu[-1]; den=w*(1-w); s=np.zeros(256); ok=den>0; s[ok]=(mt*w[ok]-mu[ok])**2/den[ok]; return int(np.argmax(s))
def segment(gray,method='otsu',block=31,C=5):
 x=np.asarray(gray,dtype=np.uint8)
 if method=='fixed': t=127; return (x<t).astype('uint8'),t
 if method=='otsu': t=otsu_numpy(x); return (x<t).astype('uint8'),t
 if method=='adaptive':
  block=block+1 if block%2==0 else block
  return (cv2.adaptiveThreshold(x,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,C)>0).astype('uint8'),None
 raise ValueError(method)
def sobel_magnitude(gray):
 x=np.asarray(gray,dtype='float32'); gx=cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3); return cv2.convertScaleAbs(cv2.magnitude(gx,gy))
