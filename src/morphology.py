import cv2, numpy as np
def kernel(size=3,shape='ellipse'):
 typ={'rect':cv2.MORPH_RECT,'cross':cv2.MORPH_CROSS,'ellipse':cv2.MORPH_ELLIPSE}[shape]; return cv2.getStructuringElement(typ,(size,size))
def refine(mask,size=3,shape='ellipse',min_area=4):
 x=(np.asarray(mask)>0).astype('uint8'); k=kernel(size,shape); x=cv2.morphologyEx(x,cv2.MORPH_OPEN,k); x=cv2.morphologyEx(x,cv2.MORPH_CLOSE,k); n,l,s,_=cv2.connectedComponentsWithStats(x,8); out=np.zeros_like(x)
 for i in range(1,n):
  if s[i,cv2.CC_STAT_AREA]>=min_area: out[l==i]=1
 return out
