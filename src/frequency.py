import numpy as np
def filter_frequency(gray,kind='gaussian',cutoff=30,order=2,pass_type='low'):
 x=np.asarray(gray,dtype=float); h,w=x.shape; F=np.fft.fftshift(np.fft.fft2(x)); yy,xx=np.indices((h,w)); d=np.hypot(yy-h//2,xx-w//2); d0=max(float(cutoff),1e-6)
 if kind=='ideal': H=(d<=d0).astype(float)
 elif kind=='gaussian': H=np.exp(-(d*d)/(2*d0*d0))
 elif kind=='butterworth': H=1/(1+(d/d0)**(2*order))
 else: raise ValueError(kind)
 if pass_type=='high': H=1-H
 out=np.real(np.fft.ifft2(np.fft.ifftshift(F*H)))
 return np.uint8(np.clip(out,0,255)),np.log1p(np.abs(F)),H
