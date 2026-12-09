import cv2
from .config import CONFIG
from .enhancement import contrast_stretch,gaussian_blur
from .segmentation import segment
from .morphology import refine
def run_pipeline(rgb,config=None):
 c={**CONFIG,**(config or {})}; gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); stages={'gray':gray}; work=gray
 if c['pipeline'] in ('B','C'): work=gaussian_blur(work,int(c['blur_kernel'])); stages['denoised']=work
 if c['pipeline']=='C': work=contrast_stretch(work); stages['enhanced']=work
 method='otsu' if c['pipeline']=='A' else c['threshold']; mask,_=segment(work,method); stages['segmented']=mask
 if c['pipeline']=='C': mask=refine(mask,int(c['morph_size']),c['morph_shape'],int(c['min_area'])); stages['refined']=mask
 return mask,float(mask.mean()*100),stages
