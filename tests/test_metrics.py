import numpy as np
from src.metrics import mse,psnr,iou

def test_hand_calculated_metrics():
 a=np.array([[1,1],[0,0]],dtype=np.uint8); b=np.array([[1,0],[0,0]],dtype=np.uint8)
 assert iou(a,b)==0.5
 assert mse([0,255],[0,0])==32512.5
 assert np.isclose(psnr([0,255],[0,0]),10*np.log10(255**2/32512.5))
