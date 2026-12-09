import numpy as np
from src.enhancement import hist_equalize_numpy,hist_equalize_cv
from src.segmentation import otsu_numpy

def test_histogram_equalization_matches_opencv():
 x=np.array([[0,0,1,1],[2,2,3,3]],dtype=np.uint8)
 assert np.array_equal(hist_equalize_numpy(x),hist_equalize_cv(x))

def test_otsu_threshold_is_valid():
 x=np.array([[0,0,0,255,255,255]],dtype=np.uint8)
 assert otsu_numpy(x) in range(256)
