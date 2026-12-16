# Dataset Information

## Dataset Overview
- **Name:** Concrete Crack Segmentation Dataset
- **Author:** Çağlar Fırat Özgenel
- **Source:** Mendeley Data
- **Publication Date:** April 3, 2019
- **Version:** 1
- **DOI:** 10.17632/jwsn7tfbrp.1
- **URL:** https://data.mendeley.com/datasets/jwsn7tfbrp/1

## Dataset Description
The dataset contains real-world concrete surface images and corresponding pixel-level ground truth masks. The original dataset description reports 458 high-resolution images designed for concrete crack segmentation.

## Dataset Structure
- **rgb:** Original concrete surface images.
- **BW:** Ground truth crack masks.

## Initial Dataset Inspection
- RGB images: 445.
- BW masks: 458.
- Matching image-mask pairs: 445.
- Images without masks: 0.
- Masks without images: 13.

Images and masks are matched by file name; the 13 masks without a photograph are not used. The dataset page describes 458 photographs, so our copy is missing 13 of them.

## Image Specifications
- Color format: RGB.
- Ground truth format: Crack masks.
- Processing resolution: Maximum side of 1024 pixels, preserving aspect ratio.
- Data type: uint8.
- Bit depth: 8 bits per channel.
- Intensity range: 0–255.
- Binary mask values: 0 and 1 after preprocessing.

## Dataset Challenges
- Low contrast.
- Uneven illumination.
- Complex surface textures.
- Thin and irregular cracks.
- Potential image noise.
- Disconnected crack regions.

## Dataset Requirements Verification
- Real-world images: Available.
- Pixel-level ground truth: Available.
- Minimum dataset size: Verified (445 matching image-mask pairs).
- Academic use licence: Verified (CC BY 4.0).
- Google Colab compatibility: Successfully tested.

## Split
311 development and 134 test pairs, fixed in `development_set.csv` and `test_set.csv` at the repository root. All tuning uses the development set.

## Download
```bash
python data/download_dataset.py
```
If that fails, open the dataset page, press "Download All", and run
```bash
python data/download_dataset.py --archive FILE.zip
```
The script unpacks the photographs to `data/CrackDataset/rgb/` and the masks to `data/CrackDataset/BW/`, then checks that every file in the two manifests is present. The raw data is not stored in git.

## Controlled degradation
Gaussian, salt-and-pepper, speckle and Poisson noise with fixed seeds, in `src/data.py`.
