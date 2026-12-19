#!/usr/bin/env python3
"""Run one response-matched Gaussian low-pass check on the CSE281 dev split.

This is one Gaussian pair at D0=35, not a cutoff/filter-family sweep. The
frequency mask follows src/frequency.py. The spatial Gaussian uses shape-based
sigma values derived from that transfer function, a finite 4-sigma kernel,
and wrap padding to match the DFT's periodic boundary. It never modifies repo
files. Processing can be checkpointed with --start-index/--end-index.
"""
from __future__ import annotations
import argparse, csv, math, sys
from pathlib import Path
import cv2
import numpy as np

D0 = 35
TRUNCATE_SIGMA = 4.0
PER_IMAGE_NAME = 'matched_gaussian_per_image.csv'
SUMMARY_NAME = 'matched_gaussian_summary.csv'


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--images-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--start-index',type=int,default=0,help='inclusive, zero-based')
    p.add_argument('--end-index',type=int,default=None,help='exclusive, defaults to 311')
    p.add_argument('--aggregate-only',action='store_true')
    p.add_argument('--limit-images',type=int,default=None,help='smoke-test only')
    return p.parse_args()


def load_inputs(repo,images_dir,limit):
    with (repo/'development_set.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if not rows or 'image' not in rows[0]: raise ValueError('development_set.csv lacks image column')
    names=[r['image'] for r in rows]
    if len(names)!=len(set(names)): raise ValueError('duplicate development image names')
    if limit is None and len(rows)!=311: raise ValueError(f'expected 311 development images, got {len(rows)}')
    paths={p.name.casefold():p for p in images_dir.iterdir() if p.is_file()}
    if len(paths)!=sum(1 for p in images_dir.iterdir() if p.is_file()):
        raise ValueError('duplicate filenames after case-folding')
    rows=rows[:limit] if limit is not None else rows
    selected=[]
    for r in rows:
        p=paths.get(r['image'].casefold())
        if p is None: raise FileNotFoundError(f'missing development image: {r["image"]}')
        selected.append((r['image'],p))
    return selected


def transfer(shape,d0=D0):
    h,w=shape
    u=np.arange(h)-h//2
    v=np.arange(w)-w//2
    distance=np.sqrt(u[:,None]**2+v[None,:]**2)
    mask=np.exp(-(distance**2)/(2*float(d0)**2))
    return mask


def make_spatial_kernel(shape,d0=D0):
    h,w=shape
    sigma_x=w/(2*math.pi*d0)
    sigma_y=h/(2*math.pi*d0)
    rx=math.ceil(TRUNCATE_SIGMA*sigma_x)
    ry=math.ceil(TRUNCATE_SIGMA*sigma_y)
    kx=cv2.getGaussianKernel(2*rx+1,sigma_x,cv2.CV_64F).reshape(-1)
    ky=cv2.getGaussianKernel(2*ry+1,sigma_y,cv2.CV_64F).reshape(-1)
    return {'sigma_x':sigma_x,'sigma_y':sigma_y,'rx':rx,'ry':ry,'kx':kx,'ky':ky}


def spatial_output(image,kernel):
    h,w=image.shape;rx=kernel['rx'];ry=kernel['ry']
    padded=cv2.copyMakeBorder(image,ry,ry,rx,rx,cv2.BORDER_WRAP)
    filtered=cv2.sepFilter2D(padded,cv2.CV_64F,kernel['kx'],kernel['ky'],borderType=cv2.BORDER_CONSTANT)
    return np.clip(filtered[ry:ry+h,rx:rx+w],0,255).astype(np.uint8)


def response_error(shape,kernel,mask):
    h,w=shape;rx=kernel['rx'];ry=kernel['ry']
    spatial_kernel=np.outer(kernel['ky'],kernel['kx'])
    canvas=np.zeros((h,w),dtype=np.float64)
    canvas[:spatial_kernel.shape[0],:spatial_kernel.shape[1]]=spatial_kernel
    canvas=np.roll(canvas,(-ry,-rx),axis=(0,1))
    response=np.abs(np.fft.fftshift(np.fft.fft2(canvas)))
    delta=response-mask
    return float(np.mean(np.abs(delta))),float(np.sqrt(np.mean(delta*delta))),float(np.max(np.abs(delta)))


def mse_psnr(a,b):
    d=np.subtract(a,b,dtype=np.int16).astype(np.int32)
    mse=float(np.mean(d*d,dtype=np.float64))
    psnr=float('inf') if mse==0 else 10*math.log10(255.0**2/mse)
    return mse,psnr


def freq_output(image,mask):
    spectrum=np.fft.fftshift(np.fft.fft2(image.astype(np.float32)))
    return np.clip(np.fft.ifft2(np.fft.ifftshift(spectrum*mask)).real,0,255).astype(np.uint8)


def process_range(repo,selected,outdir,start,end):
    outdir.mkdir(parents=True,exist_ok=True)
    path=outdir/PER_IMAGE_NAME
    mode='w' if start==0 else 'a'
    kernel_cache={};response_cache={}
    with path.open(mode,newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        if mode=='w':
            w.writerow(['image','height','width','d0_bins','sigma_x_pixels','sigma_y_pixels','kernel_width','kernel_height','frequency_mse_vs_clean','frequency_psnr_vs_clean_db','matched_spatial_mse_vs_clean','matched_spatial_psnr_vs_clean_db','spatial_k3_mse_vs_clean','spatial_k3_psnr_vs_clean_db','freq_vs_matched_spatial_mse','freq_vs_matched_spatial_psnr_db','transfer_mean_abs_error','transfer_rmse','transfer_max_abs_error','border_and_truncation'])
        sys.path.insert(0,str(repo/'src'))
        from restoration import restore
        for index in range(start,end):
            name,image_path=selected[index]
            image=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)
            if image is None: raise ValueError(f'cannot decode image {image_path.name}')
            shape=image.shape
            if shape not in kernel_cache:
                kernel_cache[shape]=make_spatial_kernel(shape)
                response_cache[shape]=response_error(shape,kernel_cache[shape],transfer(shape))
            kernel=kernel_cache[shape];mask=transfer(shape)
            frequency=freq_output(image,mask)
            matched=spatial_output(image,kernel)
            k3=restore(image,method='gaussian',k=3)
            mf,pf=mse_psnr(frequency,image);ms,ps=mse_psnr(matched,image);mk,pk=mse_psnr(k3,image)
            pair_mse,pair_psnr=mse_psnr(frequency,matched)
            mae,rmse,mx=response_cache[shape]
            w.writerow([name,shape[0],shape[1],D0,f'{kernel["sigma_x"]:.6f}',f'{kernel["sigma_y"]:.6f}',len(kernel['kx']),len(kernel['ky']),f'{mf:.9f}',f'{pf:.9f}',f'{ms:.9f}',f'{ps:.9f}',f'{mk:.9f}',f'{pk:.9f}',f'{pair_mse:.9f}',f'{pair_psnr:.9f}',f'{mae:.12f}',f'{rmse:.12f}',f'{mx:.12f}','frequency FFT uses periodic boundary; spatial uses wrap padding and a Gaussian truncated at 4 sigma'])
            f.flush()
            done=index+1
            if done%20==0 or done==end: print(f'processed {done}/{len(selected)}',flush=True)
    return path


def aggregate(outdir,expected_count):
    path=outdir/PER_IMAGE_NAME
    rows=list(csv.DictReader(path.open(newline='',encoding='utf-8')))
    if len(rows)!=expected_count or len({r['image'] for r in rows})!=expected_count:
        raise ValueError(f'expected {expected_count} unique rows, found {len(rows)}')
    fields=['frequency_mse_vs_clean','frequency_psnr_vs_clean_db','matched_spatial_mse_vs_clean','matched_spatial_psnr_vs_clean_db','spatial_k3_mse_vs_clean','spatial_k3_psnr_vs_clean_db','freq_vs_matched_spatial_mse','freq_vs_matched_spatial_psnr_db','transfer_mean_abs_error','transfer_rmse','transfer_max_abs_error']
    def mean(field):return float(np.mean([float(r[field]) for r in rows]))
    sigma_x=[float(r['sigma_x_pixels']) for r in rows];sigma_y=[float(r['sigma_y_pixels']) for r in rows]
    widths=[int(r['kernel_width']) for r in rows];heights=[int(r['kernel_height']) for r in rows]
    summary=outdir/SUMMARY_NAME
    with summary.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['method','d0_bins','image_count','mean_mse_vs_clean','mean_psnr_vs_clean_db','mean_mse_frequency_vs_matched_spatial','mean_psnr_frequency_vs_matched_spatial_db','mean_transfer_mean_abs_error','mean_transfer_rmse','mean_transfer_max_abs_error','sigma_x_pixels_range','sigma_y_pixels_range','kernel_width_range','kernel_height_range','border_and_truncation'])
        w.writerow(['Gaussian frequency low-pass',D0,expected_count,f'{mean(fields[0]):.9f}',f'{mean(fields[1]):.9f}','','','','','','','','','','periodic DFT boundary'])
        w.writerow(['Spatial Gaussian, transfer matched',D0,expected_count,f'{mean(fields[2]):.9f}',f'{mean(fields[3]):.9f}',f'{mean(fields[6]):.9f}',f'{mean(fields[7]):.9f}',f'{mean(fields[8]):.12f}',f'{mean(fields[9]):.12f}',f'{mean(fields[10]):.12f}',f'{min(sigma_x):.6f}-{max(sigma_x):.6f}',f'{min(sigma_y):.6f}-{max(sigma_y):.6f}',f'{min(widths)}-{max(widths)}',f'{min(heights)}-{max(heights)}','wrap padding; 4-sigma truncated spatial Gaussian'])
        w.writerow(['Spatial Gaussian, fixed k=3', '',expected_count,f'{mean(fields[4]):.9f}',f'{mean(fields[5]):.9f}','','','','','','','','','','repository restore() sigma=1, reflect border; not strength matched'])
    print('Validated rows:',len(rows),'unique images:',len({r['image'] for r in rows}))
    print('Summary:',summary)


def main():
    a=parse_args();selected=load_inputs(a.repo,a.images_dir,a.limit_images)
    end=len(selected) if a.end_index is None else min(a.end_index,len(selected))
    if a.aggregate_only:
        aggregate(a.output_dir,len(selected));return
    if not (0<=a.start_index<end):raise ValueError('invalid start/end index')
    process_range(a.repo,selected,a.output_dir,a.start_index,end)
    if end==len(selected):aggregate(a.output_dir,len(selected))

if __name__=='__main__':main()
