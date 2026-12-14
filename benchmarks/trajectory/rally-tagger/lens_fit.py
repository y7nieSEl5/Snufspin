"""Fit a fixed OpenCV projection from checkerboard stills in one export mode."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lens import Lens


def grid(pattern):
    board = np.zeros((np.prod(pattern),3),np.float64)
    board[:,:2] = np.indices(pattern).T.reshape(-1,2)
    return board


def fit(model, size, pattern, train, check):
    """Estimate intrinsics on training views. Only board poses are fit on check views."""
    if len(train)<8 or len(check)<2:
        raise ValueError('Need at least 8 fit and 2 separate check views with visible corners')
    board = grid(pattern)
    fish = model=='fisheye'
    if fish:
        flags = (cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
                 | cv2.fisheye.CALIB_CHECK_COND)
        rms,k,d,_,_ = cv2.fisheye.calibrate(
            [board[:,None]]*len(train),[p.astype(float) for p in train],size,None,None,flags=flags)
    elif model=='pinhole':
        rms,k,d,_,_ = cv2.calibrateCamera([board.astype('float32')]*len(train),
            [p.astype('float32') for p in train],size,None,None)
    else:
        raise ValueError('Unknown projection')
    profile = dict(camera_model=model,image_shape=dict(width=size[0],height=size[1]),
                   K=k.tolist(),dist_coeffs=d.ravel().tolist())
    lens = Lens.from_calibration(profile,size)
    errors = []
    for points in check:
        points = points.astype(float).reshape(-1,1,2)
        ideal = (cv2.fisheye.undistortPoints(points,k,d) if fish
                 else cv2.undistortPoints(points,k,d))
        ok,r,t = cv2.solvePnP(board,ideal,np.eye(3),None)
        if not ok or t[2,0]<=0:
            raise ValueError('Unusable check pose')
        project = cv2.fisheye.projectPoints if fish else cv2.projectPoints
        estimated = project(board[:,None],r,t,k,d)[0]
        errors.extend(np.linalg.norm((estimated-points)[:,0],axis=1))
    # A camera matrix fit does not establish how much of its virtual view is usable.
    sample = np.indices((17,13)).T.reshape(-1,2)/[16,12]*(np.array(size)-1)
    usable = sum(p is not None for p in lens.points(sample))/len(sample)
    profile.update(fit_views=len(train), check_views=len(check), fit_rms_px=float(rms),
                   check_median_px=float(np.median(errors)),check_p95_px=float(np.percentile(errors,95)),
                   grid_fraction_in_view=usable)
    return profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['pinhole','fisheye'])
    p.add_argument('output',type=Path)
    p.add_argument('--corners',type=int,nargs=2,required=True,metavar=('COLS','ROWS'))
    p.add_argument('--fit',nargs='+',type=Path,required=True)
    p.add_argument('--check',nargs='+',type=Path,required=True)
    args = p.parse_args()
    pattern = tuple(args.corners)
    size = None
    seen = set()
    fit_points,check_points = [],[]
    from frame_data import sha256
    for files,group in [(args.fit,fit_points),(args.check,check_points)]:
        for path in files:
            digest = sha256(path)
            if digest in seen:
                p.error('Repeated image in calibration data')
            seen.add(digest)
            image = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if image is None:
                p.error(f'Unreadable image {path}')
            if size is None:
                size = image.shape[::-1]
            if size!=image.shape[::-1]:
                p.error('Mixed image sizes')
            ok,corners = cv2.findChessboardCornersSB(image,pattern)
            if ok:
                group.append(corners)
            else:
                print('No complete checkerboard',path)
    profile = fit(args.model,size,pattern,fit_points,check_points)
    text = json.dumps(profile,indent=2,allow_nan=False)
    with args.output.open('x') as out:
        print(text,file=out)
    print(text)


if __name__=='__main__':
    main()
