# Credits

- [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) by NTT Communications provides the ball tracker and Tennis checkpoint.
- [RacketVision](https://github.com/OrcustD/RacketVision) and its [published weights](https://huggingface.co/linfeng302/RacketVision-Models) supplied the comparison detector for the [archived offline hit benchmark](benchmarks/trajectory/rally-tagger/detector-replay.md).
- [LETR](https://github.com/mlpc-ucsd/LETR) and [TEXflip's tennis-trained checkpoint](https://github.com/TEXflip/tennis-court-detection) provide court line detection. [GeoCalib](https://github.com/cvg/GeoCalib) estimates camera intrinsics, and [AnyCalib](https://github.com/javrtg/AnyCalib) was used for comparison.
- Philipp Dubach's [tennis-vision](https://github.com/philippdubach/tennis-vision) informed the original tracking workflow. [TennisProject](https://github.com/yastrebksv/TennisProject) and [TrackNet](https://github.com/yastrebksv/TrackNet) supply the legacy ball detector and weights. [TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector) supplies the optional heatmap detector.
- [CourtVision](https://github.com/kzheng18/court-vision) informed how tracking observations are recorded. [Farin et al.](https://www.dirk-farin.net/publications/data/Farin2004b.pdf#page=9) inspired the court paint scoring.
- [GridTrackNet](https://github.com/VKorpelshoek/GridTrackNet) supplied the sample clips for the tracking benchmarks.
- [CalTennis](https://huggingface.co/datasets/demalenk/caltennis) by Ilona Demler, Xinran Xie, Blake Werner, Anna Szczuka, and Pietro Perona supplied reference video and camera calibration under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The camera fixtures use Snufspin's sidecar format and resized image coordinates.
- Snufspin uses [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), and [FFmpeg](https://ffmpeg.org/). The Rust experiments use [Burn](https://github.com/tracel-ai/burn).
- [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.4.14) provides optional player detection with separately downloaded [YOLO11m pose weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0) and 17 COCO keypoints. [Ultralytics license](https://www.ultralytics.com/license)

[Third-party notices](THIRD_PARTY_NOTICES.md)
