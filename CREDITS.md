# Credits

## Ball, court and player tracking

- NTT Communications’ [Widely Applicable Strong Baseline for Sports Ball Detection and Tracking](https://github.com/nttcom/WASB-SBDT) supplies the WASB implementation and Tennis checkpoint used for full-frame, tiled and zoomed observations.
- [LETR](https://github.com/mlpc-ucsd/LETR) detects line segments with [TEXflip’s tennis-trained checkpoint](https://github.com/TEXflip/tennis-court-detection). [GeoCalib](https://github.com/cvg/GeoCalib) estimates camera intrinsics. [Farin et al.](https://www.dirk-farin.net/publications/data/Farin2004b.pdf#page=9) inspired the scoring of projected court markings.
- [Ultralytics YOLO11m-pose](https://github.com/ultralytics/ultralytics/tree/v8.4.14) supplies the [pose model](https://github.com/ultralytics/assets/releases/tag/v8.3.0) used to follow both players and measure activity around contact. It uses the [COCO](https://cocodataset.org/#keypoints-2020) 17-keypoint layout.
- [CourtVision](https://github.com/kzheng18/court-vision) informed how Snufspin records observations. The legacy detector adapts Philipp Dubach’s [tennis-vision](https://github.com/philippdubach/tennis-vision) and loads [TennisProject](https://github.com/yastrebksv/TennisProject) with [TrackNet weights](https://github.com/yastrebksv/TrackNet). [TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector) supplies the alternative court heatmap model.

## Trajectories and rally events

- [TT3D](https://github.com/cogsys-tuebingen/tt3d) informed the bounce-constrained reprojection fits. [PhysLift](https://arxiv.org/abs/2612.32768) motivated experiments linking neighboring flights at racket contact. Snufspin’s [rally pipeline](docs/rally-replay.md) detects events before fitting individual shots.
- [Where Is the Ball?](https://where-is-the-ball.github.io/) and [SynthNet](https://stellagrasshof.com/assets/pdf/2024_ertner_mmisport.pdf) were references for learning from camera rays, event timing and simulated flights.
- [Ball3D](https://lukaszgrad.github.io/soccer-ball3d/) informed comparisons with triangulated trajectories. [Uplifting Table Tennis](https://github.com/KieDani/UpliftingTableTennis) informed tests with missing frames and reduced frame rates. See the [trajectory decisions](docs/trajectory-decisions.md) for the controls and results.

## Footage, annotations and training data

- [CalTennis](https://huggingface.co/datasets/demalenk/caltennis) by Ilona Demler, Xinran Xie, Blake Werner, Anna Szczuka and Pietro Perona supplied calibrated recordings for single-camera and stereo evaluation. [Attribution and modifications](THIRD_PARTY_NOTICES.md#caltennis)
- [GridTrackNet](https://github.com/VKorpelshoek/GridTrackNet) supplied sample clips. The broadcast tracking tests use tennis excerpts and ball annotations from the [TrackNet project](https://arxiv.org/abs/1907.03698).
- The rally reviews drew on [BrianGuo’s Tennis_Data](https://huggingface.co/datasets/BrianGuo/Tennis_Data), [tennis-barokah](https://huggingface.co/datasets/icanhcorpse/tennis-barokah), [Adriannugroho’s Tennis](https://huggingface.co/datasets/Adriannugroho/Tennis), [tennis-video-26](https://huggingface.co/datasets/yonggest/tennis-video-26) and the [Meiji Tennis-Lab multiview sample](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample).
- Alexandra Göppert’s [AD-Trajectories](https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories) supplied historical flight experiments and the [spin classifier heads](benchmarks/trajectory/spin_class/README.md). [ACE-Trajectories](https://huggingface.co/datasets/XSpaceCoderX/ACE-Trajectories_noTosses) supplied broadcast transfer checks. We retired AD as a source of spin supervision after finding a [mismatch between flight and bounce physics](docs/trajectory-decisions.md#why-we-retired-ad-spin-supervision). The current Stage 2 model trains on procedural launches.

## Comparison implementations

- [AnyCalib](https://github.com/javrtg/AnyCalib) supplied a camera calibration baseline. [RacketVision](https://github.com/OrcustD/RacketVision) and its [released models](https://huggingface.co/linfeng302/RacketVision-Models) supplied the [detector comparison](https://github.com/y7nieSEl5/Snufspin/blob/5c79b505eac239f787446d373a6495fcbaa914f9/benchmarks/trajectory/rally-tagger/detector-replay.md).
- [RallyClip](https://github.com/iroblesrazzaq/RallyClip), [E2E-Spot](https://github.com/jhong93/spot) and its [checkpoints](https://github.com/jhong93/e2e-spot-models), [T-DEED v2](https://github.com/arturxe2/T-DEED_v2) and [F3Set’s F3ED](https://github.com/F3Set/F3Set) supplied the [downtime and RGB event benchmarks](https://github.com/y7nieSEl5/Snufspin/blob/1c587ac80d6ed885508fce199fa8640c185e9cb5/benchmarks/trajectory/vision-downtime/README.md).

## Software

[PyTorch](https://pytorch.org/) and [torchvision](https://pytorch.org/vision/) support visual inference and rally detection. [Burn](https://github.com/tracel-ai/burn) powers the Rust shot model’s training and inference. Video, images and numerical work use [FFmpeg](https://ffmpeg.org/), [OpenCV](https://opencv.org/), [Kornia](https://kornia.org/), [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/).

[Third-party notices](THIRD_PARTY_NOTICES.md) · [Snufspin license](LICENSE)
