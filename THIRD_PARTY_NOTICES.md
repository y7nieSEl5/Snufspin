# Third-party notices

Snufspin’s [AGPL-3.0-only license](LICENSE) covers its original work. The [credits](CREDITS.md) identify upstream projects, research and data sources. Separately obtained models, footage and datasets retain their own terms.

## CalTennis

[CalTennis](https://huggingface.co/datasets/demalenk/caltennis) by Ilona Demler, Xinran Xie, Blake Werner, Anna Szczuka and Pietro Perona is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Snufspin converts camera parameters to its sidecar format and rescales image coordinates. The stereo evaluation refines camera geometry from court markings and synchronizes the view clocks. The noncommercial restriction continues to apply to the licensed material and its adaptations.

## External models and training data

- [GeoCalib](https://github.com/cvg/GeoCalib/tree/1dedb29f94fc11b896c5f572005978aeebccd67f) by Alexander Veicht, Paul-Edouard Sarlin, Philipp Lindenberger and Marc Pollefeys provides the pinhole model. Its [code](https://github.com/cvg/GeoCalib/blob/1dedb29f94fc11b896c5f572005978aeebccd67f/LICENSE) is Apache-2.0. The [model weights](https://github.com/cvg/GeoCalib/blob/1dedb29f94fc11b896c5f572005978aeebccd67f/LICENSE-WEIGHTS) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The [Ultralytics license](https://www.ultralytics.com/license) describes terms for YOLO software and models. The [WASB Tennis](https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/MODEL_ZOO.md) and [TEXflip](https://github.com/TEXflip/tennis-court-detection) checkpoints are separate downloads. This repository grants no independent permission to redistribute them.
- The [AD-Trajectories dataset card](https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories) lists GPL-3.0. The historical [spin heads](benchmarks/trajectory/spin_class/heads.json) are fitted parameters trained on that dataset.

## tennis-vision

The [legacy detector adapter](snufspin/tracknet.py) draws on [tennis-vision](https://github.com/philippdubach/tennis-vision).

MIT License

Copyright (c) 2026 Philipp Dubach

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## WASB-SBDT

[WASB-SBDT source](https://github.com/nttcom/WASB-SBDT/tree/923462cacdeb3353b84ddebdedb3f4b7a8553b0f) used by the [WASB adapter](snufspin/wasb.py).

MIT License

Copyright (c) 2023 NTT Communications Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
