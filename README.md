# Scene-Adaptive Motion Detection and Foreground Segmentation Using SuBSENSE

**Student:** A. Divya  
**Roll number:** SE26MAID028  
**Programme:** M.Tech – Artificial Intelligence and Data Science  
**Course:** Visual Data Analytics  
**University:** Mahindra University

## Project overview

This project studies foreground segmentation in video using **SuBSENSE (Self-Balanced SENsitivity SEgmenter)**. The selected research paper combines colour information, Local Binary Similarity Patterns (LBSP), and pixel-level feedback to adapt sensitivity to local scene behaviour.

The intended workflow is to process a video, generate a foreground mask, optionally compare it with conventional OpenCV background-subtraction baselines, and evaluate the output when ground-truth masks are available.

## Research paper

St-Charles, P.-L., Bilodeau, G.-A., & Bergevin, R. (2014). *Flexible Background Subtraction With Self-Balanced Local Sensitivity*. IEEE CVPR Workshops.

- DOI: https://doi.org/10.1109/CVPRW.2014.67
- Open-access paper: https://openaccess.thecvf.com/content_cvpr_workshops_2014/W12/papers/St-Charles_Flexible_Background_Subtraction_2014_CVPR_paper.pdf

## Implementation note

The original SuBSENSE implementation is C++ and is not provided as a built-in Python class by standard OpenCV installations. This project uses the publicly available Python wrapper/build approach documented in [ethereon/subsense](https://github.com/ethereon/subsense). The wrapper requires its native shared library to be compiled first. The exact build requirements depend on the installed OpenCV and compiler versions.

This repository will distinguish between:
- **SuBSENSE output**, produced only when the native SuBSENSE library is successfully built and loaded.
- **Baseline output**, produced using OpenCV methods such as MOG2 and KNN.

No benchmark scores are claimed until the corresponding videos and ground-truth masks have actually been processed.

## Repository structure

```
.
├── src/
│   └── run_video.py
├── results/             # Generated locally; not committed by default
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a Python virtual environment.
2. Install the packages listed in `requirements.txt`.
3. Obtain and build the SuBSENSE native library using the instructions in [ethereon/subsense](https://github.com/ethereon/subsense).
4. Make the wrapper module and compiled library available to Python as described in that project's README.
5. Run:

```bash
python src/run_video.py --input path/to/video.mp4 --output-dir results
```

Use `--method mog2` or `--method knn` to run a baseline without the SuBSENSE native library.

## Evaluation

If frame-aligned ground-truth masks are available, the generated masks can be evaluated using precision, recall, F1-score, and intersection over union (IoU). Processing speed can be reported in frames per second (FPS). The report should state the dataset sequence, number of evaluated frames, hardware/software environment, and any preprocessing used.

## Limitations

The native SuBSENSE wrapper is an older C++/OpenCV integration. Compatibility with current systems must be checked during setup. Results from MOG2 or KNN must not be described as SuBSENSE results.

## Acknowledgement

The algorithm is based on the research paper cited above. The Python wrapper/build reference is credited to [ethereon/subsense](https://github.com/ethereon/subsense). Please retain the original project's licence and attribution when using its source files.

## Actual SuBSENSE Experiment Results

**Dataset:** CDnet 2014 – Dynamic Background – fountain01

**Method:** SuBSENSE (compiled native C++ implementation)

| Metric | Result |
|---|---:|
| Frames processed | 1,184 |
| Frames evaluated | 785 |
| Precision | 0.661710 |
| Recall | 0.879050 |
| F1-score | 0.755051 |
| IoU | 0.606491 |
| Algorithm-call FPS | 60.772 |
| Processing time | 19.482533 seconds |

Evaluation uses CDnet ground-truth labels 0 and 255, excluding labels 50, 85 and 170. Frames outside the temporal ROI are excluded from scoring.

Detailed results and per-frame timings are available in `results/fountain01/`.
