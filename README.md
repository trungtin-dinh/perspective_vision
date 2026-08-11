[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/trungtin-dinh/perspective_vision)

# Perspective & Geometry Vision

Interactive Streamlit application for analysing perspective geometry in a single image. The app detects edges, extracts line segments, clusters dominant directions, estimates vanishing points, estimates a horizon line, and gives a geometric reading of the scene.

This project is part of a signal and image processing portfolio. It focuses on classical computer vision and projective geometry rather than deep end-to-end learning.

## What the app does

Given an input image, the app computes an interpretable perspective-analysis pipeline:

1. Edge detection with Canny, or optionally an experimental ResNet18 conv1 filter bank.
2. Line segment detection with the Probabilistic Hough Transform.
3. Orientation clustering of detected line segments.
4. Vanishing point estimation with RANSAC in the projective plane.
5. Horizon-line estimation from vanishing points.
6. A qualitative reading of the image geometry: perspective type, approximate camera position, lens-like appearance, and VP confidence.

The app is designed as an educational demonstrator. It is best suited to architectural images, streets, corridors, buildings, indoor scenes, or any image containing long straight structures.

## Demo screenshot

Add a screenshot named `demo_screenshot.png` at the root of the repository, then uncomment the line below if you want it to appear on GitHub.

<!-- ![Demo screenshot](demo_screenshot.png) -->

## Repository structure

```text
perspective_vision/
├── app.py                 # Streamlit entry point
├── ui.py                  # Streamlit interface and interaction logic
├── geometry.py            # Image processing and projective-geometry pipeline
├── visualization.py       # Matplotlib rendering of pipeline stages
├── config.py              # Constants, default image, app links, default parameters
├── documentation_en.md    # English theory and method documentation
├── documentation_fr.md    # French theory and method documentation
├── requirements.txt       # Runtime dependencies
├── requirements-dev.txt   # Optional development/test dependencies
└── tests/
    └── test_geometry.py   # Small synthetic tests for key geometry functions
```

## Installation

Create a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, the activation command is usually:

```bash
.venv\Scripts\activate
```

## Run locally

```bash
streamlit run app.py
```

The app opens in the browser. You can use the default image, upload your own image, or capture a camera image if the browser and deployment environment allow it.

## Optional experimental mode

The default method is classical and only requires OpenCV, NumPy, Pillow, Matplotlib, and Streamlit.

The app also contains an optional experimental mode based on the first convolutional layer of ResNet18. This mode requires `torch` and `torchvision` only for extracting pretrained filters. These dependencies are intentionally not enabled by default because they can make lightweight Streamlit deployment heavier.

To enable this mode locally, install:

```bash
pip install torch torchvision
```

If these packages are not available, the app automatically falls back to Canny edge detection and shows a message in the interface.

## Method overview

### Edge detection

The classical path uses Gaussian smoothing followed by Canny edge detection. The experimental path applies the 64 pretrained `7 x 7` filters from ResNet18 `conv1` to a grayscale image, aggregates their responses with an RMS norm, normalises the result, and thresholds it.

### Line detection

The binary edge map is passed to OpenCV's Probabilistic Hough Transform. This returns finite line segments rather than infinite lines, which makes the following geometric steps easier to visualise.

### Line clustering

Segments are grouped by orientation using a circular angle histogram. This is a lightweight approximation: it works well when dominant 3D directions produce coherent image-orientation groups. It can fail in very strong perspective, cluttered scenes, or images where segments from the same 3D family spread over a wide range of image angles.

### Vanishing point estimation

Each segment is represented as a homogeneous line in the projective plane. RANSAC samples pairs of lines, computes candidate intersections by cross product, scores the candidate by angular consistency, and refines the best consensus set with SVD.

### Horizon and reading

When two finite horizontal vanishing points are available, the horizon is estimated as the line joining them in the projective plane. The app then gives a qualitative interpretation of the scene: number of detected VPs, horizon position, horizon tilt, approximate camera position, and a rough lens-like appearance based on VP separation.

## Main parameters

| Parameter | Meaning |
|---|---|
| Max image side | Longest side after resizing, used to control speed and memory. |
| Canny thresholds | Low and high hysteresis thresholds for classical edge detection. |
| Gaussian blur sigma | Noise smoothing before Canny. |
| Experimental threshold | Threshold applied to the normalised ResNet18 filter response. |
| Hough threshold | Minimum accumulator votes required to accept a segment. |
| Min segment length | Minimum accepted Hough segment length. |
| Max gap | Maximum gap between collinear points before splitting a segment. |
| Number of VPs | Expected number of dominant vanishing directions: 1, 2, or 3. |
| RANSAC iterations | Number of candidate VP hypotheses per cluster. |
| RANSAC threshold | Angular tolerance used to count inlier segments. |

## Limitations

This app is not a calibrated camera solver. It gives an approximate, visual, interpretable analysis of perspective structure. Results may be poor when:

- the image has few long straight lines;
- the scene contains many curves or organic structures;
- texture edges dominate over structural edges;
- the requested number of VPs does not match the scene;
- the orientation-clustering assumption is too weak for the image;
- the line segments are noisy, fragmented, or dominated by foreground clutter.

For more robust research-grade VP estimation, one could replace the simple orientation clustering with VP-guided clustering, J-Linkage-style model fitting, or a global multi-model fitting strategy.

## Tests

The repository includes small synthetic tests for geometry helpers. They are optional for deployment but useful during development.

```bash
pip install -r requirements-dev.txt
pytest
```

## License

This repository is released under the MIT License.
