## Table of Contents

- Projective Geometry & Homogeneous Coordinates
- Edge Detection — The Canny Algorithm
- Line Detection — The Hough Transform
- Learned Edge Detection — ResNet18 Conv1 Filters
- Line Clustering by Orientation
- Vanishing Point Estimation — RANSAC in ℙ²
- Horizon Line from Vanishing Points
- Perspective Classification & Geometric Reading

---

## Projective Geometry & Homogeneous Coordinates

### Why projective geometry?

Parallel lines that recede into the distance appear to meet at a single point — the **vanishing point**.  This phenomenon cannot be captured in the ordinary Euclidean plane $\mathbb{R}^2$, where parallel lines never intersect.  The **projective plane** $\mathbb{P}^2$ adds a *line at infinity* $\ell_\infty$ to $\mathbb{R}^2$, so that every family of parallel lines intersects at a unique point on $\ell_\infty$.

### Homogeneous coordinates

A point $(x, y) \in \mathbb{R}^2$ is represented in $\mathbb{P}^2$ by the equivalence class

$$\mathbf{p} = (X : Y : W) \sim (\lambda X : \lambda Y : \lambda W), \quad \lambda \neq 0.$$

The canonical lift is $(x, y) \mapsto (x, y, 1)$.  Conversely, a finite point $(X, Y, W)$ with $W \neq 0$ corresponds to the Euclidean point $(X/W,\; Y/W)$.  A point with $W = 0$ — e.g. $(\cos\theta, \sin\theta, 0)$ — represents a **point at infinity** in the direction $\theta$; it is the vanishing point of all lines with that orientation.

### Lines in ℙ²

A line is also a triple $\boldsymbol{\ell} = (a, b, c)^\top$, and a point $\mathbf{p} = (X, Y, W)^\top$ lies on $\boldsymbol{\ell}$ iff

$$\boldsymbol{\ell}^\top \mathbf{p} = aX + bY + cW = 0.$$

### Intersection and join via cross product

By the **duality** of $\mathbb{P}^2$:

- **Intersection** of lines $\boldsymbol{\ell}_1$ and $\boldsymbol{\ell}_2$: $\;\;\mathbf{p} = \boldsymbol{\ell}_1 \times \boldsymbol{\ell}_2$
- **Line through** points $\mathbf{p}_1$ and $\mathbf{p}_2$: $\;\;\boldsymbol{\ell} = \mathbf{p}_1 \times \mathbf{p}_2$

The cross product here is the standard $\mathbb{R}^3$ cross product applied to the homogeneous triples.  This single algebraic operation computes both intersections and joins, and handles points at infinity gracefully.

### Practical consequence

Given two image line segments $s_1$ and $s_2$ belonging to the same family of parallel 3D lines, their *homogeneous line* representations $\boldsymbol{\ell}_1, \boldsymbol{\ell}_2$ intersect at the vanishing point

$$\mathbf{v} = \boldsymbol{\ell}_1 \times \boldsymbol{\ell}_2 \in \mathbb{P}^2.$$

If $\mathbf{v}$ has $W \approx 0$ the lines are truly parallel in the image — the 3D lines point toward the camera or the object plane is face-on.

---

## Edge Detection — The Canny Algorithm

The Canny detector (John Canny, 1986) finds thin, well-localised edges with optimal signal-to-noise ratio.  The four stages are:

### 1. Gaussian blur

$$G_\sigma(x,y) = \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{x^2+y^2}{2\sigma^2}\right)$$

Convolving the image $I$ with $G_\sigma$ suppresses noise before gradient computation.  The kernel size is derived from $\sigma$ as $k = 2\lceil 2\sigma \rceil + 1$ (odd).

### 2. Gradient magnitude and direction

Sobel operators approximate the partial derivatives:

$$G_x = \begin{pmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{pmatrix} * I, \qquad G_y = \begin{pmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{pmatrix} * I$$

$$|G| = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x).$$

### 3. Non-maximum suppression

Each pixel is kept only if its gradient magnitude is locally maximal along the gradient direction $\theta$.  This thins edges to a single-pixel width.

### 4. Hysteresis thresholding

Two thresholds $T_\mathrm{low} < T_\mathrm{high}$:

- Pixels with $|G| > T_\mathrm{high}$ are **strong edges** (always kept).
- Pixels with $T_\mathrm{low} \le |G| \le T_\mathrm{high}$ are **weak edges** (kept only if connected to a strong edge).
- Pixels with $|G| < T_\mathrm{low}$ are suppressed.

---

## Line Detection — The Hough Transform

### Standard Hough parameterisation

A line in the image plane is parameterised by its normal distance $\rho$ from the origin and its angle $\theta$:

$$\rho = x\cos\theta + y\sin\theta, \qquad \rho \in \mathbb{R},\; \theta \in [0°,180°).$$

For each edge pixel $(x_i, y_i)$ and each discrete $\theta_k$, the value $\rho_k = x_i\cos\theta_k + y_i\sin\theta_k$ is computed, and the accumulator cell $A[\rho_k, \theta_k]$ is incremented.  Local maxima in $A$ correspond to lines supported by many collinear edge pixels.

### Probabilistic Hough Transform (PHT)

OpenCV implements the PHT (Matas et al., 2000), which processes a *random subset* of edge pixels and outputs explicit line **segments** rather than infinite lines.  Parameters:

| Parameter | Role |
|-----------|------|
| Accumulator threshold | Minimum votes $A[\rho,\theta]$ to accept a segment |
| Min segment length | Discard very short segments |
| Max line gap | Bridge small gaps between collinear points |
| ρ resolution | Spatial quantisation of the accumulator |
| θ resolution | Angular quantisation of the accumulator |

The PHT is significantly faster than the full transform and produces segments with explicit endpoints, which are required for orientation clustering and VP estimation.

---

## Learned Edge Detection — ResNet18 Conv1 Filters

### Motivation

Classical edge detectors such as Canny rely on handcrafted Gaussian/Sobel operators with fixed mathematical form.  A *learned* approach instead uses filters whose coefficients are optimised end-to-end on large image datasets, potentially capturing richer local patterns.

### ResNet18 conv1

The first convolutional layer of ResNet18 (He et al., 2016) consists of **64 filters of size 7 × 7** trained by backpropagation on ImageNet (1.28 M images, 1 000 classes).  Each filter $\mathbf{f}_k \in \mathbb{R}^{3 \times 7 \times 7}$ processes a 7×7 RGB patch.

### Our approach

1. **Weight extraction**: Load pretrained ResNet18 (torchvision), extract `conv1.weight` of shape $(64, 3, 7, 7)$, average over the 3 RGB channels → shape $(64, 7, 7)$.  Save as a 25 KB `.npy` cache.

2. **Cross-correlation**: Apply each of the 64 filters $\mathbf{f}_k \in \mathbb{R}^{7 \times 7}$ to the grayscale image $I$ with same-padding (BORDER\_REFLECT):

$$F_k(x,y) = \sum_{u=-3}^{3}\sum_{v=-3}^{3} \mathbf{f}_k[u{+}3, v{+}3]\cdot I(x{+}u,\, y{+}v).$$

This matches PyTorch's `F.conv2d` convention (cross-correlation, not convolution).

3. **RMS aggregation**:

$$E(x,y) = \sqrt{\frac{1}{64}\sum_{k=1}^{64} F_k(x,y)^2}$$

4. **Normalisation and threshold**: $\hat{E} = (E - \min E)/(\max E - \min E)$; binary map $B = \mathbb{1}[\hat{E} > \tau]$.

### Interpretation

Visualisations of ResNet18 conv1 filters (Zeiler & Fergus, 2014) show Gabor-like oriented edge detectors, blob detectors, and colour-opponency filters — a richer basis than the fixed Sobel kernels used by Canny.  After ImageNet training, many filters respond selectively to orientations and frequencies that are *statistically most informative* for recognising real-world objects, making them better-adapted to architectural and urban imagery.

### Resource considerations

The 44 MB model download happens once per Streamlit instance; subsequent runs load the 25 KB cached `.npy` file.  At inference, the 64 `cv2.filter2D` calls require only NumPy and OpenCV — no torch dependency after caching.

---

## Line Clustering by Orientation

### Goal

Lines belonging to the same 3D family of parallel lines share approximately the same orientation angle in the image.  Clustering groups the detected segments by orientation before VP estimation.

### Algorithm

1. **Angle histogram**: compute the orientation $\theta_i = \operatorname{atan2}(y_2 - y_1,\, x_2 - x_1) \bmod 180°$ for each segment; bin into $N = 180$ bins covering $[0°, 180°)$.

2. **Circular smoothing** with a uniform window of width 7 bins (wrapping at $180° \equiv 0°$).

3. **Greedy peak extraction** with non-maximum suppression: repeatedly select the histogram maximum, record the bin centre as a cluster centre $c_j$, and zero-out the $\pm N/(2K)$ neighbourhood (where $K$ is the number of requested VPs).

4. **Assignment**: segment $i$ belongs to cluster $j^* = \arg\min_j d_\odot(\theta_i, c_j)$, where the circular distance is

$$d_\odot(a, b) = \min\bigl(|a-b| \bmod 180°,\; 180° - |a-b| \bmod 180°\bigr) \in [0°, 90°].$$

---

## Vanishing Point Estimation — RANSAC in ℙ²

### Problem statement

Given a cluster of $N$ line segments, find the vanishing point $\mathbf{v} \in \mathbb{P}^2$ that is most consistent with the entire cluster, in the presence of noise and outliers.

### RANSAC (RANdom SAmple Consensus)

Repeat for $T$ iterations:

1. Sample 2 segments at random; compute their homogeneous lines $\boldsymbol{\ell}_1, \boldsymbol{\ell}_2$.
2. Candidate VP: $\mathbf{v}_\mathrm{cand} = \boldsymbol{\ell}_1 \times \boldsymbol{\ell}_2$, normalised to unit norm.
3. **Inlier test**: segment $s_i$ is an inlier if

$$d_\angle(s_i, \mathbf{v}_\mathrm{cand}) < \varepsilon,$$

where $d_\angle$ is the angular distance between the segment direction and the direction from its midpoint to $\mathbf{v}_\mathrm{cand}$ (see below).

4. Keep the candidate with the most inliers.

### Angular distance metric

For a finite VP at $(v_x, v_y)$:

$$d_\angle(s, \mathbf{v}) = \arccos\frac{|\Delta x_s \cdot (v_x - m_x) + \Delta y_s \cdot (v_y - m_y)|}{|\Delta \mathbf{s}| \cdot |{\mathbf{v} - \mathbf{m}}|},$$

where $(\Delta x_s, \Delta y_s)$ is the segment direction and $(m_x, m_y)$ its midpoint.  For a VP at infinity $(W \approx 0)$, the direction $(V_x, V_y)$ is used directly.

### SVD refinement

After RANSAC, the inlier set $\{\boldsymbol{\ell}_i\}$ is refined by solving:

$$\min_{\mathbf{v},\, \|\mathbf{v}\|=1} \sum_{i \in \mathcal{I}} (\boldsymbol{\ell}_i^\top \mathbf{v})^2$$

This is a homogeneous least-squares problem whose solution is the **right singular vector of the matrix $A$** (rows = inlier homogeneous lines) corresponding to the smallest singular value, obtained via SVD.

---

## Horizon Line from Vanishing Points

### Projective definition

In a pinhole camera, all VPs of horizontal 3D lines lie on the **horizon line** — the image projection of the 3D plane at infinity restricted to the horizontal ground plane.

Given two horizontal VPs $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{P}^2$:

$$\boldsymbol{h} = \mathbf{v}_1 \times \mathbf{v}_2.$$

The normalised line $(a, b, c)$ satisfies $ax + by + c = 0$, giving:

$$y_\mathrm{left} = -c/b, \qquad y_\mathrm{right} = -(c + a \cdot w)/b,$$

where $w$ is the image width.

### Horizon height and camera height

The fraction of the image height at which the horizon appears encodes the **camera elevation**:

- Horizon near the top ($y_\mathrm{frac} < 0.30$): camera elevated above the scene.
- Horizon near the middle ($0.30 \le y_\mathrm{frac} \le 0.70$): camera at scene level.
- Horizon near the bottom ($y_\mathrm{frac} > 0.70$): camera below the scene (worm's eye).

### Horizon tilt

A non-zero tilt angle $\arctan\!\bigl((y_\mathrm{right} - y_\mathrm{left}) / w\bigr)$ indicates either a tilted camera (roll) or a non-planar/tilted scene.

---

## Perspective Classification & Geometric Reading

### Perspective types

| Type | VPs | Description |
|------|-----|-------------|
| 1-point | 1 | Depth lines converge to a single central VP; remaining lines are horizontal and vertical |
| 2-point | 2 | Oblique view of a building corner; two horizontal VPs, verticals remain parallel (VP at $\ell_\infty$) |
| 3-point | 3 | Camera tilted up or down; a zenith or nadir VP is added to the two horizontal VPs |

### Focal length estimate

The separation of the two horizontal VPs $d_\mathrm{VP}$ relative to the image diagonal $d_\mathrm{img}$ provides a rough lens classification:

| Ratio $d_\mathrm{VP}/d_\mathrm{img}$ | Interpretation |
|---------------------------------------|----------------|
| $< 1.5$ | Wide-angle lens — strong convergence |
| $1.5$ – $3.5$ | Standard / normal lens |
| $> 3.5$ | Telephoto lens — weak convergence |

This estimate is based on the relation between field of view and VP positions for a pinhole camera model.

### Inlier ratio

The ratio of inlier to total segments per cluster provides a **confidence indicator** for each VP: a high inlier ratio (> 70%) indicates a clean, well-defined family of parallel lines; a low ratio suggests noise, curved lines, or a mismatch between the requested number of VPs and the actual scene structure.
