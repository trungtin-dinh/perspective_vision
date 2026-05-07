from __future__ import annotations

import math
import os
import random
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

# ============================================================
# Types
# ============================================================

Segment   = Tuple[int, int, int, int]      # (x1, y1, x2, y2)
HomogPt   = Tuple[float, float, float]     # (X, Y, W) in ℙ²
HomogLine = Tuple[float, float, float]     # (a, b, c) in ℙ²

# Cluster palette (RGB 0-255)
CLUSTER_COLORS: List[Tuple[int, int, int]] = [
    (220,  60,  60),   # red   – VP family 0
    ( 60, 120, 220),   # blue  – VP family 1
    ( 40, 180,  80),   # green – VP family 2
]

# Path where we cache the ResNet18 conv1 weights (≈ 25 KB numpy file)
_WEIGHTS_CACHE = os.path.join(tempfile.gettempdir(), "perspviz_resnet18_conv1.npy")


# ============================================================
# Preprocessing
# ============================================================

def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def preprocess(
    img_pil: Any,
    max_side: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert PIL image → (RGB uint8, grayscale uint8), resized to max_side."""
    rgb  = np.array(img_pil.convert("RGB"))
    rgb  = _resize_max_side(rgb, max_side)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray


# ============================================================
# Edge detection – Classical (Canny)
# ============================================================

def detect_edges_canny(
    gray:       np.ndarray,
    low:        float = 50.0,
    high:       float = 150.0,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """
    Standard Canny edge detector.

    Steps:
      1. Gaussian blur (kernel size derived from σ).
      2. Sobel gradient magnitude & direction.
      3. Non-maximum suppression along the gradient.
      4. Hysteresis thresholding [low, high].

    Returns binary edge map (0 | 255).
    """
    if blur_sigma > 0.1:
        ks = int(2 * math.ceil(2 * blur_sigma) + 1) | 1  # ensure odd
        gray = cv2.GaussianBlur(gray, (ks, ks), blur_sigma)
    return cv2.Canny(gray, low, high)


# ============================================================
# Edge detection – Learned (ResNet18 conv1 filter bank)
# ============================================================

def _load_deep_filters() -> Optional[np.ndarray]:
    """
    Return the 64 grayscale-averaged 7×7 filters from ResNet18 conv1.

    Strategy:
      1. Try loading from a local 25 KB numpy cache file.
      2. If absent, download the full ResNet18 via torchvision, extract
         conv1.weight, average across the 3 RGB channels, save cache.
      3. If torch/torchvision is unavailable, return None.

    Shape of returned array: (64, 7, 7)
    """
    if os.path.exists(_WEIGHTS_CACHE):
        try:
            w = np.load(_WEIGHTS_CACHE)
            if w.shape == (64, 7, 7):
                return w.astype(np.float32)
        except Exception:
            pass

    try:
        import torch          # noqa: F401  (only needed for first download)
        import torchvision.models as models

        try:
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except AttributeError:
            net = models.resnet18(pretrained=True)   # type: ignore[call-arg]

        # conv1.weight: [64, 3, 7, 7] → mean over RGB → [64, 7, 7]
        w = net.conv1.weight.data.mean(dim=1).cpu().numpy().astype(np.float32)
        np.save(_WEIGHTS_CACHE, w)
        return w

    except ImportError:
        return None
    except Exception:
        return None


def detect_edges_deep(
    gray:      np.ndarray,
    threshold: float = 0.32,
) -> Tuple[np.ndarray, str]:
    """
    Learned edge map via the 64 pretrained 7×7 conv1 filters of ResNet18.

    Each filter is applied to the grayscale image by cross-correlation
    (identical semantics to PyTorch F.conv2d).  The RMS response across
    all 64 filter channels is normalised to [0, 1] and thresholded.

    Falls back to Canny (with a warning message) when torch/torchvision
    is unavailable.

    Returns
    -------
    edge_map : uint8 ndarray (0 | 255)
    message  : human-readable status string
    """
    filters = _load_deep_filters()

    if filters is None:
        msg = (
            "⚠ torch / torchvision unavailable — ResNet18 weights could not "
            "be downloaded. Falling back to Canny edge detection."
        )
        return detect_edges_canny(gray), msg

    x = gray.astype(np.float32) / 255.0

    # Cross-correlate each of the 64 learned 7×7 filters
    # BORDER_REFLECT matches PyTorch's padding=3 (same-size output)
    responses = np.stack(
        [cv2.filter2D(x, cv2.CV_32F, f, borderType=cv2.BORDER_REFLECT)
         for f in filters],
        axis=0,
    )  # shape: (64, H, W)

    # RMS magnitude across filter dimension
    edge_float = np.sqrt(np.mean(responses ** 2, axis=0))  # (H, W)

    # Normalise to [0, 1]
    lo, hi = float(edge_float.min()), float(edge_float.max())
    edge_norm = (edge_float - lo) / (hi - lo + 1e-8)

    # Binary threshold
    edge_bin = (edge_norm > threshold).astype(np.uint8) * 255

    # Light morphological thinning to reduce thick blobs
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge_bin = cv2.morphologyEx(edge_bin, cv2.MORPH_ERODE, kernel, iterations=1)

    msg = (
        "Learned edge map — 64 × 7×7 ImageNet-pretrained filters "
        "(ResNet18 conv1), cross-correlated with grayscale; "
        "RMS response normalised and thresholded."
    )
    return edge_bin, msg


# ============================================================
# Line detection – Probabilistic Hough Transform
# ============================================================

def detect_lines(
    edges:      np.ndarray,
    threshold:  int   = 50,
    min_length: int   = 40,
    max_gap:    int   = 10,
    rho:        float = 1.0,
    theta_deg:  float = 1.0,
) -> List[Segment]:
    """
    Probabilistic Hough Transform (cv2.HoughLinesP).

    Returns a list of (x1, y1, x2, y2) tuples.
    """
    raw = cv2.HoughLinesP(
        edges,
        rho=rho,
        theta=math.radians(theta_deg),
        threshold=threshold,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )
    if raw is None:
        return []
    return [tuple(int(v) for v in line[0]) for line in raw]   # type: ignore[return-value]


# ============================================================
# Line clustering by orientation angle
# ============================================================

def _seg_angle(seg: Segment) -> float:
    """Orientation angle of a segment in [0°, 180°)."""
    x1, y1, x2, y2 = seg
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _circ_dist(a: float, b: float) -> float:
    """Circular angular distance in [0°, 90°] for angles in [0°, 180°)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _smooth_circular(arr: np.ndarray, window: int = 7) -> np.ndarray:
    """Circular uniform-smoothing of a 1-D histogram (no scipy dependency)."""
    n   = len(arr)
    out = np.empty(n, dtype=np.float64)
    half = window // 2
    idx  = np.arange(n)
    for i in range(n):
        out[i] = arr[(idx + i - half) % n].mean()
    return out


def cluster_by_angle(
    segments:   List[Segment],
    n_clusters: int = 2,
    n_bins:     int = 180,
) -> Tuple[List[int], List[float]]:
    """
    Cluster segments by orientation angle.

    Algorithm
    ---------
    1. Build a 180-bin histogram of angles ∈ [0°, 180°).
    2. Apply circular uniform smoothing (window = 7 bins).
    3. Greedily extract the top-n_clusters peaks with angular NMS
       (suppression window = 180 / (2 × n_clusters) bins).
    4. Assign each segment to its nearest peak by circular distance.

    Returns
    -------
    labels          – cluster index per segment (−1 if unassigned)
    cluster_centers – dominant angle per cluster (degrees)
    """
    if not segments or n_clusters <= 0:
        return ([-1] * len(segments) if segments else []), []

    angles = np.array([_seg_angle(s) for s in segments], dtype=np.float64)
    hist, edges = np.histogram(angles, bins=n_bins, range=(0.0, 180.0))
    centers_bins = 0.5 * (edges[:-1] + edges[1:])
    hist_s = _smooth_circular(hist.astype(np.float64))

    suppress_w = max(1, n_bins // (2 * max(n_clusters, 1)))
    found: List[float] = []
    work = hist_s.copy()

    for _ in range(n_clusters):
        idx = int(np.argmax(work))
        if work[idx] <= 0:
            break
        found.append(float(centers_bins[idx]))
        lo = (idx - suppress_w) % n_bins
        hi = (idx + suppress_w) % n_bins
        if lo < hi:
            work[lo:hi] = 0.0
        else:
            work[lo:] = 0.0
            work[:hi] = 0.0

    if not found:
        return [-1] * len(segments), []

    labels = [int(np.argmin([_circ_dist(a, c) for c in found])) for a in angles]
    return labels, found


# ============================================================
# Projective geometry (ℙ²) helpers
# ============================================================

def _seg_to_homog_line(seg: Segment) -> HomogLine:
    """
    Lift segment (x₁,y₁,x₂,y₂) to the homogeneous line l = (a,b,c) ∈ ℙ²
    satisfying  a·x + b·y + c = 0, normalised so a² + b² = 1.
    """
    x1, y1, x2, y2 = (float(v) for v in seg)
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    n = math.sqrt(a * a + b * b) + 1e-12
    return a / n, b / n, c / n


def _cross_p2(
    u: Tuple[float, float, float],
    v: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Cross product in ℙ²  (works dually for points and lines)."""
    a1, b1, c1 = u
    a2, b2, c2 = v
    return (b1 * c2 - b2 * c1,
            c1 * a2 - c2 * a1,
            a1 * b2 - a2 * b1)


def _norm_p2(pt: HomogPt) -> HomogPt:
    """Normalise a homogeneous triple to unit ℓ₂ norm."""
    x, y, w = pt
    n = math.sqrt(x * x + y * y + w * w) + 1e-12
    return x / n, y / n, w / n


def _to_euclidean(
    pt:        HomogPt,
    img_shape: Tuple[int, ...],
) -> Tuple[Optional[Tuple[float, float]], bool]:
    """
    De-homogenise a ℙ² point.

    Returns
    -------
    coords   – (px, py) Euclidean, or None for points at infinity (W ≈ 0)
    in_image – True when the point lies inside the image rectangle
    """
    x, y, w = pt
    h, iw   = img_shape[:2]
    if abs(w) < 1e-6:
        return None, False
    px, py = x / w, y / w
    return (px, py), (0.0 <= px <= iw) and (0.0 <= py <= h)


# ============================================================
# RANSAC vanishing-point estimator
# ============================================================

def _angular_dist_to_vp(seg: Segment, vp: HomogPt) -> float:
    """
    Angular distance (°) between the direction of a segment and the
    direction from its midpoint towards the vanishing point.

    For an ideal segment of VP family k this equals 0.
    Handles finite VPs (W ≠ 0) and infinite VPs (W ≈ 0).
    """
    x1, y1, x2, y2 = (float(v) for v in seg)
    vx, vy, vw = vp

    dx_s = x2 - x1;  dy_s = y2 - y1
    ls   = math.sqrt(dx_s * dx_s + dy_s * dy_s)
    if ls < 1e-6:
        return 90.0

    if abs(vw) > 1e-6:               # finite VP
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx_v   = vx / vw - mx;   dy_v = vy / vw - my
    else:                             # VP at infinity – use direction (vx, vy)
        dx_v, dy_v = vx, vy

    lv = math.sqrt(dx_v * dx_v + dy_v * dy_v)
    if lv < 1e-6:
        return 0.0

    cos_t = abs(dx_s * dx_v + dy_s * dy_v) / (ls * lv)
    cos_t = min(1.0, cos_t)
    return math.degrees(math.acos(cos_t))


def ransac_vp(
    segments:      List[Segment],
    n_iterations:  int   = 500,
    threshold_deg: float = 2.5,
    seed:          int   = 42,
) -> Tuple[Optional[HomogPt], List[int]]:
    """
    RANSAC estimation of a single vanishing point.

    Each iteration:
      • Sample 2 lines l₁, l₂ from the cluster.
      • Candidate VP  v = l₁ × l₂  (cross product in ℙ²).
      • Inlier test: angular_dist(segment, v) < threshold_deg.

    After finding the best consensus set, refine by SVD:
      Minimise  Σᵢ (lᵢᵀ v)²  s.t. ‖v‖ = 1
      → v = right singular vector of the inlier matrix A (rows = lines).

    Returns
    -------
    best_vp        – normalised HomogPt, or None on failure
    inlier_indices – indices into `segments`
    """
    n = len(segments)
    if n < 2:
        return None, []

    lines_h = [_seg_to_homog_line(s) for s in segments]
    rng     = random.Random(seed)
    best_vp: Optional[HomogPt] = None
    best_in: List[int]         = []

    for _ in range(n_iterations):
        i, j  = rng.sample(range(n), 2)
        cand  = _cross_p2(lines_h[i], lines_h[j])
        cx, cy, cw = cand
        if abs(cx) + abs(cy) + abs(cw) < 1e-10:
            continue
        cand   = _norm_p2(cand)
        inliers = [k for k in range(n)
                   if _angular_dist_to_vp(segments[k], cand) < threshold_deg]
        if len(inliers) > len(best_in):
            best_in = inliers
            best_vp = cand

    if best_vp is None or len(best_in) < 2:
        return best_vp, best_in

    # SVD refinement on inlier set
    A  = np.array([lines_h[k] for k in best_in], dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    refined  = _norm_p2(tuple(float(v) for v in Vt[-1]))   # type: ignore[arg-type]
    ref_in   = [k for k in range(n)
                if _angular_dist_to_vp(segments[k], refined) < threshold_deg]
    if len(ref_in) >= len(best_in):
        return refined, ref_in
    return best_vp, best_in


# ============================================================
# Multi-VP estimation  (one VP per angle cluster)
# ============================================================

def estimate_vps(
    segments:      List[Segment],
    labels:        List[int],
    n_clusters:    int,
    n_iterations:  int   = 500,
    threshold_deg: float = 2.5,
) -> List[Dict[str, Any]]:
    """
    Estimate one vanishing point per orientation cluster.

    Returns a list of result dicts, each containing:
        vp, vp_image, in_image, inlier_count, total_count, cluster_idx
    """
    out: List[Dict[str, Any]] = []
    for ci in range(n_clusters):
        segs_ci = [s for s, l in zip(segments, labels) if l == ci]
        if len(segs_ci) < 2:
            continue
        vp, inliers = ransac_vp(segs_ci, n_iterations, threshold_deg, seed=ci)
        if vp is None:
            continue
        out.append(dict(
            vp=vp, vp_image=None, in_image=False,
            inlier_count=len(inliers), total_count=len(segs_ci),
            cluster_idx=ci,
        ))
    return out


def finalise_vps(
    vp_results: List[Dict[str, Any]],
    img_shape:  Tuple[int, ...],
) -> List[Dict[str, Any]]:
    """Add Euclidean image coordinates to each VP result dict."""
    for r in vp_results:
        coords, in_img = _to_euclidean(r["vp"], img_shape)
        r["vp_image"] = coords
        r["in_image"] = in_img
    return vp_results


# ============================================================
# Horizon line
# ============================================================

def estimate_horizon(
    vp_results: List[Dict[str, Any]],
    img_shape:  Tuple[int, ...],
) -> Optional[Dict[str, Any]]:
    """
    Estimate the horizon line from the detected vanishing points.

    With ≥ 2 finite VPs: h = V₁ × V₂  (cross product in ℙ²)
    With 1 finite VP:    h = horizontal line through VP
    With 0 finite VPs:   None

    Returns dict with keys:
        line (HomogLine), y_at_left, y_at_right, y_fraction, tilt_deg
    """
    h, w = img_shape[:2]
    finite = [r for r in vp_results if r["vp_image"] is not None]

    hl: Optional[HomogLine] = None

    if len(finite) >= 2:
        raw    = _cross_p2(finite[0]["vp"], finite[1]["vp"])
        a, b, c = raw
        n  = math.sqrt(a * a + b * b) + 1e-12
        hl = (a / n, b / n, c / n)
    elif len(finite) == 1:
        _, py  = finite[0]["vp_image"]
        hl = (0.0, 1.0, -float(py))    # 0·x + 1·y − py = 0

    if hl is None:
        return None

    a, b, c = hl
    if abs(b) < 1e-10:
        return None   # degenerate vertical horizon

    y_l  = -c / b
    y_r  = -(c + a * w) / b
    yf   = ((y_l + y_r) / 2.0) / h
    tilt = math.degrees(math.atan2(y_r - y_l, float(w)))

    return dict(line=hl, y_at_left=y_l, y_at_right=y_r,
                y_fraction=yf, tilt_deg=tilt)


# ============================================================
# Geometric reading  (perspective classification)
# ============================================================

def classify_perspective(
    vp_results: List[Dict[str, Any]],
    horizon:    Optional[Dict[str, Any]],
    img_shape:  Tuple[int, ...],
) -> Dict[str, Any]:
    """
    Interpret the estimated geometric structure of the image.

    Returns a display-ready dict with all textual analysis results.
    """
    h, w      = img_shape[:2]
    n_valid   = len(vp_results)

    if   n_valid == 0: ptype = "Undetermined"
    elif n_valid == 1: ptype = "1-point perspective"
    elif n_valid == 2: ptype = "2-point perspective"
    else:              ptype = "3-point perspective"

    # Camera position from horizon height
    cam_pos = "Unknown (no horizon found)"
    hor_notes: List[str] = []
    if horizon is not None:
        yf   = horizon["y_fraction"]
        tilt = abs(horizon["tilt_deg"])
        if   yf < 0.30: cam_pos = "Camera elevated — bird's-eye / high vantage"
        elif yf > 0.70: cam_pos = "Camera below scene — worm's-eye / low vantage"
        else:           cam_pos = "Camera approximately at scene level"
        hor_notes.append(f"Horizon at {100 * yf:.1f}% from top of image")
        hor_notes.append(
            f"Horizon tilt: {tilt:.1f}°"
            + ("  (near-horizontal)" if tilt < 3.0 else "  (camera roll or tilted scene)")
        )

    # Lens / focal length estimate from VP separation
    focal_est = "Indeterminate"
    if (len(vp_results) >= 2
            and all(r["vp_image"] is not None for r in vp_results[:2])):
        p1, p2 = vp_results[0]["vp_image"], vp_results[1]["vp_image"]
        dist   = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        diag   = math.hypot(w, h)
        ratio  = dist / (diag + 1e-6)
        if   ratio < 1.5: focal_est = "Wide-angle lens (VPs close — strong convergence)"
        elif ratio < 3.5: focal_est = "Standard / normal lens"
        else:             focal_est = "Telephoto lens (VPs far apart — weak convergence)"

    # VP notes
    tags = ["VP₁ (left family)", "VP₂ (right family)", "VP₃ (vertical family)"]
    vp_notes: List[str] = []
    for i, r in enumerate(vp_results):
        tag = tags[min(i, 2)]
        if r["vp_image"] is None:
            vp_notes.append(f"{tag}: at infinity — truly parallel lines")
        else:
            px, py  = r["vp_image"]
            loc     = "inside image" if r["in_image"] else "outside image"
            vp_notes.append(
                f"{tag}: ({px:.0f}, {py:.0f}) [{loc}]  "
                f"{r['inlier_count']}/{r['total_count']} inlier lines"
            )

    # 3-point specific notes
    extra: List[str] = []
    if n_valid >= 3 and vp_results[2]["vp_image"] is not None:
        _, vy = vp_results[2]["vp_image"]
        if   vy < 0: extra.append("VP₃ above image → strong upward tilt (converging verticals)")
        elif vy > h: extra.append("VP₃ below image → downward tilt (diverging verticals)")
        else:        extra.append("VP₃ inside image → extreme camera tilt / foreshortening")

    return dict(
        perspective_type=ptype,
        camera_position=cam_pos,
        focal_estimate=focal_est,
        horizon_notes=hor_notes,
        vp_notes=vp_notes,
        extra_notes=extra,
        n_vps=n_valid,
    )


# ============================================================
# Full pipeline entry point
# ============================================================

def run_pipeline(
    img_pil:       Any,
    params:        Dict[str, Any],
    step_callback: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the full perspective-analysis pipeline.

    Expected keys in `params`
    -------------------------
    max_side, method, canny_low, canny_high, blur_sigma,
    deep_threshold, hough_threshold, min_line_length, max_line_gap,
    hough_rho, hough_theta, n_vps, ransac_iters, ransac_threshold

    Calls step_callback(label: str, pct: int) at each stage if provided.
    """
    from config import METHOD_CANNY, METHOD_DEEP

    def _step(label: str, pct: int) -> None:
        if step_callback is not None:
            try:
                step_callback(label, pct)
            except Exception:
                pass

    method   = params.get("method",   METHOD_CANNY)
    max_side = int(params.get("max_side", 1024))
    n_vps    = int(params.get("n_vps",    2))

    # 1 ─ Preprocessing
    _step("Preprocessing image", 5)
    rgb, gray = preprocess(img_pil, max_side)
    img_shape = rgb.shape

    # 2 ─ Edge detection
    edge_message = ""
    _step("Running edge detection", 15)
    if method == METHOD_DEEP:
        thr      = float(params.get("deep_threshold", 0.32))
        edge_map, edge_message = detect_edges_deep(gray, thr)
    else:
        low   = float(params.get("canny_low",   50.0))
        high  = float(params.get("canny_high", 150.0))
        sigma = float(params.get("blur_sigma",   1.0))
        edge_map = detect_edges_canny(gray, low, high, sigma)

    # 3 ─ Line detection (Hough)
    _step("Detecting line segments (Hough)", 35)
    segments = detect_lines(
        edge_map,
        threshold  = int(params.get("hough_threshold",  50)),
        min_length = int(params.get("min_line_length",  40)),
        max_gap    = int(params.get("max_line_gap",     10)),
        rho        = float(params.get("hough_rho",       1.0)),
        theta_deg  = float(params.get("hough_theta",     1.0)),
    )

    # 4 ─ Clustering by orientation
    _step("Clustering line orientations", 55)
    labels, cluster_centers = cluster_by_angle(segments, n_clusters=n_vps)

    # 5 ─ Vanishing point estimation
    _step("Estimating vanishing points (RANSAC)", 70)
    vp_results = estimate_vps(
        segments, labels, n_vps,
        n_iterations  = int(params.get("ransac_iters",     500)),
        threshold_deg = float(params.get("ransac_threshold", 2.5)),
    )
    vp_results = finalise_vps(vp_results, img_shape)

    # 6 ─ Horizon
    _step("Estimating horizon line", 85)
    horizon = estimate_horizon(vp_results, img_shape)

    # 7 ─ Geometric reading
    _step("Classifying perspective", 93)
    reading = classify_perspective(vp_results, horizon, img_shape)

    return dict(
        rgb=rgb, gray=gray, edge_map=edge_map,
        segments=segments, labels=labels,
        cluster_centers=cluster_centers, n_clusters=n_vps,
        vp_results=vp_results, horizon=horizon,
        reading=reading, method=method, edge_message=edge_message,
        img_shape=img_shape,
    )
