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

Segment = Tuple[int, int, int, int]
HomogPt = Tuple[float, float, float]
HomogLine = Tuple[float, float, float]

CLUSTER_COLORS: List[Tuple[int, int, int]] = [
    (220, 60, 60),
    (60, 120, 220),
    (40, 180, 80),
]

_WEIGHTS_CACHE = os.path.join(tempfile.gettempdir(), "perspviz_resnet18_conv1.npy")


# ============================================================
# Preprocessing
# ============================================================


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    max_side = max(128, min(2048, int(max_side)))
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess(img_pil: Any, max_side: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a PIL image to resized RGB and grayscale uint8 arrays."""
    rgb = np.array(img_pil.convert("RGB"))
    rgb = _resize_max_side(rgb, max_side)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray


# ============================================================
# Edge detection - Classical Canny
# ============================================================


def detect_edges_canny(
    gray: np.ndarray,
    low: float = 50.0,
    high: float = 150.0,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Run Canny edge detection with a Gaussian pre-filter."""
    low_i = int(max(1, min(400, round(low))))
    high_i = int(max(1, min(500, round(high))))
    if high_i <= low_i:
        high_i = min(500, low_i + 1)

    if blur_sigma > 0.1:
        kernel_size = int(2 * math.ceil(2 * blur_sigma) + 1) | 1
        gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), blur_sigma)

    return cv2.Canny(gray, low_i, high_i)


# ============================================================
# Edge detection - Experimental ResNet18 conv1 filter bank
# ============================================================


def _load_deep_filters() -> Optional[np.ndarray]:
    """Load 64 grayscale-averaged ResNet18 conv1 filters.

    The function first checks a small local numpy cache. If absent, it tries to
    load torchvision and download the pretrained ResNet18 weights. When torch or
    torchvision is unavailable, None is returned and the caller can fall back to
    Canny.
    """
    if os.path.exists(_WEIGHTS_CACHE):
        try:
            weights = np.load(_WEIGHTS_CACHE)
            if weights.shape == (64, 7, 7):
                return weights.astype(np.float32)
        except Exception:
            pass

    try:
        import torch  # noqa: F401
        import torchvision.models as models

        try:
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except AttributeError:
            net = models.resnet18(pretrained=True)  # type: ignore[call-arg]

        weights = net.conv1.weight.data.mean(dim=1).cpu().numpy().astype(np.float32)
        np.save(_WEIGHTS_CACHE, weights)
        return weights
    except Exception:
        return None


def detect_edges_deep(gray: np.ndarray, threshold: float = 0.32) -> Tuple[np.ndarray, str]:
    """Create an edge map from ResNet18 conv1 responses.

    This is an optional experimental mode. If torch/torchvision cannot be used,
    the function falls back to Canny and returns a human-readable message.
    """
    filters = _load_deep_filters()
    if filters is None:
        msg = (
            "Experimental ResNet18 mode is unavailable because torch/torchvision "
            "or the pretrained weights could not be loaded. Falling back to Canny."
        )
        return detect_edges_canny(gray), msg

    x = gray.astype(np.float32) / 255.0
    responses = np.stack(
        [cv2.filter2D(x, cv2.CV_32F, f, borderType=cv2.BORDER_REFLECT) for f in filters],
        axis=0,
    )

    edge_float = np.sqrt(np.mean(responses ** 2, axis=0))
    lo, hi = float(edge_float.min()), float(edge_float.max())
    edge_norm = (edge_float - lo) / (hi - lo + 1e-8)
    threshold = float(max(0.0, min(1.0, threshold)))
    edge_bin = (edge_norm > threshold).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge_bin = cv2.morphologyEx(edge_bin, cv2.MORPH_ERODE, kernel, iterations=1)

    msg = (
        "Experimental edge map: 64 ImageNet-pretrained ResNet18 conv1 filters, "
        "RMS aggregation, normalisation, and thresholding."
    )
    return edge_bin, msg


# ============================================================
# Line detection - Probabilistic Hough Transform
# ============================================================


def detect_lines(
    edges: np.ndarray,
    threshold: int = 50,
    min_length: int = 40,
    max_gap: int = 10,
    rho: float = 1.0,
    theta_deg: float = 1.0,
) -> List[Segment]:
    """Detect line segments using cv2.HoughLinesP."""
    raw = cv2.HoughLinesP(
        edges,
        rho=max(0.1, float(rho)),
        theta=math.radians(max(0.1, float(theta_deg))),
        threshold=max(1, int(threshold)),
        minLineLength=max(1, int(min_length)),
        maxLineGap=max(0, int(max_gap)),
    )
    if raw is None:
        return []
    return [tuple(int(v) for v in line[0]) for line in raw]  # type: ignore[return-value]


# ============================================================
# Line clustering by orientation angle
# ============================================================


def _seg_angle(seg: Segment) -> float:
    """Orientation angle of a segment in [0, 180)."""
    x1, y1, x2, y2 = seg
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _circ_dist(a: float, b: float) -> float:
    """Circular angular distance for unoriented image lines."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _smooth_circular(values: np.ndarray, window: int = 7) -> np.ndarray:
    """Uniform circular smoothing without scipy."""
    if len(values) == 0:
        return values
    window = max(1, int(window))
    half = window // 2
    out = np.empty(len(values), dtype=np.float64)
    idx = np.arange(len(values))
    for i in range(len(values)):
        out[i] = values[(idx + i - half) % len(values)].mean()
    return out


def cluster_by_angle(
    segments: List[Segment],
    n_clusters: int = 2,
    n_bins: int = 180,
) -> Tuple[List[int], List[float]]:
    """Cluster line segments by image orientation.

    This is intentionally lightweight and educational. It works best when each
    dominant 3D direction also forms a coherent image-orientation group.
    """
    n_clusters = max(1, int(n_clusters))
    if not segments:
        return [], []

    angles = np.array([_seg_angle(seg) for seg in segments], dtype=np.float64)
    hist, bin_edges = np.histogram(angles, bins=n_bins, range=(0.0, 180.0))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hist_s = _smooth_circular(hist.astype(np.float64), window=7)

    suppress_w = max(1, n_bins // (2 * n_clusters))
    found: List[float] = []
    work = hist_s.copy()
    for _ in range(n_clusters):
        idx = int(np.argmax(work))
        if work[idx] <= 0:
            break
        found.append(float(bin_centers[idx]))

        lo = (idx - suppress_w) % n_bins
        hi = (idx + suppress_w) % n_bins
        if lo < hi:
            work[lo:hi] = 0.0
        else:
            work[lo:] = 0.0
            work[:hi] = 0.0

    if not found:
        return [-1] * len(segments), []

    labels = [int(np.argmin([_circ_dist(angle, center) for center in found])) for angle in angles]
    return labels, found


# ============================================================
# Projective geometry helpers
# ============================================================


def _seg_to_homog_line(seg: Segment) -> HomogLine:
    """Lift a segment to a normalised homogeneous line ax + by + c = 0."""
    x1, y1, x2, y2 = (float(v) for v in seg)
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    norm = math.hypot(a, b)
    if norm < 1e-12:
        return 0.0, 0.0, 0.0
    return a / norm, b / norm, c / norm


def _cross_p2(
    u: Tuple[float, float, float],
    v: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Cross product in the projective plane."""
    a1, b1, c1 = u
    a2, b2, c2 = v
    return (
        b1 * c2 - c1 * b2,
        c1 * a2 - a1 * c2,
        a1 * b2 - b1 * a2,
    )


def _norm_p2(pt: HomogPt) -> HomogPt:
    x, y, w = pt
    norm = math.sqrt(x * x + y * y + w * w)
    if norm < 1e-12:
        return 0.0, 0.0, 0.0
    return x / norm, y / norm, w / norm


def _to_euclidean(
    pt: HomogPt,
    img_shape: Tuple[int, ...],
) -> Tuple[Optional[Tuple[float, float]], bool]:
    """Convert a homogeneous point to finite image coordinates when possible."""
    x, y, w = pt
    h, img_w = img_shape[:2]
    if abs(w) < 1e-6:
        return None, False
    px, py = x / w, y / w
    return (px, py), (0.0 <= px <= img_w and 0.0 <= py <= h)


# ============================================================
# RANSAC vanishing-point estimator
# ============================================================


def _angular_dist_to_vp(seg: Segment, vp: HomogPt) -> float:
    """Angular distance between a segment direction and a VP ray."""
    x1, y1, x2, y2 = (float(v) for v in seg)
    vx, vy, vw = vp

    seg_dx = x2 - x1
    seg_dy = y2 - y1
    seg_len = math.hypot(seg_dx, seg_dy)
    if seg_len < 1e-6:
        return 90.0

    if abs(vw) > 1e-6:
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ray_dx = vx / vw - mx
        ray_dy = vy / vw - my
    else:
        ray_dx, ray_dy = vx, vy

    ray_len = math.hypot(ray_dx, ray_dy)
    if ray_len < 1e-6:
        return 0.0

    cos_value = abs(seg_dx * ray_dx + seg_dy * ray_dy) / (seg_len * ray_len)
    cos_value = max(-1.0, min(1.0, cos_value))
    return math.degrees(math.acos(cos_value))


def ransac_vp(
    segments: List[Segment],
    n_iterations: int = 500,
    threshold_deg: float = 2.5,
    seed: int = 42,
) -> Tuple[Optional[HomogPt], List[int]]:
    """Estimate one vanishing point from a cluster of line segments."""
    n = len(segments)
    if n < 2:
        return None, []

    lines_h = [_seg_to_homog_line(seg) for seg in segments]
    valid_indices = [i for i, line in enumerate(lines_h) if abs(line[0]) + abs(line[1]) > 1e-12]
    if len(valid_indices) < 2:
        return None, []

    rng = random.Random(seed)
    best_vp: Optional[HomogPt] = None
    best_inliers: List[int] = []
    n_iterations = max(1, int(n_iterations))
    threshold_deg = max(0.1, float(threshold_deg))

    for _ in range(n_iterations):
        i, j = rng.sample(valid_indices, 2)
        cand = _cross_p2(lines_h[i], lines_h[j])
        if abs(cand[0]) + abs(cand[1]) + abs(cand[2]) < 1e-10:
            continue
        cand = _norm_p2(cand)
        inliers = [k for k in range(n) if _angular_dist_to_vp(segments[k], cand) < threshold_deg]
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_vp = cand

    if best_vp is None or len(best_inliers) < 2:
        return best_vp, best_inliers

    a_matrix = np.array([lines_h[k] for k in best_inliers], dtype=np.float64)
    _, _, vt = np.linalg.svd(a_matrix)
    refined = _norm_p2(tuple(float(v) for v in vt[-1]))  # type: ignore[arg-type]
    refined_inliers = [
        k for k in range(n) if _angular_dist_to_vp(segments[k], refined) < threshold_deg
    ]

    if len(refined_inliers) >= len(best_inliers):
        return refined, refined_inliers
    return best_vp, best_inliers


# ============================================================
# Multi-VP estimation
# ============================================================


def estimate_vps(
    segments: List[Segment],
    labels: List[int],
    n_clusters: int,
    n_iterations: int = 500,
    threshold_deg: float = 2.5,
) -> List[Dict[str, Any]]:
    """Estimate one VP per orientation cluster."""
    results: List[Dict[str, Any]] = []
    for cluster_idx in range(max(1, int(n_clusters))):
        cluster_segments = [seg for seg, label in zip(segments, labels) if label == cluster_idx]
        if len(cluster_segments) < 2:
            continue
        vp, inliers = ransac_vp(
            cluster_segments,
            n_iterations=n_iterations,
            threshold_deg=threshold_deg,
            seed=42 + cluster_idx,
        )
        if vp is None:
            continue
        total = len(cluster_segments)
        results.append(
            {
                "vp": vp,
                "vp_image": None,
                "in_image": False,
                "inlier_count": len(inliers),
                "total_count": total,
                "inlier_ratio": len(inliers) / max(total, 1),
                "cluster_idx": cluster_idx,
            }
        )
    return results


def finalise_vps(
    vp_results: List[Dict[str, Any]],
    img_shape: Tuple[int, ...],
) -> List[Dict[str, Any]]:
    """Attach finite image coordinates to VP result dictionaries."""
    for result in vp_results:
        coords, in_image = _to_euclidean(result["vp"], img_shape)
        result["vp_image"] = coords
        result["in_image"] = in_image
    return vp_results


# ============================================================
# Horizon line
# ============================================================


def estimate_horizon(
    vp_results: List[Dict[str, Any]],
    img_shape: Tuple[int, ...],
) -> Optional[Dict[str, Any]]:
    """Estimate a horizon line from finite vanishing points."""
    h, w = img_shape[:2]
    finite = [result for result in vp_results if result.get("vp_image") is not None]

    horizon_line: Optional[HomogLine] = None
    if len(finite) >= 2:
        raw = _cross_p2(finite[0]["vp"], finite[1]["vp"])
        a, b, c = raw
        norm = math.hypot(a, b)
        if norm >= 1e-12:
            horizon_line = (a / norm, b / norm, c / norm)
    elif len(finite) == 1:
        _, py = finite[0]["vp_image"]
        horizon_line = (0.0, 1.0, -float(py))

    if horizon_line is None:
        return None

    a, b, c = horizon_line
    if abs(b) < 1e-10:
        return None

    y_left = -c / b
    y_right = -(c + a * w) / b
    y_fraction = ((y_left + y_right) / 2.0) / max(h, 1)
    tilt_deg = math.degrees(math.atan2(y_right - y_left, float(max(w, 1))))

    return {
        "line": horizon_line,
        "y_at_left": y_left,
        "y_at_right": y_right,
        "y_fraction": y_fraction,
        "tilt_deg": tilt_deg,
    }


# ============================================================
# Geometric reading
# ============================================================


def classify_perspective(
    vp_results: List[Dict[str, Any]],
    horizon: Optional[Dict[str, Any]],
    img_shape: Tuple[int, ...],
) -> Dict[str, Any]:
    """Create a display-ready interpretation of the estimated geometry."""
    h, w = img_shape[:2]
    n_valid = len(vp_results)

    if n_valid == 0:
        perspective_type = "Undetermined"
    elif n_valid == 1:
        perspective_type = "1-point perspective"
    elif n_valid == 2:
        perspective_type = "2-point perspective"
    else:
        perspective_type = "3-point perspective"

    camera_position = "Unknown - no horizon found"
    horizon_notes: List[str] = []
    if horizon is not None:
        y_fraction = float(horizon["y_fraction"])
        tilt = abs(float(horizon["tilt_deg"]))
        if y_fraction < 0.30:
            camera_position = "Camera elevated - high vantage point"
        elif y_fraction > 0.70:
            camera_position = "Camera below scene level - low vantage point"
        else:
            camera_position = "Camera approximately at scene level"
        horizon_notes.append(f"Horizon at {100.0 * y_fraction:.1f}% from the top of the image")
        horizon_notes.append(
            f"Horizon tilt: {tilt:.1f} degrees"
            + (" - near-horizontal" if tilt < 3.0 else " - camera roll or tilted scene")
        )

    focal_estimate = "Indeterminate"
    if len(vp_results) >= 2 and all(result.get("vp_image") is not None for result in vp_results[:2]):
        p1 = vp_results[0]["vp_image"]
        p2 = vp_results[1]["vp_image"]
        distance = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        diagonal = math.hypot(w, h)
        ratio = distance / (diagonal + 1e-6)
        if ratio < 1.5:
            focal_estimate = "Wide-angle appearance - strong convergence"
        elif ratio < 3.5:
            focal_estimate = "Standard or normal-lens appearance"
        else:
            focal_estimate = "Telephoto-like appearance - weak convergence"

    vp_labels = ["VP1", "VP2", "VP3"]
    vp_notes: List[str] = []
    for idx, result in enumerate(vp_results):
        label = vp_labels[min(idx, 2)]
        ratio = float(result.get("inlier_ratio", 0.0))
        confidence = "high" if ratio >= 0.70 else "medium" if ratio >= 0.40 else "low"
        if result.get("vp_image") is None:
            vp_notes.append(
                f"{label}: at infinity - parallel image lines, "
                f"{result['inlier_count']}/{result['total_count']} inliers ({confidence} confidence)"
            )
        else:
            px, py = result["vp_image"]
            location = "inside image" if result.get("in_image") else "outside image"
            vp_notes.append(
                f"{label}: ({px:.0f}, {py:.0f}) [{location}], "
                f"{result['inlier_count']}/{result['total_count']} inliers ({confidence} confidence)"
            )

    extra_notes: List[str] = []
    if n_valid == 0:
        extra_notes.append("No reliable VP found. Try lowering the Hough threshold or using a clearer architectural image.")
    if n_valid >= 3 and vp_results[2].get("vp_image") is not None:
        _, vy = vp_results[2]["vp_image"]
        if vy < 0:
            extra_notes.append("VP3 above the image suggests upward camera tilt.")
        elif vy > h:
            extra_notes.append("VP3 below the image suggests downward camera tilt.")
        else:
            extra_notes.append("VP3 inside the image suggests strong foreshortening or extreme camera tilt.")

    return {
        "perspective_type": perspective_type,
        "camera_position": camera_position,
        "focal_estimate": focal_estimate,
        "horizon_notes": horizon_notes,
        "vp_notes": vp_notes,
        "extra_notes": extra_notes,
        "n_vps": n_valid,
    }


# ============================================================
# Full pipeline entry point
# ============================================================


def run_pipeline(
    img_pil: Any,
    params: Dict[str, Any],
    step_callback: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Execute the full perspective-analysis pipeline."""
    from config import METHOD_CANNY, METHOD_DEEP

    def _step(label: str, pct: int) -> None:
        if step_callback is None:
            return
        try:
            step_callback(label, pct)
        except Exception:
            pass

    method = str(params.get("method", METHOD_CANNY))
    max_side = max(128, min(2048, int(params.get("max_side", 1024))))
    n_vps = max(1, min(3, int(params.get("n_vps", 2))))

    _step("Preprocessing image", 5)
    rgb, gray = preprocess(img_pil, max_side)
    img_shape = rgb.shape

    edge_message = ""
    _step("Running edge detection", 15)
    if method == METHOD_DEEP:
        threshold = float(params.get("deep_threshold", 0.32))
        edge_map, edge_message = detect_edges_deep(gray, threshold)
    else:
        low = float(params.get("canny_low", 50.0))
        high = float(params.get("canny_high", 150.0))
        sigma = float(params.get("blur_sigma", 1.0))
        edge_map = detect_edges_canny(gray, low, high, sigma)

    _step("Detecting line segments", 35)
    segments = detect_lines(
        edge_map,
        threshold=int(params.get("hough_threshold", 50)),
        min_length=int(params.get("min_line_length", 40)),
        max_gap=int(params.get("max_line_gap", 10)),
        rho=float(params.get("hough_rho", 1.0)),
        theta_deg=float(params.get("hough_theta", 1.0)),
    )

    _step("Clustering line orientations", 55)
    labels, cluster_centers = cluster_by_angle(segments, n_clusters=n_vps)

    _step("Estimating vanishing points", 70)
    vp_results = estimate_vps(
        segments,
        labels,
        n_vps,
        n_iterations=int(params.get("ransac_iters", 500)),
        threshold_deg=float(params.get("ransac_threshold", 2.5)),
    )
    vp_results = finalise_vps(vp_results, img_shape)

    _step("Estimating horizon line", 85)
    horizon = estimate_horizon(vp_results, img_shape)

    _step("Classifying perspective", 93)
    reading = classify_perspective(vp_results, horizon, img_shape)

    _step("Done", 100)
    return {
        "rgb": rgb,
        "gray": gray,
        "edge_map": edge_map,
        "segments": segments,
        "labels": labels,
        "cluster_centers": cluster_centers,
        "n_clusters": n_vps,
        "vp_results": vp_results,
        "horizon": horizon,
        "reading": reading,
        "method": method,
        "edge_message": edge_message,
        "img_shape": img_shape,
    }
