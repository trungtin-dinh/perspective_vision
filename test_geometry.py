from __future__ import annotations

import math

import numpy as np
from PIL import Image

from geometry import (
    _cross_p2,
    _seg_to_homog_line,
    _to_euclidean,
    detect_lines,
    preprocess,
    ransac_vp,
)


def test_preprocess_resizes_to_max_side() -> None:
    img = Image.fromarray(np.zeros((80, 200, 3), dtype=np.uint8))
    rgb, gray = preprocess(img, max_side=160)
    assert max(rgb.shape[:2]) == 160
    assert gray.ndim == 2


def test_homogeneous_line_from_horizontal_segment() -> None:
    line = _seg_to_homog_line((0, 10, 20, 10))
    a, b, c = line
    assert abs(a) < 1e-9
    assert abs(abs(b) - 1.0) < 1e-9
    assert abs(a * 5 + b * 10 + c) < 1e-9


def test_cross_product_line_intersection() -> None:
    # x = 2 and y = 3 intersect at (2, 3).
    line_x = (1.0, 0.0, -2.0)
    line_y = (0.0, 1.0, -3.0)
    point = _cross_p2(line_x, line_y)
    coords, in_image = _to_euclidean(point, (10, 10, 3))
    assert coords is not None
    assert math.isclose(coords[0], 2.0)
    assert math.isclose(coords[1], 3.0)
    assert in_image


def test_ransac_vp_on_synthetic_segments() -> None:
    # Segments lying on rays that converge toward a finite VP near (100, 50).
    vp = (100.0, 50.0)
    segments = []
    for y in range(20, 90, 10):
        x1 = 10
        y1 = y
        t = 0.45
        x2 = int(x1 + t * (vp[0] - x1))
        y2 = int(y1 + t * (vp[1] - y1))
        segments.append((x1, y1, x2, y2))

    estimated, inliers = ransac_vp(segments, n_iterations=300, threshold_deg=3.0)
    assert estimated is not None
    assert len(inliers) >= len(segments) - 1
    coords, _ = _to_euclidean(estimated, (120, 160, 3))
    assert coords is not None
    assert abs(coords[0] - vp[0]) < 8.0
    assert abs(coords[1] - vp[1]) < 8.0


def test_detect_lines_empty_edge_map() -> None:
    edges = np.zeros((64, 64), dtype=np.uint8)
    assert detect_lines(edges) == []
