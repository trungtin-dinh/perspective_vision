from __future__ import annotations

import os
from typing import Any, Dict, List


def _safe_int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


# ============================================================
# App-level constants
# ============================================================

APP_TITLE = "Perspective & Geometry Vision"
SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]

# Keep the environment variable deployable without letting it break the
# Streamlit slider range in ui.py.
MIN_IMAGE_SIDE = 128
MAX_ALLOWED_IMAGE_SIDE = 2048
DEFAULT_MAX_SIDE = _clamp(
    _safe_int_env("MAX_IMAGE_SIDE", 1024),
    MIN_IMAGE_SIDE,
    MAX_ALLOWED_IMAGE_SIDE,
)

# ============================================================
# Default image
# ============================================================

DEFAULT_IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/"
    "Vanishing_point_NYC.jpg/1280px-Vanishing_point_NYC.jpg"
)
DEFAULT_IMAGE_CAPTION = (
    "Synthetic 2-point perspective scene — generated locally, no network required. "
    "Upload your own image or use the Camera option to analyse a real photo."
)
DEFAULT_IMAGE_NAME = "Synthetic perspective demo"

# ============================================================
# Detection methods
# ============================================================

METHOD_CANNY = "Classical - Canny + Hough"
METHOD_DEEP = "Experimental - ResNet18 filters + Hough"
METHOD_OPTIONS = [METHOD_CANNY, METHOD_DEEP]

# ============================================================
# Pipeline stages
# ============================================================

STAGES = [
    "Edges",
    "Lines",
    "Clusters",
    "VPs + Horizon",
    "Geometric Reading",
]

# ============================================================
# Default pipeline parameters
# ============================================================

DEFAULT_CANNY_LOW = 50
DEFAULT_CANNY_HIGH = 150
DEFAULT_BLUR_SIGMA = 1.0
DEFAULT_DEEP_THRESHOLD = 0.32
DEFAULT_HOUGH_THRESHOLD = 50
DEFAULT_MIN_LINE_LENGTH = 40
DEFAULT_MAX_LINE_GAP = 10
DEFAULT_HOUGH_RHO = 1.0
DEFAULT_HOUGH_THETA = 1.0
DEFAULT_N_VPS = 2
DEFAULT_RANSAC_ITERS = 500
DEFAULT_RANSAC_THRESHOLD = 2.5
DEFAULT_LINE_WIDTH = 1.0

# ============================================================
# Portfolio links
# ============================================================

PORTFOLIO_LINKS: List[Dict[str, Any]] = [
    {
        "platform": "Streamlit",
        "label": "trungtin-dinh",
        "url": "https://share.streamlit.io/user/trungtin-dinh",
        "icon_url": "https://cdn.simpleicons.org/streamlit/FF4B4B",
    },
    {
        "platform": "GitHub",
        "label": "trungtin-dinh",
        "url": "https://github.com/trungtin-dinh",
        "icon_url": "https://cdn.simpleicons.org/github/FFFFFF",
    },
    {
        "platform": "LinkedIn",
        "label": "Trung-Tin Dinh",
        "url": "https://www.linkedin.com/in/trung-tin-dinh/",
        "icon_url": "https://upload.wikimedia.org/wikipedia/commons/8/81/LinkedIn_icon.svg",
    },
    {
        "platform": "Hugging Face",
        "label": "trungtindinh",
        "url": "https://huggingface.co/trungtindinh",
        "icon_url": "https://cdn.simpleicons.org/huggingface/FFD21E",
    },
    {
        "platform": "Medium",
        "label": "@trungtin.dinh",
        "url": "https://medium.com/@trungtin.dinh",
        "icon_url": "https://cdn.simpleicons.org/medium/FFFFFF",
    },
    {
        "platform": "CV FR",
        "label": "CV FR",
        "url": "https://e.pcloud.link/publink/show?code=XZX81iZss7g3iD9fGJXmPRRGSi7LBTvLcgX",
        "icon_url": "https://upload.wikimedia.org/wikipedia/commons/8/87/PDF_file_icon.svg",
    },
    {
        "platform": "CV EN",
        "label": "CV EN",
        "url": "https://e.pcloud.link/publink/show?code=XZ581iZBQvbu1mFKjziunF9lblghze8OXkk",
        "icon_url": "https://upload.wikimedia.org/wikipedia/commons/8/87/PDF_file_icon.svg",
    },
]
