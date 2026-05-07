from __future__ import annotations

import os

# ============================================================
# App-level constants
# ============================================================

APP_TITLE   = "Perspective & Geometry Vision"
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "1024"))
SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]

# ============================================================
# Default image  (Piazza San Marco — Wikimedia, public domain)
# ============================================================

DEFAULT_IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/"
    "Vanishing_point_NYC.jpg/1280px-Vanishing_point_NYC.jpg"
)
DEFAULT_IMAGE_CAPTION = (
    "Default sample: 'Vanishing Point, New York City' "
    "(Wikimedia Commons, CC BY-SA). "
    "Preloaded to let you test the app immediately."
)
DEFAULT_IMAGE_NAME = "NYC Street – Vanishing Point"

# ============================================================
# Detection methods
# ============================================================

METHOD_CANNY = "Classical — Canny + Hough"
METHOD_DEEP  = "Learned — ResNet18 filters + Hough"
METHOD_OPTIONS = [METHOD_CANNY, METHOD_DEEP]

# ============================================================
# Pipeline stages  (shown in output stage selector)
# ============================================================

STAGES = [
    "1 · Edges",
    "2 · Lines",
    "3 · Clusters",
    "4 · Vanishing Points + Horizon",
    "5 · Geometric Reading",
]

# ============================================================
# Default pipeline parameters
# ============================================================

DEFAULT_MAX_SIDE         = MAX_IMAGE_SIDE
DEFAULT_CANNY_LOW        = 50
DEFAULT_CANNY_HIGH       = 150
DEFAULT_BLUR_SIGMA       = 1.0
DEFAULT_DEEP_THRESHOLD   = 0.32

DEFAULT_HOUGH_THRESHOLD  = 50
DEFAULT_MIN_LINE_LENGTH  = 40
DEFAULT_MAX_LINE_GAP     = 10
DEFAULT_HOUGH_RHO        = 1.0
DEFAULT_HOUGH_THETA      = 1.0

DEFAULT_N_VPS            = 2       # 1 / 2 / 3
DEFAULT_RANSAC_ITERS     = 500
DEFAULT_RANSAC_THRESHOLD = 2.5     # degrees

DEFAULT_LINE_WIDTH       = 1.0

# ============================================================
# Portfolio links  (same as reference app)
# ============================================================

PORTFOLIO_LINKS = [
    {
        "platform": "Streamlit",
        "label":    "trungtin-dinh",
        "url":      "https://share.streamlit.io/user/trungtin-dinh",
        "icon_url": "https://cdn.simpleicons.org/streamlit/FF4B4B",
    },
    {
        "platform": "GitHub",
        "label":    "trungtin-dinh",
        "url":      "https://github.com/trungtin-dinh",
        "icon_url": "https://cdn.simpleicons.org/github/FFFFFF",
    },
    {
        "platform": "LinkedIn",
        "label":    "Trung-Tin Dinh",
        "url":      "https://www.linkedin.com/in/trung-tin-dinh/",
        "icon_url": "https://upload.wikimedia.org/wikipedia/commons/8/81/LinkedIn_icon.svg",
    },
    {
        "platform": "Hugging Face",
        "label":    "trungtindinh",
        "url":      "https://huggingface.co/trungtindinh",
        "icon_url": "https://cdn.simpleicons.org/huggingface/FFD21E",
    },
    {
        "platform": "Medium",
        "label":    "@trungtin.dinh",
        "url":      "https://medium.com/@trungtin.dinh",
        "icon_url": "https://cdn.simpleicons.org/medium/FFFFFF",
    },
    {
        "platform": "CV FR",
        "label":    "CV FR",
        "url":      "https://e.pcloud.link/publink/show?code=XZX81iZss7g3iD9fGJXmPRRGSi7LBTvLcgX",
        "icon_url": "https://upload.wikimedia.org/wikipedia/commons/8/87/PDF_file_icon.svg",
    },
    {
        "platform": "CV EN",
        "label":    "CV EN",
        "url":      "https://e.pcloud.link/publink/show?code=XZ581iZBQvbu1mFKjziunF9lblghze8OXkk",
        "icon_url": "https://upload.wikimedia.org/wikipedia/commons/8/87/PDF_file_icon.svg",
    },
]
