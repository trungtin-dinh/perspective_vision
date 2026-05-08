from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from config import (
    APP_TITLE,
    DEFAULT_BLUR_SIGMA,
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    DEFAULT_DEEP_THRESHOLD,
    DEFAULT_HOUGH_RHO,
    DEFAULT_HOUGH_THETA,
    DEFAULT_HOUGH_THRESHOLD,
    DEFAULT_IMAGE_CAPTION,
    DEFAULT_IMAGE_NAME,
    DEFAULT_LINE_WIDTH,
    DEFAULT_MAX_LINE_GAP,
    DEFAULT_MAX_SIDE,
    DEFAULT_MIN_LINE_LENGTH,
    DEFAULT_N_VPS,
    DEFAULT_RANSAC_ITERS,
    DEFAULT_RANSAC_THRESHOLD,
    MAX_ALLOWED_IMAGE_SIDE,
    METHOD_CANNY,
    METHOD_DEEP,
    METHOD_OPTIONS,
    MIN_IMAGE_SIDE,
    PORTFOLIO_LINKS,
    STAGES,
    SUPPORTED_IMAGE_TYPES,
)
from geometry import CLUSTER_COLORS, run_pipeline
from visualization import render_stage


# ============================================================
# Documentation loading
# ============================================================


def _load_doc(filename: str) -> str:
    base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    for path in (os.path.join(base, filename), os.path.join(os.getcwd(), filename)):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as file:
                return file.read()
    return ""


def _split_by_h2(text: str) -> Dict[str, str]:
    sections: Dict[str, str] = {}
    for part in re.split(r"(?m)^##\s+", text.strip()):
        part = part.strip()
        if not part:
            continue
        title = part.splitlines()[0].strip()
        if title.lower() in {"table des matières", "table of contents"}:
            continue
        sections[title] = "## " + part
    return sections if sections else {"Documentation": text}


DOC_FR = _split_by_h2(_load_doc("documentation_fr.md"))
DOC_EN = _split_by_h2(_load_doc("documentation_en.md"))
DOC_FR_TITLES = list(DOC_FR.keys())
DOC_EN_TITLES = list(DOC_EN.keys())


# ============================================================
# Page config and style
# ============================================================


def configure_page() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
<style>
.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2rem;
}
.app-title {
    font-size: 2.15rem;
    font-weight: 760;
    line-height: 1.05;
    margin-bottom: 0.25rem;
}
.app-subtitle {
    color: rgba(255, 255, 255, 0.68);
    font-size: 0.98rem;
    margin-bottom: 0.8rem;
}
.portfolio-row {
    display: flex;
    justify-content: flex-end;
    gap: 0.55rem;
    align-items: center;
    margin-top: -0.45rem;
    margin-bottom: 0.75rem;
}
.portfolio-link {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 32px;
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 999px;
    background: rgba(255,255,255,0.04);
    color: white !important;
    text-decoration: none !important;
    padding: 0.22rem 0.48rem;
}
.portfolio-link img {
    width: 18px;
    height: 18px;
    object-fit: contain;
    display: block;
}
.portfolio-label {
    font-size: 0.78rem;
    margin-left: 0.30rem;
}
.small-caption {
    color: rgba(255,255,255,0.62);
    font-size: 0.82rem;
    margin-top: 0.35rem;
}
.reading-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.55rem;
    margin-top: 0.35rem;
    margin-bottom: 0.55rem;
}
.reading-card {
    border: 1px solid rgba(255,255,255,0.12);
    background: rgba(255,255,255,0.04);
    border-radius: 0.75rem;
    padding: 0.7rem 0.75rem;
}
.reading-card-label {
    color: rgba(255,255,255,0.58);
    font-size: 0.72rem;
    margin-bottom: 0.25rem;
}
.reading-card-value {
    color: white;
    font-size: 0.9rem;
    font-weight: 650;
    line-height: 1.25;
}
.note-card {
    border-left: 3px solid rgba(255, 215, 0, 0.85);
    background: rgba(255,255,255,0.035);
    padding: 0.45rem 0.6rem;
    margin-bottom: 0.35rem;
    border-radius: 0.35rem;
    color: rgba(255,255,255,0.84);
    font-size: 0.86rem;
}
.param-title {
    font-size: 0.88rem;
    font-weight: 700;
    margin-bottom: 0.35rem;
}
</style>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# Session state
# ============================================================


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "result": None,
        "run_requested": False,
        "run_in_progress": False,
        "last_run_status": None,
        "selected_stage": STAGES[-1],
        "doc_fr_title": DOC_FR_TITLES[0] if DOC_FR_TITLES else "",
        "doc_en_title": DOC_EN_TITLES[0] if DOC_EN_TITLES else "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _request_run() -> None:
    st.session_state.run_requested = True
    st.session_state.run_in_progress = True
    st.session_state.last_run_status = None


# ============================================================
# Generic UI helpers
# ============================================================


def _button(
    label: str,
    *,
    key: Optional[str] = None,
    type: str = "secondary",
    disabled: bool = False,
    on_click: Optional[Any] = None,
    args: Tuple[Any, ...] = (),
) -> bool:
    try:
        return st.button(
            label,
            key=key,
            type=type,
            disabled=disabled,
            on_click=on_click,
            args=args,
            width="stretch",
        )
    except TypeError:
        return st.button(
            label,
            key=key,
            type=type,
            disabled=disabled,
            on_click=on_click,
            args=args,
            use_container_width=True,
        )


def _st_image_full_width(image: Any, **kwargs: Any) -> None:
    try:
        st.image(image, width="stretch", **kwargs)
    except TypeError:
        st.image(image, use_container_width=True, **kwargs)


def _image_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


def _params_hash(params: Dict[str, Any]) -> str:
    normalised = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:20]


def _generate_synthetic_default() -> bytes:
    """
    Render a synthetic 2-point perspective architectural wireframe as JPEG bytes.

    This is the built-in default image.  It requires no network access and is
    guaranteed to succeed, so the app never shows an error on first load.
    The scene is a building corner with two facade planes converging to
    off-screen left and right vanishing points, plus a ground grid — exactly
    the kind of geometry this app is designed to analyse.
    """
    W, H = 900, 580
    img = np.zeros((H, W, 3), dtype=np.uint8)
    hy  = int(H * 0.37)        # horizon y
    cx  = W // 2               # building corner x
    top_y = int(hy - 0.30 * H) # top of corner
    vp_l  = (-420, hy)          # left VP  (off-screen)
    vp_r  = (W + 420, hy)       # right VP (off-screen)

    # Sky — stored BGR (cv2 convention)
    for y in range(hy + 50):
        t = y / max(hy + 50, 1)
        img[y] = [int(220 - 15*t), int(170 + 30*t), int(105 + 60*t)]

    # Ground
    for y in range(hy, H):
        t = (y - hy) / max(H - hy, 1)
        v = int(55 + 52*t)
        img[y] = [int(v * 0.88), int(v * 0.93), v]

    def _ry(x0: int, y0: int, vp: tuple, x: int) -> int:
        """y on the ray from (x0,y0) toward vp at horizontal position x."""
        if abs(vp[0] - x0) < 1:
            return y0
        return int(y0 + (x - x0) / (vp[0] - x0) * (vp[1] - y0))

    edge  = (220, 218, 212)
    wall_l = (185, 182, 175)
    wall_r = (165, 162, 155)

    # Central vertical corner edge
    cv2.line(img, (cx, top_y), (cx, H - 1), edge, 3, cv2.LINE_AA)

    # Roof edges to each VP
    cv2.line(img, (cx, top_y), (0,     _ry(cx, top_y, vp_l, 0)),     edge, 2, cv2.LINE_AA)
    cv2.line(img, (cx, top_y), (W - 1, _ry(cx, top_y, vp_r, W - 1)), edge, 2, cv2.LINE_AA)

    # Left facade: horizontal floor lines converging to vp_l
    for i in range(1, 9):
        yc = int(top_y + i * (H - top_y) / 9)
        cv2.line(img, (cx, yc), (0, _ry(cx, yc, vp_l, 0)), wall_l, 1, cv2.LINE_AA)

    # Right facade: horizontal floor lines converging to vp_r
    for i in range(1, 9):
        yc = int(top_y + i * (H - top_y) / 9)
        cv2.line(img, (cx, yc), (W - 1, _ry(cx, yc, vp_r, W - 1)), wall_r, 1, cv2.LINE_AA)

    # Left facade: vertical column lines
    for frac in [0.12, 0.26, 0.42, 0.58, 0.74, 0.88]:
        x = int(frac * cx)
        cv2.line(img, (x, _ry(cx, top_y, vp_l, x)), (x, H - 1), wall_l, 1, cv2.LINE_AA)

    # Right facade: vertical column lines
    for frac in [0.12, 0.26, 0.42, 0.58, 0.74, 0.88]:
        x = int(cx + frac * (W - cx))
        cv2.line(img, (x, _ry(cx, top_y, vp_r, x)), (x, H - 1), wall_r, 1, cv2.LINE_AA)

    # Ground grid — left family (converge to vp_r)
    for i in range(1, 6):
        yg = hy + int(i * (H - hy) / 6)
        cv2.line(img, (0, yg), (W - 1, _ry(0, yg, vp_r, W - 1)), (82, 80, 78), 1, cv2.LINE_AA)

    # Ground grid — right family (converge to vp_l)
    for i in range(1, 6):
        yg = hy + int(i * (H - hy) / 6)
        cv2.line(img, (W - 1, yg), (0, _ry(W - 1, yg, vp_l, 0)), (78, 76, 74), 1, cv2.LINE_AA)

    # Subtle horizon guide
    cv2.line(img, (0, hy), (W - 1, hy), (60, 155, 185), 1, cv2.LINE_AA)

    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return bytes(buf)


# ============================================================
# Portfolio links
# ============================================================


def render_portfolio_links() -> None:
    parts: List[str] = []
    for item in PORTFOLIO_LINKS:
        platform = html.escape(str(item["platform"]))
        label = html.escape(str(item["label"]))
        url = html.escape(str(item["url"]), quote=True)
        icon_url = html.escape(str(item["icon_url"]), quote=True)
        show_label = item["platform"] in {"CV FR", "CV EN"}
        label_html = f'<span class="portfolio-label">{label}</span>' if show_label else ""
        parts.append(
            f'<a class="portfolio-link" href="{url}" target="_blank" rel="noopener" title="{platform}">'
            f'<img src="{icon_url}" alt="{platform}">{label_html}</a>'
        )
    st.markdown(f'<div class="portfolio-row">{"".join(parts)}</div>', unsafe_allow_html=True)


# ============================================================
# Documentation tab
# ============================================================


def _set_doc_section(state_key: str, title: str) -> None:
    st.session_state[state_key] = title


def render_documentation_tab(
    titles: List[str],
    sections: Dict[str, str],
    state_key: str,
) -> None:
    if not titles:
        st.warning("Documentation file not found.")
        return

    if st.session_state.get(state_key) not in sections:
        st.session_state[state_key] = titles[0]

    nav_col, content_col = st.columns([1, 3], gap="large")
    with nav_col:
        for title in titles:
            active = st.session_state[state_key] == title
            _button(
                title,
                key=f"{state_key}_{title}",
                type="primary" if active else "secondary",
                on_click=_set_doc_section,
                args=(state_key, title),
            )

    with content_col:
        st.markdown(sections[st.session_state[state_key]])


# ============================================================
# Input box
# ============================================================


def render_input_box() -> Tuple[
    Optional[bytes],
    Optional[Image.Image],
    Optional[str],
    Optional[str],
    str,
    bool,
]:
    uploaded_bytes: Optional[bytes] = None
    uploaded_image: Optional[Image.Image] = None
    image_hash: Optional[str] = None
    error: Optional[str] = None
    name = DEFAULT_IMAGE_NAME
    is_default = False

    source = st.radio(
        "Image source",
        ["Default image", "Upload image", "Camera"],
        horizontal=True,
        key="input_source_mode",
    )

    if source == "Default image":
        try:
            uploaded_bytes = _generate_synthetic_default()
            uploaded_image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
            image_hash     = _image_hash(uploaded_bytes)
            name           = DEFAULT_IMAGE_NAME
            is_default     = True
        except Exception as exc:
            error = str(exc)
    elif source == "Upload image":
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=SUPPORTED_IMAGE_TYPES,
            accept_multiple_files=False,
            key="file_uploader",
        )
        if uploaded_file is not None:
            try:
                uploaded_bytes = uploaded_file.getvalue()
                uploaded_image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                image_hash = _image_hash(uploaded_bytes)
                name = uploaded_file.name
            except Exception as exc:
                error = str(exc)
    else:
        camera_file = st.camera_input("Take a picture", key="camera_input")
        if camera_file is not None:
            try:
                uploaded_bytes = camera_file.getvalue()
                uploaded_image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                image_hash = _image_hash(uploaded_bytes)
                name = camera_file.name or "camera.jpg"
            except Exception as exc:
                error = str(exc)

    return uploaded_bytes, uploaded_image, image_hash, error, name, is_default


# ============================================================
# Parameters
# ============================================================


def render_parameters(image_ready: bool) -> Dict[str, Any]:
    params: Dict[str, Any] = {}

    with st.expander("⚙ Parameters", expanded=False):
        tab_det, tab_hough, tab_vp, tab_viz = st.tabs(
            ["Detection", "Lines (Hough)", "Vanishing Points", "Visualisation"]
        )

        with tab_det:
            d_left, d_right = st.columns(2, gap="large")
            with d_left:
                with st.container(border=True):
                    st.markdown('<div class="param-title">Method</div>', unsafe_allow_html=True)
                    method = st.selectbox(
                        "Edge detection method",
                        METHOD_OPTIONS,
                        index=0,
                        key="method_select",
                        disabled=not image_ready,
                        help=(
                            "Classical mode: Gaussian blur, Canny edge detection, then "
                            "Probabilistic Hough Transform.\n\n"
                            "Experimental mode: 64 pretrained ResNet18 conv1 filters are "
                            "applied to the grayscale image, aggregated by RMS, normalised, "
                            "and thresholded. If torch/torchvision is unavailable, the app "
                            "falls back to Canny."
                        ),
                    )
                    params["method"] = method

                with st.container(border=True):
                    st.markdown('<div class="param-title">Image scale</div>', unsafe_allow_html=True)
                    max_side = st.slider(
                        "Max image side (px)",
                        MIN_IMAGE_SIDE,
                        MAX_ALLOWED_IMAGE_SIDE,
                        DEFAULT_MAX_SIDE,
                        64,
                        disabled=not image_ready,
                        help="The image is downscaled before processing if its longest side is larger than this value.",
                    )
                    params["max_side"] = max_side

            with d_right:
                is_canny = method == METHOD_CANNY
                with st.container(border=True):
                    st.markdown('<div class="param-title">Canny parameters</div>', unsafe_allow_html=True)
                    if not is_canny:
                        st.caption("Disabled when the experimental ResNet18 method is selected.")
                    canny_low = st.slider(
                        "Low threshold",
                        1,
                        200,
                        DEFAULT_CANNY_LOW,
                        1,
                        disabled=(not image_ready) or (not is_canny),
                        help="Lower hysteresis bound. Edges below this value are rejected.",
                    )
                    canny_high_min = max(canny_low + 1, 2)
                    canny_high = st.slider(
                        "High threshold",
                        canny_high_min,
                        400,
                        max(DEFAULT_CANNY_HIGH, canny_high_min),
                        1,
                        disabled=(not image_ready) or (not is_canny),
                        help="Upper hysteresis bound. Edges above this value are always kept.",
                    )
                    blur_sigma = st.slider(
                        "Gaussian blur sigma",
                        0.0,
                        5.0,
                        DEFAULT_BLUR_SIGMA,
                        0.1,
                        disabled=(not image_ready) or (not is_canny),
                        help="Standard deviation of the Gaussian smoothing kernel applied before Canny.",
                    )
                    params.update(
                        canny_low=canny_low,
                        canny_high=canny_high,
                        blur_sigma=blur_sigma,
                    )

                with st.container(border=True):
                    st.markdown('<div class="param-title">Experimental edge threshold</div>', unsafe_allow_html=True)
                    if is_canny:
                        st.caption("Disabled when the classical method is selected.")
                    else:
                        st.info(
                            "This mode requires torch and torchvision only to extract the pretrained ResNet18 filters. "
                            "If they are unavailable, the pipeline automatically falls back to Canny."
                        )
                    deep_threshold = st.slider(
                        "RMS response threshold",
                        0.05,
                        0.95,
                        DEFAULT_DEEP_THRESHOLD,
                        0.01,
                        disabled=(not image_ready) or is_canny,
                        help="Lower values keep more responses; higher values keep fewer, sharper responses.",
                    )
                    params["deep_threshold"] = deep_threshold

        with tab_hough:
            h_left, h_right = st.columns(2, gap="large")
            with h_left:
                with st.container(border=True):
                    st.markdown('<div class="param-title">Accumulator</div>', unsafe_allow_html=True)
                    params["hough_threshold"] = st.slider(
                        "Accumulator threshold",
                        5,
                        300,
                        DEFAULT_HOUGH_THRESHOLD,
                        5,
                        disabled=not image_ready,
                        help="Minimum number of accumulator votes required to accept a line segment.",
                    )
                    params["hough_rho"] = st.slider(
                        "Rho resolution (px)",
                        0.5,
                        4.0,
                        DEFAULT_HOUGH_RHO,
                        0.5,
                        disabled=not image_ready,
                        help="Distance resolution of the Hough accumulator in pixels.",
                    )
                    params["hough_theta"] = st.slider(
                        "Theta resolution (degrees)",
                        0.25,
                        5.0,
                        DEFAULT_HOUGH_THETA,
                        0.25,
                        disabled=not image_ready,
                        help="Angular resolution of the Hough accumulator.",
                    )

            with h_right:
                with st.container(border=True):
                    st.markdown('<div class="param-title">Segment criteria</div>', unsafe_allow_html=True)
                    params["min_line_length"] = st.slider(
                        "Min segment length (px)",
                        5,
                        500,
                        DEFAULT_MIN_LINE_LENGTH,
                        5,
                        disabled=not image_ready,
                        help="Very short segments are usually unstable for VP estimation and are discarded.",
                    )
                    params["max_line_gap"] = st.slider(
                        "Max gap (px)",
                        0,
                        100,
                        DEFAULT_MAX_LINE_GAP,
                        1,
                        disabled=not image_ready,
                        help="Maximum gap between collinear edge pixels before they are split into different segments.",
                    )

        with tab_vp:
            v_left, v_right = st.columns(2, gap="large")
            with v_left:
                with st.container(border=True):
                    st.markdown('<div class="param-title">Perspective configuration</div>', unsafe_allow_html=True)
                    params["n_vps"] = st.selectbox(
                        "Number of vanishing points",
                        [1, 2, 3],
                        index=DEFAULT_N_VPS - 1,
                        key="n_vps_select",
                        disabled=not image_ready,
                        help=(
                            "1: one dominant depth direction.\n\n"
                            "2: two dominant horizontal directions, common in building-corner views.\n\n"
                            "3: adds a vertical direction, useful when the camera is tilted up or down."
                        ),
                    )

            with v_right:
                with st.container(border=True):
                    st.markdown('<div class="param-title">RANSAC</div>', unsafe_allow_html=True)
                    params["ransac_iters"] = st.slider(
                        "Iterations",
                        50,
                        2000,
                        DEFAULT_RANSAC_ITERS,
                        50,
                        disabled=not image_ready,
                        help="Number of random two-line hypotheses tested per cluster.",
                    )
                    params["ransac_threshold"] = st.slider(
                        "Inlier threshold (degrees)",
                        0.5,
                        15.0,
                        DEFAULT_RANSAC_THRESHOLD,
                        0.5,
                        disabled=not image_ready,
                        help="Maximum angular error for a segment to be considered consistent with a VP.",
                    )

        with tab_viz:
            with st.container(border=True):
                st.markdown('<div class="param-title">Drawing style</div>', unsafe_allow_html=True)
                params["line_width"] = st.slider(
                    "Line width",
                    0.3,
                    4.0,
                    DEFAULT_LINE_WIDTH,
                    0.1,
                    disabled=not image_ready,
                    help="Thickness of the overlaid line segments in the visualisations.",
                )

    return params


# ============================================================
# Geometric reading cards
# ============================================================


def render_reading_cards(reading: Dict[str, Any]) -> None:
    cards = [
        ("Perspective type", str(reading.get("perspective_type", "Undetermined"))),
        ("Camera position", str(reading.get("camera_position", "Unknown"))),
        ("Lens estimate", str(reading.get("focal_estimate", "Indeterminate"))),
        ("VPs detected", str(reading.get("n_vps", 0))),
    ]
    html_cards = "".join(
        f'<div class="reading-card"><div class="reading-card-label">{html.escape(label)}</div>'
        f'<div class="reading-card-value">{html.escape(value)}</div></div>'
        for label, value in cards
    )
    st.markdown(f'<div class="reading-grid">{html_cards}</div>', unsafe_allow_html=True)

    notes: List[str] = []
    notes.extend([str(n) for n in reading.get("horizon_notes", [])])
    notes.extend([str(n) for n in reading.get("vp_notes", [])])
    notes.extend([str(n) for n in reading.get("extra_notes", [])])

    if notes:
        note_html = "".join(f'<div class="note-card">{html.escape(note)}</div>' for note in notes)
        st.markdown(note_html, unsafe_allow_html=True)


# ============================================================
# Main app tab
# ============================================================


def render_app_tab() -> None:
    st.markdown(
        f'<div class="app-title">{html.escape(APP_TITLE)}</div>'
        '<div class="app-subtitle">Edge detection · Hough transform · Vanishing points · Projective geometry</div>',
        unsafe_allow_html=True,
    )

    input_col, output_col = st.columns([1.0, 1.35], gap="large")

    with input_col:
        with st.container(border=True):
            st.markdown("#### Input image")
            uploaded_bytes, uploaded_image, image_hash, upload_error, input_name, is_default = render_input_box()

            if uploaded_image is not None:
                _st_image_full_width(uploaded_image)
                if is_default:
                    st.markdown(
                        f'<div class="small-caption">{html.escape(DEFAULT_IMAGE_CAPTION)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="small-caption">Loaded image: {html.escape(input_name)}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                mode = st.session_state.get("input_source_mode", "Default image")
                if mode == "Default image":
                    st.info("Default image could not be loaded. Try uploading one.")
                elif mode == "Upload image":
                    st.info("Upload an image to continue.")
                else:
                    st.info("Capture a photo to continue.")

            if upload_error:
                st.error(f"Could not read image: {upload_error}")

            st.markdown("")
            _button(
                "▶ ANALYSE",
                type="primary",
                disabled=(uploaded_image is None or bool(st.session_state.run_in_progress)),
                on_click=_request_run,
            )

    output_box = output_col.container(border=True)

    params = render_parameters(image_ready=uploaded_image is not None)
    params_hash = _params_hash(params)

    result = st.session_state.get("result")
    if not isinstance(result, dict) or result.get("image_id") != image_hash:
        result = None

    with output_box:
        st.markdown("#### Output")
        status_placeholder = st.empty()
        progress_placeholder = st.empty()
        content_placeholder = st.container()

        if st.session_state.run_requested and uploaded_image is not None:
            progress_bar = progress_placeholder.progress(0)

            def _progress(label: str, pct: int) -> None:
                status_placeholder.info(f"{label} - {pct}%")
                progress_bar.progress(max(0, min(100, int(pct))))

            try:
                pipeline_result = run_pipeline(uploaded_image, params, step_callback=_progress)
                pipeline_result["image_id"] = image_hash
                pipeline_result["params"] = dict(params)
                pipeline_result["params_hash"] = params_hash
                st.session_state["result"] = pipeline_result
                st.session_state.last_run_status = "Done"
                st.session_state.run_in_progress = False
                st.session_state.run_requested = False
                progress_placeholder.empty()
                status_placeholder.success("Done - 100%")
                st.rerun()
            except Exception as exc:
                progress_placeholder.empty()
                status_placeholder.error(f"Pipeline failed: {exc}")
                st.session_state.run_in_progress = False
                st.session_state.run_requested = False
        elif st.session_state.run_requested and uploaded_image is None:
            status_placeholder.warning("Please select an image before running.")
            st.session_state.run_in_progress = False
            st.session_state.run_requested = False

        result = st.session_state.get("result")
        if not isinstance(result, dict) or result.get("image_id") != image_hash:
            result = None

        with content_placeholder:
            if result is None:
                st.info("Results will appear here after clicking Analyse.")
            else:
                if result.get("params_hash") != params_hash:
                    st.warning("Parameters changed. Click Analyse again to update the result.")

                current_stage = st.session_state.get("selected_stage", STAGES[-1])
                if current_stage not in STAGES:
                    current_stage = STAGES[-1]
                selected_stage = st.radio(
                    "Pipeline stage",
                    STAGES,
                    index=STAGES.index(current_stage),
                    horizontal=True,
                    key="stage_radio",
                    label_visibility="collapsed",
                )
                st.session_state["selected_stage"] = selected_stage

                # Colour legend for line families (shown for all stages that use colours)
                n_clusters_shown = int(result.get("n_clusters", DEFAULT_N_VPS))
                dot_items = []
                for ci in range(min(n_clusters_shown, len(CLUSTER_COLORS))):
                    r, g, b = CLUSTER_COLORS[ci]
                    dot_items.append(
                        f'<span style="display:inline-flex;align-items:center;gap:4px;margin-right:12px;">'
                        f'<svg width="10" height="10"><circle cx="5" cy="5" r="5" '
                        f'fill="rgb({r},{g},{b})"/></svg>'
                        f'<span style="font-size:0.80rem;opacity:0.82;">VP{ci+1} family</span>'
                        f'</span>'
                    )
                if dot_items:
                    st.markdown(
                        f'<div style="margin-bottom:0.4rem;">{"".join(dot_items)}</div>',
                        unsafe_allow_html=True,
                    )

                line_width = float(params.get("line_width", DEFAULT_LINE_WIDTH))
                stage_img = render_stage(selected_stage, result, line_width=line_width)
                _st_image_full_width(stage_img)

                edge_message = str(result.get("edge_message", ""))
                if edge_message:
                    st.info(edge_message)

                st.markdown("")
                render_reading_cards(result["reading"])


# ============================================================
# Entry point
# ============================================================


def main() -> None:
    configure_page()
    init_session_state()
    render_portfolio_links()

    app_tab, doc_fr_tab, doc_en_tab = st.tabs(["App", "Documentation FR", "Documentation EN"])
    with app_tab:
        render_app_tab()
    with doc_fr_tab:
        render_documentation_tab(DOC_FR_TITLES, DOC_FR, "doc_fr_title")
    with doc_en_tab:
        render_documentation_tab(DOC_EN_TITLES, DOC_EN, "doc_en_title")
