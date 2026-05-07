from __future__ import annotations

import hashlib
import html
import io
import os
import re
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

from config import (
    APP_TITLE,
    DEFAULT_BLUR_SIGMA,
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    DEFAULT_DEEP_THRESHOLD,
    DEFAULT_HOUGH_THRESHOLD,
    DEFAULT_LINE_WIDTH,
    DEFAULT_MAX_LINE_GAP,
    DEFAULT_MAX_SIDE,
    DEFAULT_MIN_LINE_LENGTH,
    DEFAULT_N_VPS,
    DEFAULT_RANSAC_ITERS,
    DEFAULT_RANSAC_THRESHOLD,
    DEFAULT_IMAGE_CAPTION,
    DEFAULT_IMAGE_NAME,
    DEFAULT_IMAGE_URL,
    METHOD_CANNY,
    METHOD_DEEP,
    METHOD_OPTIONS,
    PORTFOLIO_LINKS,
    STAGES,
    SUPPORTED_IMAGE_TYPES,
)
from geometry import run_pipeline
from visualization import render_stage


# ============================================================
# Documentation loading
# ============================================================

def _load_doc(filename: str) -> str:
    base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    for p in [os.path.join(base, filename), os.path.join(os.getcwd(), filename)]:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                return fh.read()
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


DOC_FR        = _split_by_h2(_load_doc("documentation_fr.md"))
DOC_EN        = _split_by_h2(_load_doc("documentation_en.md"))
DOC_FR_TITLES = list(DOC_FR.keys())
DOC_EN_TITLES = list(DOC_EN.keys())


# ============================================================
# Page config & CSS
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
.block-container { padding-top: 2.4rem; padding-bottom: 2rem; }

/* ─ Portfolio links ─ */
.portfolio-links {
    display: flex; justify-content: flex-end; align-items: center;
    gap: 0.45rem; margin-bottom: 0.35rem;
}
.portfolio-link {
    display: inline-flex; align-items: center; gap: 0.35rem;
    padding: 0.24rem 0.44rem; border-radius: 999px;
    text-decoration: none !important;
    border: 1px solid rgba(128,128,128,0.25);
    color: inherit !important; font-size: 0.81rem;
}
.portfolio-link img { height: 1.05rem; width: 1.05rem; object-fit: contain; }

/* ─ Hero ─ */
.hero-title {
    font-size: 2.15rem; font-weight: 750;
    line-height: 1.06; margin-bottom: 0.22rem;
}
.hero-subtitle { opacity: 0.82; margin-bottom: 1.1rem; }

/* ─ Captions & labels ─ */
.small-caption { font-size: 0.88rem; opacity: 0.80; margin-top: 0.32rem; }
.section-label { font-weight: 700; margin-bottom: 0.42rem; }

/* ─ Metric grid ─ */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.42rem;
}
.metric-card {
    border: 1px solid rgba(128,128,128,0.22);
    border-radius: 0.62rem;
    padding: 0.48rem 0.58rem;
    background: rgba(128,128,128,0.05);
}
.metric-card b {
    display: block; font-size: 0.77rem;
    opacity: 0.74; margin-bottom: 0.10rem;
}

/* ─ Note card (VP / horizon notes) ─ */
.note-card {
    border: 1px solid rgba(128,128,128,0.18);
    border-radius: 0.55rem;
    padding: 0.38rem 0.55rem;
    background: rgba(128,128,128,0.04);
    font-size: 0.85rem;
    margin-bottom: 0.30rem;
}
</style>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# Session state
# ============================================================

def init_session_state() -> None:
    defaults: Dict[str, object] = {
        "result":          None,
        "run_requested":   False,
        "run_in_progress": False,
        "last_run_status": None,
        "selected_stage":  STAGES[-1],
        "doc_fr_title":    DOC_FR_TITLES[0] if DOC_FR_TITLES else "",
        "doc_en_title":    DOC_EN_TITLES[0] if DOC_EN_TITLES else "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _request_run() -> None:
    st.session_state.run_requested   = True
    st.session_state.run_in_progress = True
    st.session_state.last_run_status = None


# ============================================================
# Portfolio links
# ============================================================

def render_portfolio_links() -> None:
    parts: List[str] = []
    for item in PORTFOLIO_LINKS:
        show_label = item["platform"] in {"CV FR", "CV EN"}
        cls        = "portfolio-link with-label" if show_label else "portfolio-link icon-only"
        label_html = html.escape(item["label"]) if show_label else ""
        parts.append(
            f'<a class="{cls}" href="{html.escape(item["url"])}" target="_blank" '
            f'title="{html.escape(item["platform"])}">'
            f'<img src="{html.escape(item["icon_url"])}" '
            f'alt="{html.escape(item["platform"])}" />'
            f'{label_html}</a>'
        )
    st.markdown(
        f'<div class="portfolio-links">{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# Documentation tab
# ============================================================

def _set_doc_section(state_key: str, title: str) -> None:
    st.session_state[state_key] = title


def render_documentation_tab(
    titles:    List[str],
    sections:  Dict[str, str],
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
            try:
                st.button(
                    title,
                    key=f"{state_key}_{title}",
                    type="primary" if active else "secondary",
                    width="stretch",
                    on_click=_set_doc_section,
                    args=(state_key, title),
                )
            except TypeError:
                st.button(
                    title,
                    key=f"{state_key}_{title}",
                    type="primary" if active else "secondary",
                    use_container_width=True,
                    on_click=_set_doc_section,
                    args=(state_key, title),
                )
    with content_col:
        st.markdown(sections[st.session_state[state_key]])


# ============================================================
# Image helpers
# ============================================================

def _st_image_full_width(image: object, **kwargs: object) -> None:
    """Width-stretch fallback for older Streamlit versions."""
    try:
        st.image(image, width="stretch", **kwargs)
    except TypeError:
        st.image(image, use_container_width=True, **kwargs)


def _image_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


def _load_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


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
    uploaded_bytes: Optional[bytes]       = None
    uploaded_image: Optional[Image.Image] = None
    image_hash:     Optional[str]         = None
    error:          Optional[str]         = None
    name   = DEFAULT_IMAGE_NAME
    is_def = False

    source = st.radio(
        "Image source",
        ["Default image", "Upload image", "Camera"],
        horizontal=True,
        key="input_source_mode",
    )

    if source == "Default image":
        try:
            uploaded_bytes = _load_url(DEFAULT_IMAGE_URL)
            uploaded_image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
            image_hash     = _image_hash(uploaded_bytes)
            name, is_def   = DEFAULT_IMAGE_NAME, True
        except Exception as exc:
            error = str(exc)

    elif source == "Upload image":
        up = st.file_uploader(
            "Upload an image",
            type=SUPPORTED_IMAGE_TYPES,
            accept_multiple_files=False,
            key="file_uploader",
        )
        if up is not None:
            try:
                uploaded_bytes = up.getvalue()
                uploaded_image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                image_hash     = _image_hash(uploaded_bytes)
                name           = up.name
            except Exception as exc:
                error = str(exc)

    else:
        cap = st.camera_input("Take a picture", key="camera_input")
        if cap is not None:
            try:
                uploaded_bytes = cap.getvalue()
                uploaded_image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                image_hash     = _image_hash(uploaded_bytes)
                name           = cap.name or "camera.jpg"
            except Exception as exc:
                error = str(exc)

    return uploaded_bytes, uploaded_image, image_hash, error, name, is_def


# ============================================================
# Parameters expander
# ============================================================

def render_parameters(image_ready: bool) -> Dict[str, object]:
    """
    Render the ⚙ Parameters expander with four mini-tabs.

    Dynamic behaviour
    -----------------
    • Canny sliders are disabled when the Learned method is selected.
    • The deep-threshold slider is disabled when Classical is selected.
    • Hough / VP / Vis sliders are always enabled once an image is loaded.
    """
    params: Dict[str, object] = {}

    with st.expander("⚙ Parameters", expanded=False):

        tab_det, tab_hough, tab_vp, tab_viz = st.tabs(
            ["Detection", "Lines (Hough)", "Vanishing Points", "Visualisation"]
        )

        # ── Tab 1 · Detection ─────────────────────────────────────────
        with tab_det:
            d_left, d_right = st.columns(2, gap="large")

            with d_left:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Method</div>',
                        unsafe_allow_html=True,
                    )
                    method = st.selectbox(
                        "Edge detection method",
                        METHOD_OPTIONS,
                        index=0,
                        key="method_select",
                        help=(
                            "**Classical — Canny + Hough**\n"
                            "Gaussian blur → Canny gradient thresholding → "
                            "Probabilistic Hough Transform.\n\n"
                            "**Learned — ResNet18 filters + Hough**\n"
                            "64 × 7×7 ImageNet-pretrained filters from ResNet18 conv1 "
                            "are cross-correlated with the grayscale image; the RMS "
                            "response is normalised and thresholded.  "
                            "Requires torch + torchvision (~44 MB download on first use, "
                            "then cached locally)."
                        ),
                    )
                    params["method"] = method

                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Image scale</div>',
                        unsafe_allow_html=True,
                    )
                    max_side = st.slider(
                        "Max image side (px)",
                        128, 2048, DEFAULT_MAX_SIDE, 64,
                        disabled=not image_ready,
                        help="The image is downscaled so its longest side ≤ this value "
                             "before any processing.",
                    )
                    params["max_side"] = max_side

            with d_right:
                is_canny = (method == METHOD_CANNY)

                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Canny parameters</div>',
                        unsafe_allow_html=True,
                    )
                    if not is_canny:
                        st.markdown(
                            '<div class="small-caption">Disabled — using the Learned method.</div>',
                            unsafe_allow_html=True,
                        )
                    canny_low = st.slider(
                        "Low threshold",
                        1, 200, DEFAULT_CANNY_LOW, 1,
                        disabled=(not image_ready) or (not is_canny),
                        help="Hysteresis lower bound — edges below this are rejected.",
                    )
                    canny_high = st.slider(
                        "High threshold",
                        1, 400, DEFAULT_CANNY_HIGH, 1,
                        disabled=(not image_ready) or (not is_canny),
                        help="Hysteresis upper bound — edges above this are always kept.",
                    )
                    blur_sigma = st.slider(
                        "Gaussian blur σ",
                        0.0, 5.0, DEFAULT_BLUR_SIGMA, 0.1,
                        disabled=(not image_ready) or (not is_canny),
                        help="σ of the Gaussian kernel applied before Canny.",
                    )
                    params.update(
                        canny_low=canny_low, canny_high=canny_high, blur_sigma=blur_sigma
                    )

                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Learned edge threshold</div>',
                        unsafe_allow_html=True,
                    )
                    if is_canny:
                        st.markdown(
                            '<div class="small-caption">Disabled — using the Classical method.</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.info(
                            "First run downloads ~44 MB of ResNet18 weights from "
                            "PyTorch Hub. The weights are cached locally after "
                            "the first download (≈ 25 KB numpy file).",
                            icon="ℹ️",
                        )
                    deep_thr = st.slider(
                        "RMS response threshold",
                        0.05, 0.95, DEFAULT_DEEP_THRESHOLD, 0.01,
                        disabled=(not image_ready) or is_canny,
                        help="Normalised threshold for binarising the deep edge map. "
                             "Lower → more edges, higher → fewer, sharper edges.",
                    )
                    params["deep_threshold"] = deep_thr

        # ── Tab 2 · Lines (Hough) ──────────────────────────────────────
        with tab_hough:
            h_left, h_right = st.columns(2, gap="large")

            with h_left:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Accumulator</div>',
                        unsafe_allow_html=True,
                    )
                    hough_thr = st.slider(
                        "Accumulator threshold",
                        5, 300, DEFAULT_HOUGH_THRESHOLD, 5,
                        disabled=not image_ready,
                        help="Minimum number of Hough accumulator votes to accept a segment.",
                    )
                    hough_rho = st.slider(
                        "ρ resolution (px)",
                        0.5, 4.0, 1.0, 0.5,
                        disabled=not image_ready,
                        help="Distance resolution of the Hough accumulator (pixels).",
                    )
                    hough_theta = st.slider(
                        "θ resolution (°)",
                        0.25, 5.0, 1.0, 0.25,
                        disabled=not image_ready,
                        help="Angular resolution of the Hough accumulator (degrees).",
                    )
                    params.update(
                        hough_threshold=hough_thr,
                        hough_rho=hough_rho,
                        hough_theta=hough_theta,
                    )

            with h_right:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Segment criteria</div>',
                        unsafe_allow_html=True,
                    )
                    min_length = st.slider(
                        "Min segment length (px)",
                        5, 500, DEFAULT_MIN_LINE_LENGTH, 5,
                        disabled=not image_ready,
                        help="Minimum number of collinear edge pixels to form a segment.",
                    )
                    max_gap = st.slider(
                        "Max gap (px)",
                        0, 100, DEFAULT_MAX_LINE_GAP, 1,
                        disabled=not image_ready,
                        help="Maximum gap between collinear pixels to merge into one segment.",
                    )
                    params.update(min_line_length=min_length, max_line_gap=max_gap)

        # ── Tab 3 · Vanishing Points ───────────────────────────────────
        with tab_vp:
            v_left, v_right = st.columns(2, gap="large")

            with v_left:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">Perspective configuration</div>',
                        unsafe_allow_html=True,
                    )
                    n_vps = st.selectbox(
                        "Number of vanishing points",
                        [1, 2, 3],
                        index=DEFAULT_N_VPS - 1,
                        key="n_vps_select",
                        disabled=not image_ready,
                        help=(
                            "**1** → 1-point perspective (depth lines converge to one central VP).\n\n"
                            "**2** → 2-point perspective (building corner / oblique view) — "
                            "two horizontal VPs, vertical lines remain parallel.\n\n"
                            "**3** → 3-point perspective (camera tilted up or down) — "
                            "adds a zenith or nadir VP."
                        ),
                    )
                    params["n_vps"] = n_vps

            with v_right:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-label">RANSAC</div>',
                        unsafe_allow_html=True,
                    )
                    ransac_iters = st.slider(
                        "Iterations",
                        50, 2000, DEFAULT_RANSAC_ITERS, 50,
                        disabled=not image_ready,
                        help="Number of RANSAC sample-and-score iterations per cluster.",
                    )
                    ransac_thr = st.slider(
                        "Inlier threshold (°)",
                        0.5, 15.0, DEFAULT_RANSAC_THRESHOLD, 0.5,
                        disabled=not image_ready,
                        help="Max angular distance (degrees) for a segment to count as "
                             "a VP inlier. Larger values are more permissive.",
                    )
                    params.update(
                        ransac_iters=ransac_iters,
                        ransac_threshold=ransac_thr,
                    )

        # ── Tab 4 · Visualisation ──────────────────────────────────────
        with tab_viz:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-label">Drawing style</div>',
                    unsafe_allow_html=True,
                )
                line_width = st.slider(
                    "Line width",
                    0.3, 4.0, DEFAULT_LINE_WIDTH, 0.1,
                    help="Thickness of line segments in the visualisation.",
                )
                params["line_width"] = line_width

    return params


# ============================================================
# Geometric reading cards
# ============================================================

def render_reading_cards(reading: Dict[str, object]) -> None:
    st.markdown(
        '<div class="metric-grid">'
        f'<div class="metric-card"><b>Perspective type</b>'
        f'{html.escape(str(reading["perspective_type"]))}</div>'
        f'<div class="metric-card"><b>Camera position</b>'
        f'{html.escape(str(reading["camera_position"]))}</div>'
        f'<div class="metric-card"><b>Lens estimate</b>'
        f'{html.escape(str(reading["focal_estimate"]))}</div>'
        f'<div class="metric-card"><b>VPs detected</b>'
        f'{int(reading["n_vps"])}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    all_notes: List[str] = (
        reading.get("horizon_notes", [])        # type: ignore[assignment]
        + reading.get("vp_notes", [])
        + reading.get("extra_notes", [])
    )
    if all_notes:
        st.markdown("")
        notes_html = "".join(
            f'<div class="note-card">{html.escape(n)}</div>'
            for n in all_notes
        )
        st.markdown(notes_html, unsafe_allow_html=True)


# ============================================================
# Main app tab
# ============================================================

def render_app_tab() -> None:
    st.markdown(
        f'<div class="hero-title">{html.escape(APP_TITLE)}</div>'
        "<div class=\"hero-subtitle\">"
        "Edge detection &nbsp;·&nbsp; Hough transform &nbsp;·&nbsp; "
        "Vanishing points &nbsp;·&nbsp; Projective geometry"
        "</div>",
        unsafe_allow_html=True,
    )

    # ─ Row 1: two columns ────────────────────────────────────────────
    input_col, output_col = st.columns([1.0, 1.35], gap="large")

    # ── Input box ────────────────────────────────────────────────────
    with input_col:
        with st.container(border=True):
            st.markdown("#### Input image")

            (uploaded_bytes,
             uploaded_image,
             image_hash,
             upload_error,
             input_name,
             is_default) = render_input_box()

            if uploaded_image is not None:
                _st_image_full_width(uploaded_image)
                if is_default:
                    st.markdown(
                        f'<div class="small-caption">{html.escape(DEFAULT_IMAGE_CAPTION)}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                mode = st.session_state.get("input_source_mode", "Default image")
                if   mode == "Default image": st.info("Default image could not be loaded. Try uploading one.")
                elif mode == "Upload image":  st.info("Upload an image to continue.")
                else:                         st.info("Capture a photo to continue.")
                if upload_error:
                    st.error(f"Could not read image: {upload_error}")

            st.markdown("")
            try:
                st.button(
                    "▶ ANALYSE",
                    type="primary",
                    width="stretch",
                    disabled=(uploaded_image is None or st.session_state.run_in_progress),
                    on_click=_request_run,
                )
            except TypeError:
                st.button(
                    "▶ ANALYSE",
                    type="primary",
                    use_container_width=True,
                    disabled=(uploaded_image is None or st.session_state.run_in_progress),
                    on_click=_request_run,
                )

    # Invalidate cached result when a different image is loaded
    result = st.session_state.get("result")
    if (image_hash is None
            or not isinstance(result, dict)
            or result.get("image_id") != image_hash):
        result = None

    # ── Output box ───────────────────────────────────────────────────
    with output_col:
        with st.container(border=True):
            st.markdown("#### Output")

            # Placeholders for progress (must be defined before the run logic)
            status_placeholder  = st.empty()
            prog_placeholder    = st.empty()

            if st.session_state.last_run_status == "Done":
                status_placeholder.success("Done — 100%")

            if result is None:
                st.info(
                    "Results will appear here after clicking **▶ ANALYSE**."
                )
            else:
                # Stage selector
                cur_stage = st.session_state.get("selected_stage", STAGES[-1])
                if cur_stage not in STAGES:
                    cur_stage = STAGES[-1]

                selected_stage = st.radio(
                    "Pipeline stage",
                    STAGES,
                    index=STAGES.index(cur_stage),
                    horizontal=True,
                    key="stage_radio",
                    label_visibility="collapsed",
                )
                st.session_state["selected_stage"] = selected_stage

                # Visualisation
                lw        = float(result.get("params", {}).get("line_width", 1.0))
                stage_img = render_stage(selected_stage, result, line_width=lw)
                _st_image_full_width(stage_img)

                # Edge method note
                edge_msg = result.get("edge_message", "")
                if edge_msg:
                    st.markdown(
                        f'<div class="small-caption">{html.escape(edge_msg)}</div>',
                        unsafe_allow_html=True,
                    )

                # Geometric reading cards (always visible)
                st.markdown("")
                render_reading_cards(result["reading"])

    # ─ Row 2: Parameters ─────────────────────────────────────────────
    # NOTE: params is rendered after the output column, so line_width
    # falls back to the value stored in result["params"] on first render,
    # then the user can change it and re-run to see it applied.
    params = render_parameters(image_ready=uploaded_image is not None)

    # ─ Run logic ────────────────────────────────────────────────────
    if st.session_state.run_requested and uploaded_image is not None:
        prog_bar = prog_placeholder.progress(0)

        def _prog(label: str, pct: int) -> None:
            try:
                status_placeholder.info(f"{label} — {pct}%")
                prog_bar.progress(pct)
            except Exception:
                pass

        try:
            pipeline_result = run_pipeline(
                uploaded_image,
                params,
                step_callback=_prog,
            )
            pipeline_result["image_id"] = image_hash
            pipeline_result["params"]   = dict(params)   # snapshot

            st.session_state["result"]          = pipeline_result
            st.session_state.last_run_status    = "Done"
            st.session_state.run_in_progress    = False
            st.session_state.run_requested      = False

            prog_placeholder.empty()
            status_placeholder.success("Done — 100%")
            st.rerun()

        except Exception as exc:
            prog_placeholder.empty()
            status_placeholder.error(f"Pipeline failed: {exc}")
            st.session_state.run_in_progress = False
            st.session_state.run_requested   = False

    elif st.session_state.run_requested and uploaded_image is None:
        status_placeholder.warning("Please select an image before running.")
        st.session_state.run_in_progress = False
        st.session_state.run_requested   = False


# ============================================================
# Entry point
# ============================================================

def main() -> None:
    configure_page()
    init_session_state()
    render_portfolio_links()

    app_tab, doc_fr_tab, doc_en_tab = st.tabs(
        ["App", "Documentation FR", "Documentation EN"]
    )
    with app_tab:
        render_app_tab()
    with doc_fr_tab:
        render_documentation_tab(DOC_FR_TITLES, DOC_FR, "doc_fr_title")
    with doc_en_tab:
        render_documentation_tab(DOC_EN_TITLES, DOC_EN, "doc_en_title")
