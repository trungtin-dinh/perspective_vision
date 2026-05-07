from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from geometry import CLUSTER_COLORS, Segment

matplotlib.use("Agg")

# ============================================================
# Internal helpers
# ============================================================

def _fig_to_pil(fig: plt.Figure, dpi: int = 120) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="none", edgecolor="none", transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


def _cluster_col(ci: int) -> Tuple[float, float, float]:
    r, g, b = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
    return r / 255.0, g / 255.0, b / 255.0


def _base_fig(
    img_rgb: np.ndarray,
    *,
    alpha:      float = 1.0,
    margin_x:   float = 0.0,
    margin_y:   float = 0.0,
    figw:       float = 7.5,
) -> Tuple[plt.Figure, plt.Axes, int, int]:
    h, w = img_rgb.shape[:2]
    figh = figw * h / max(w, 1)
    fig, ax = plt.subplots(figsize=(figw, figh))
    fig.patch.set_alpha(0)
    ax.imshow(img_rgb, alpha=alpha, aspect="auto")
    ax.set_xlim(-margin_x, w + margin_x)
    ax.set_ylim(h + margin_y, -margin_y)
    ax.axis("off")
    return fig, ax, h, w


# ============================================================
# Stage 1 – Edges
# ============================================================

def draw_stage_edges(rgb: np.ndarray, edge_map: np.ndarray) -> Image.Image:
    """Side-by-side: original image | edge map."""
    h, w   = rgb.shape[:2]
    aspect = w / max(h, 1)
    fw     = 10.0
    fh     = (fw / 2) / max(aspect, 1e-6)

    fig, (al, ar) = plt.subplots(1, 2, figsize=(fw, fh))
    fig.patch.set_alpha(0)

    al.imshow(rgb);                     al.set_title("Original (resized)", color="white", fontsize=9, pad=4);  al.axis("off")
    ar.imshow(edge_map, cmap="magma");  ar.set_title("Edge map",           color="white", fontsize=9, pad=4);  ar.axis("off")

    fig.tight_layout(pad=0.4)
    return _fig_to_pil(fig)


# ============================================================
# Stage 2 – Lines
# ============================================================

def draw_stage_lines(
    rgb:        np.ndarray,
    segments:   List[Segment],
    line_width: float = 1.0,
) -> Image.Image:
    """All detected line segments overlaid on the original image."""
    fig, ax, _, _ = _base_fig(rgb)

    for x1, y1, x2, y2 in segments:
        ax.plot([x1, x2], [y1, y2], color=(1.0, 0.78, 0.1),
                linewidth=line_width, alpha=0.82, solid_capstyle="round")

    ax.set_title(f"Detected segments — {len(segments)}", color="white", fontsize=9, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig)


# ============================================================
# Stage 3 – Clusters
# ============================================================

def draw_stage_clusters(
    rgb:             np.ndarray,
    segments:        List[Segment],
    labels:          List[int],
    cluster_centers: List[float],
    n_clusters:      int,
    line_width:      float = 1.2,
) -> Image.Image:
    """Segments coloured by orientation cluster with legend."""
    fig, ax, _, _ = _base_fig(rgb, alpha=0.65)

    patches: List[mpatches.Patch] = []
    for ci in range(n_clusters):
        col    = _cluster_col(ci)
        ci_seg = [s for s, l in zip(segments, labels) if l == ci]
        for x1, y1, x2, y2 in ci_seg:
            ax.plot([x1, x2], [y1, y2], color=col, linewidth=line_width, alpha=0.88)
        if ci_seg and ci < len(cluster_centers):
            patches.append(mpatches.Patch(
                color=col,
                label=f"Cluster {ci + 1}  θ ≈ {cluster_centers[ci]:.0f}°  ({len(ci_seg)} lines)",
            ))

    if patches:
        ax.legend(handles=patches, loc="lower right", fontsize=7.5,
                  framealpha=0.45, facecolor="black", labelcolor="white")

    ax.set_title(f"Line clusters by orientation ({n_clusters} clusters)",
                 color="white", fontsize=9, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig)


# ============================================================
# Stage 4 – Vanishing points + horizon
# ============================================================

def draw_stage_vps(
    rgb:        np.ndarray,
    segments:   List[Segment],
    labels:     List[int],
    vp_results: List[Dict[str, Any]],
    horizon:    Optional[Dict[str, Any]],
    n_clusters: int,
    line_width: float = 1.0,
) -> Image.Image:
    """Coloured segments, VP markers, and dashed horizon line.

    15% margin around the image lets nearby off-screen VPs remain visible.
    """
    h, w   = rgb.shape[:2]
    mx, my = 0.15 * w, 0.15 * h
    fig, ax, _, _ = _base_fig(rgb, alpha=0.55, margin_x=mx, margin_y=my)

    # Segments
    for seg, lab in zip(segments, labels):
        ci = lab if 0 <= lab < n_clusters else 0
        x1, y1, x2, y2 = seg
        ax.plot([x1, x2], [y1, y2], color=_cluster_col(ci),
                linewidth=line_width, alpha=0.55)

    # Horizon
    if horizon is not None:
        yl, yr  = horizon["y_at_left"], horizon["y_at_right"]
        slope   = (yr - yl) / max(w, 1)
        dx_ext  = mx
        ax.plot([-dx_ext, w + dx_ext],
                [yl - slope * dx_ext, yr + slope * dx_ext],
                "--", color="#FFD700", linewidth=1.7, alpha=0.90,
                label=f"Horizon  {100 * horizon['y_fraction']:.0f}% from top",
                zorder=8)

    # VP markers
    vp_tags = ["VP₁", "VP₂", "VP₃"]
    for i, r in enumerate(vp_results):
        ci  = r["cluster_idx"]
        col = _cluster_col(ci)
        if r["vp_image"] is not None:
            px, py = r["vp_image"]
            ax.plot(px, py, "o", color=col, markersize=12,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=10)
            ax.annotate(
                vp_tags[min(i, 2)], (px, py),
                textcoords="offset points", xytext=(9, -8),
                color="white", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.26", facecolor=col, alpha=0.78),
                zorder=11,
            )

    if horizon is not None:
        ax.legend(loc="upper right", fontsize=8,
                  framealpha=0.45, facecolor="black", labelcolor="white")

    ax.set_title("Vanishing points & horizon line", color="white", fontsize=9, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig)


# ============================================================
# Stage 5 – Full geometric reading
# ============================================================

def draw_stage_reading(
    rgb:        np.ndarray,
    segments:   List[Segment],
    labels:     List[int],
    vp_results: List[Dict[str, Any]],
    horizon:    Optional[Dict[str, Any]],
    reading:    Dict[str, Any],
    n_clusters: int,
) -> Image.Image:
    """Annotated image (left) + text summary panel (right)."""
    h, w  = rgb.shape[:2]
    fw    = 13.0
    fh    = max(5.2, fw * h / max(w * 2.05, 1))
    fig   = plt.figure(figsize=(fw, fh))
    fig.patch.set_alpha(0)

    mx, my = 0.12 * w, 0.12 * h

    # ── Left pane ────────────────────────────────────────────
    ax_img = fig.add_axes([0.01, 0.04, 0.52, 0.92])
    ax_img.imshow(rgb, alpha=0.62, aspect="auto")
    ax_img.set_xlim(-mx, w + mx);  ax_img.set_ylim(h + my, -my);  ax_img.axis("off")

    for seg, lab in zip(segments, labels):
        ci = lab if 0 <= lab < n_clusters else 0
        x1, y1, x2, y2 = seg
        ax_img.plot([x1, x2], [y1, y2], color=_cluster_col(ci), linewidth=0.85, alpha=0.55)

    if horizon is not None:
        yl, yr  = horizon["y_at_left"], horizon["y_at_right"]
        slope   = (yr - yl) / max(w, 1)
        ax_img.plot([-mx, w + mx],
                    [yl - slope * mx, yr + slope * mx],
                    "--", color="#FFD700", linewidth=1.5, alpha=0.92, zorder=8)

    vp_tags = ["VP₁", "VP₂", "VP₃"]
    for i, r in enumerate(vp_results):
        col = _cluster_col(r["cluster_idx"])
        if r["vp_image"] is not None:
            px, py = r["vp_image"]
            ax_img.plot(px, py, "*", color=col, markersize=14,
                        markeredgecolor="white", markeredgewidth=1.0, zorder=10)
            ax_img.annotate(vp_tags[min(i, 2)], (px, py),
                            textcoords="offset points", xytext=(7, -7),
                            color="white", fontsize=8, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.20", facecolor=col, alpha=0.82),
                            zorder=11)

    ax_img.set_title("Annotated scene", color="white", fontsize=9.5, pad=4)

    # ── Right pane ───────────────────────────────────────────
    ax_txt = fig.add_axes([0.56, 0.02, 0.42, 0.96])
    ax_txt.set_facecolor((0.07, 0.07, 0.09, 0.92))
    for sp in ax_txt.spines.values():
        sp.set_color("#333")
    ax_txt.set_xticks([]); ax_txt.set_yticks([])

    # (text, colour, font-size, weight)
    rows: List[Tuple[str, str, float, str]] = [
        ("▸ " + reading["perspective_type"], "#FFD700", 12.5, "bold"),
        ("",  "w",  5,   "normal"),
        ("Camera position",                  "#AAAAAA", 8.5, "bold"),
        ("  " + reading["camera_position"],  "white",   8.2, "normal"),
        ("",  "w",  5,   "normal"),
        ("Lens estimate",                    "#AAAAAA", 8.5, "bold"),
        ("  " + reading["focal_estimate"],   "white",   8.2, "normal"),
        ("",  "w",  5,   "normal"),
        ("Horizon",                          "#AAAAAA", 8.5, "bold"),
    ]
    for n in reading.get("horizon_notes", []):
        rows.append(("  " + n, "white", 7.9, "normal"))
    rows += [("", "w", 5, "normal"), ("Vanishing points", "#AAAAAA", 8.5, "bold")]
    for n in reading.get("vp_notes", []):
        rows.append(("  " + n, "white", 7.6, "normal"))
    for n in reading.get("extra_notes", []):
        rows.append(("  ⚠  " + n, "#FFD700", 7.9, "italic"))

    yp = 0.975
    for text, color, size, weight in rows:
        if not text.strip():
            yp -= 0.013
            continue
        ax_txt.text(0.04, yp, text, transform=ax_txt.transAxes,
                    color=color, fontsize=size, fontweight=weight, va="top")
        yp -= size * 0.011 + 0.010

    return _fig_to_pil(fig, dpi=110)


# ============================================================
# Dispatcher
# ============================================================

def render_stage(
    stage:      str,
    result:     Dict[str, Any],
    line_width: float = 1.0,
) -> Image.Image:
    """Route to the correct stage renderer given a STAGES label."""
    from config import STAGES

    rgb   = result["rgb"];             edge  = result["edge_map"]
    segs  = result["segments"];        labs  = result["labels"]
    cc    = result["cluster_centers"]; ncl   = result["n_clusters"]
    vps   = result["vp_results"];      hor   = result["horizon"]
    read  = result["reading"]

    if   stage == STAGES[0]: return draw_stage_edges(rgb, edge)
    elif stage == STAGES[1]: return draw_stage_lines(rgb, segs, line_width)
    elif stage == STAGES[2]: return draw_stage_clusters(rgb, segs, labs, cc, ncl, line_width)
    elif stage == STAGES[3]: return draw_stage_vps(rgb, segs, labs, vps, hor, ncl, line_width)
    else:                    return draw_stage_reading(rgb, segs, labs, vps, hor, read, ncl)
