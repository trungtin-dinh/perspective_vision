from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from geometry import CLUSTER_COLORS, Segment


# ============================================================
# Helpers
# ============================================================


def _fig_to_pil(fig: plt.Figure, dpi: int = 120) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="none",
        edgecolor="none",
        transparent=True,
    )
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA").copy()


def _cluster_col(cluster_idx: int) -> Tuple[float, float, float]:
    r, g, b = CLUSTER_COLORS[cluster_idx % len(CLUSTER_COLORS)]
    return r / 255.0, g / 255.0, b / 255.0


def _base_fig(
    img_rgb: np.ndarray,
    *,
    alpha: float = 1.0,
    margin_x: float = 0.0,
    margin_y: float = 0.0,
    figw: float = 7.5,
) -> Tuple[plt.Figure, plt.Axes, int, int]:
    h, w = img_rgb.shape[:2]
    figh = max(2.0, figw * h / max(w, 1))
    fig, ax = plt.subplots(figsize=(figw, figh))
    fig.patch.set_alpha(0)
    ax.imshow(img_rgb, alpha=alpha, aspect="auto")
    ax.set_xlim(-margin_x, w + margin_x)
    ax.set_ylim(h + margin_y, -margin_y)
    ax.axis("off")
    return fig, ax, h, w


# ============================================================
# Stage 1 - Edges
# ============================================================


def draw_stage_edges(rgb: np.ndarray, edge_map: np.ndarray) -> Image.Image:
    """Show [grayscale input | edge map].  The colour original is already visible
    in the Input box, so repeating it here adds no information."""
    import cv2 as _cv2
    gray = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2GRAY)

    h, w = rgb.shape[:2]
    aspect = w / max(h, 1)
    fig_width = 10.0
    fig_height = max(2.5, (fig_width / 2.0) / max(aspect, 1e-6))
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(fig_width, fig_height))
    fig.patch.set_alpha(0)

    ax_left.imshow(gray, cmap="gray")
    ax_left.set_title("Grayscale input", color="white", fontsize=9, pad=4)
    ax_left.axis("off")

    ax_right.imshow(edge_map, cmap="magma")
    ax_right.set_title("Edge map", color="white", fontsize=9, pad=4)
    ax_right.axis("off")

    fig.tight_layout(pad=0.4)
    return _fig_to_pil(fig)


# ============================================================
# Stage 2 - Lines
# ============================================================


def draw_stage_lines(
    rgb: np.ndarray,
    segments: List[Segment],
    line_width: float = 1.0,
) -> Image.Image:
    fig, ax, _, _ = _base_fig(rgb)
    for x1, y1, x2, y2 in segments:
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=(1.0, 0.78, 0.1),
            linewidth=line_width,
            alpha=0.82,
            solid_capstyle="round",
        )
    ax.set_title(f"Detected segments - {len(segments)}", color="white", fontsize=9, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig)


# ============================================================
# Stage 3 - Clusters
# ============================================================


def draw_stage_clusters(
    rgb: np.ndarray,
    segments: List[Segment],
    labels: List[int],
    cluster_centers: List[float],
    n_clusters: int,
    line_width: float = 1.2,
) -> Image.Image:
    fig, ax, _, _ = _base_fig(rgb, alpha=0.65)
    legend_items: List[mpatches.Patch] = []

    for cluster_idx in range(n_clusters):
        color = _cluster_col(cluster_idx)
        cluster_segments = [seg for seg, label in zip(segments, labels) if label == cluster_idx]
        for x1, y1, x2, y2 in cluster_segments:
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=line_width, alpha=0.88)
        if cluster_segments and cluster_idx < len(cluster_centers):
            legend_items.append(
                mpatches.Patch(
                    color=color,
                    label=(
                        f"Cluster {cluster_idx + 1}: "
                        f"angle about {cluster_centers[cluster_idx]:.0f} deg "
                        f"({len(cluster_segments)} lines)"
                    ),
                )
            )

    if legend_items:
        ax.legend(
            handles=legend_items,
            loc="lower right",
            fontsize=7.5,
            framealpha=0.45,
            facecolor="black",
            labelcolor="white",
        )
    ax.set_title(f"Line clusters by orientation ({n_clusters} clusters)", color="white", fontsize=9, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig)


# ============================================================
# Stage 4 - Vanishing points + horizon
# ============================================================


def draw_stage_vps(
    rgb: np.ndarray,
    segments: List[Segment],
    labels: List[int],
    vp_results: List[Dict[str, Any]],
    horizon: Optional[Dict[str, Any]],
    n_clusters: int,
    line_width: float = 1.0,
) -> Image.Image:
    h, w = rgb.shape[:2]
    margin_x, margin_y = 0.15 * w, 0.15 * h
    fig, ax, _, _ = _base_fig(rgb, alpha=0.55, margin_x=margin_x, margin_y=margin_y)

    for seg, label in zip(segments, labels):
        cluster_idx = label if 0 <= label < n_clusters else 0
        x1, y1, x2, y2 = seg
        ax.plot([x1, x2], [y1, y2], color=_cluster_col(cluster_idx), linewidth=line_width, alpha=0.55)

    if horizon is not None:
        y_left = horizon["y_at_left"]
        y_right = horizon["y_at_right"]
        slope = (y_right - y_left) / max(w, 1)
        ax.plot(
            [-margin_x, w + margin_x],
            [y_left - slope * margin_x, y_right + slope * margin_x],
            "--",
            color="#FFD700",
            linewidth=1.7,
            alpha=0.90,
            label=f"Horizon {100.0 * horizon['y_fraction']:.0f}% from top",
            zorder=8,
        )

    vp_tags = ["VP1", "VP2", "VP3"]
    for idx, result in enumerate(vp_results):
        color = _cluster_col(int(result.get("cluster_idx", idx)))
        if result.get("vp_image") is None:
            continue
        px, py = result["vp_image"]
        ax.plot(
            px,
            py,
            "o",
            color=color,
            markersize=12,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=10,
        )
        ax.annotate(
            vp_tags[min(idx, 2)],
            (px, py),
            textcoords="offset points",
            xytext=(9, -8),
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.26", "facecolor": color, "alpha": 0.78},
            zorder=11,
        )

    # Combined legend: cluster colour families + horizon line (single call — two calls would overwrite each other)
    cluster_patches = [
        mpatches.Patch(color=_cluster_col(ci), label=f"VP{ci + 1} family")
        for ci in range(n_clusters)
        if ci < len(CLUSTER_COLORS)
    ]
    legend_handles = list(cluster_patches)
    if horizon is not None:
        from matplotlib.lines import Line2D
        legend_handles.append(
            Line2D([0], [0], color="#FFD700", linewidth=1.7, linestyle="--",
                   label=f"Horizon  {100.0 * horizon['y_fraction']:.0f}% from top")
        )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=7.5,
            framealpha=0.45,
            facecolor="black",
            labelcolor="white",
            title="Line families",
            title_fontsize=7,
        )

    ax.set_title("Vanishing points and horizon line", color="white", fontsize=9, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig)


# ============================================================
# Stage 5 - Full geometric reading
# ============================================================


def draw_stage_reading(
    rgb: np.ndarray,
    segments: List[Segment],
    labels: List[int],
    vp_results: List[Dict[str, Any]],
    horizon: Optional[Dict[str, Any]],
    reading: Dict[str, Any],
    n_clusters: int,
) -> Image.Image:
    """Annotated image only.  The text summary is rendered by render_reading_cards
    in the Streamlit layer below the image — no need to duplicate it inside the
    matplotlib figure."""
    h, w = rgb.shape[:2]
    margin_x, margin_y = 0.12 * w, 0.12 * h
    fig, ax, _, _ = _base_fig(rgb, alpha=0.60, margin_x=margin_x, margin_y=margin_y)

    # Coloured segments
    for seg, label in zip(segments, labels):
        cluster_idx = label if 0 <= label < n_clusters else 0
        x1, y1, x2, y2 = seg
        ax.plot([x1, x2], [y1, y2], color=_cluster_col(cluster_idx), linewidth=0.85, alpha=0.55)

    # Horizon
    if horizon is not None:
        y_left = horizon["y_at_left"]
        y_right = horizon["y_at_right"]
        slope = (y_right - y_left) / max(w, 1)
        ax.plot(
            [-margin_x, w + margin_x],
            [y_left - slope * margin_x, y_right + slope * margin_x],
            "--",
            color="#FFD700",
            linewidth=1.5,
            alpha=0.92,
            label=f"Horizon  {100.0 * horizon['y_fraction']:.0f}% from top",
            zorder=8,
        )

    # VP markers
    vp_tags = ["VP1", "VP2", "VP3"]
    for idx, result in enumerate(vp_results):
        color = _cluster_col(int(result.get("cluster_idx", idx)))
        if result.get("vp_image") is None:
            continue
        px, py = result["vp_image"]
        ax.plot(px, py, "*", color=color, markersize=14,
                markeredgecolor="white", markeredgewidth=1.0, zorder=10)
        ax.annotate(
            vp_tags[min(idx, 2)], (px, py),
            textcoords="offset points", xytext=(7, -7),
            color="white", fontsize=8, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": color, "alpha": 0.82},
            zorder=11,
        )

    # Cluster colour legend
    cluster_patches = [
        mpatches.Patch(color=_cluster_col(ci), label=f"VP{ci + 1} family")
        for ci in range(n_clusters)
        if ci < len(CLUSTER_COLORS)
    ]
    legend_handles = cluster_patches[:]
    if horizon is not None:
        from matplotlib.lines import Line2D
        legend_handles.append(
            Line2D([0], [0], color="#FFD700", linewidth=1.5, linestyle="--",
                   label=f"Horizon  {100.0 * horizon['y_fraction']:.0f}% from top")
        )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=7.5,
            framealpha=0.45,
            facecolor="black",
            labelcolor="white",
        )

    ax.set_title("Geometric reading — annotated scene", color="white", fontsize=9.5, pad=4)
    fig.tight_layout(pad=0.3)
    return _fig_to_pil(fig, dpi=110)


# ============================================================
# Dispatcher
# ============================================================


def render_stage(stage: str, result: Dict[str, Any], line_width: float = 1.0) -> Image.Image:
    from config import STAGES

    rgb = result["rgb"]
    edge = result["edge_map"]
    segments = result["segments"]
    labels = result["labels"]
    cluster_centers = result["cluster_centers"]
    n_clusters = result["n_clusters"]
    vp_results = result["vp_results"]
    horizon = result["horizon"]
    reading = result["reading"]

    if stage == STAGES[0]:
        return draw_stage_edges(rgb, edge)
    if stage == STAGES[1]:
        return draw_stage_lines(rgb, segments, line_width)
    if stage == STAGES[2]:
        return draw_stage_clusters(rgb, segments, labels, cluster_centers, n_clusters, line_width)
    if stage == STAGES[3]:
        return draw_stage_vps(rgb, segments, labels, vp_results, horizon, n_clusters, line_width)
    return draw_stage_reading(rgb, segments, labels, vp_results, horizon, reading, n_clusters)
