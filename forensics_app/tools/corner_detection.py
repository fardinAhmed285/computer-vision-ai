"""Corner detection using FAST and Harris methods (Set 5.1).

This module implements:
  - FAST corner detection using skimage.feature.corner_fast.
  - Harris corner detection using skimage.feature.corner_harris.
  - Peak detection with configurable thresholds via skimage.feature.corner_peaks.
  - Visualization: detected corners are plotted as colored dots on the grayscale image.
"""

from __future__ import annotations

import io
import tkinter as tk
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Off-screen backend so plots don't pop up windows
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import skimage.color as color
import skimage.feature as feature

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .dialogs import ask_choice, ask_float, ask_int, show_error


# ── Image Conversion Helper ────────────────────────────────────────────────

def _to_grayscale_float(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert any image to a 2D float64 grayscale array in [0.0, 1.0].

    Steps:
      1. If the input is a PIL Image, convert it to an RGB numpy array first.
      2. If the array is 3D (color), use skimage's rgb2gray to get a 2D array.
      3. If the array is uint8, scale values from 0–255 to 0.0–1.0.
    """
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = image

    # Convert color images (3D) to grayscale (2D)
    if arr.ndim == 3:
        return color.rgb2gray(arr)

    # Scale integer images to float
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0

    return arr.astype(np.float64)


# ── FAST Corner Detection ───────────────────────────────────────────────────

def detect_fast_corners(
    image: Image.Image | np.ndarray,
    n: int = 12,
    threshold: float = 0.15,
    min_distance: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect corners using the FAST algorithm.

    How FAST corner detection works (plain English):
      1. For each pixel, look at a circle of 16 surrounding pixels.
      2. If at least `n` contiguous pixels on that circle are ALL brighter
         (or ALL darker) than the center pixel + threshold, it's a corner.
      3. corner_peaks then suppresses nearby detections so we don't get
         clusters of points too close together (controlled by min_distance).

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Input image (RGB or grayscale).
    n : int
        Number of contiguous pixels on the circle that must be brighter/darker.
        Must be 9, 10, 11, or 12 (FAST variants). Default is 12.
    threshold : float
        Intensity difference threshold for corner detection.
        Higher value = fewer but stronger corners. Default is 0.15.
    min_distance : int
        Minimum pixel distance between detected corner peaks. Default is 10.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (corner_response_map, corner_coordinates)
        - corner_response_map: 2D boolean array (True where corners are detected).
        - corner_coordinates: Nx2 array of (row, col) corner positions.
    """
    # Step 1: Convert input image to grayscale float
    gray = _to_grayscale_float(image)

    # Step 2: Run FAST corner detection — returns a boolean response map
    corner_response = feature.corner_fast(gray, n=n, threshold=threshold)

    # Step 3: Find peaks (local maxima) in the response map
    # min_distance controls how far apart detected corners must be
    corners = feature.corner_peaks(
        corner_response,
        min_distance=min_distance,
    )

    return corner_response, corners


# ── Harris Corner Detection ─────────────────────────────────────────────────

def detect_harris_corners(
    image: Image.Image | np.ndarray,
    k: float = 0.05,
    sigma: float = 1.0,
    min_distance: int = 10,
    threshold_rel: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect corners using the Harris corner detector.

    How Harris corner detection works (plain English):
      1. Compute the image gradients (edges) in x and y directions.
      2. For each pixel, build a small "structure matrix" from these gradients
         in a local neighborhood (controlled by sigma).
      3. Compute a "corner response" score from the eigenvalues of that matrix.
         High response = likely a corner (edges in two directions).
      4. The `k` parameter tunes sensitivity (typically 0.04–0.06).
      5. corner_peaks then picks the strongest responses with minimum spacing.

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Input image (RGB or grayscale).
    k : float
        Harris detector sensitivity parameter. Typical range: 0.04–0.15.
        Smaller k detects more corners. Default is 0.05.
    sigma : float
        Standard deviation of Gaussian smoothing applied before gradient
        computation. Larger sigma = smoother, fewer corners. Default is 1.0.
    min_distance : int
        Minimum pixel distance between detected corner peaks. Default is 10.
    threshold_rel : float
        Minimum corner response relative to the maximum response (0.0–1.0).
        Corners with response < threshold_rel * max_response are discarded.
        Default is 0.02.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (corner_response_map, corner_coordinates)
        - corner_response_map: 2D float array of Harris response values.
        - corner_coordinates: Nx2 array of (row, col) corner positions.
    """
    # Step 1: Convert to grayscale float
    gray = _to_grayscale_float(image)

    # Step 2: Compute Harris corner response for every pixel
    corner_response = feature.corner_harris(gray, k=k, sigma=sigma)

    # Step 3: Find peaks in the response map
    # threshold_rel filters out weak corners relative to the strongest one
    corners = feature.corner_peaks(
        corner_response,
        min_distance=min_distance,
        threshold_rel=threshold_rel,
    )

    return corner_response, corners


# ── Visualization ───────────────────────────────────────────────────────────

def visualize_corners(
    image: Image.Image | np.ndarray,
    corners: np.ndarray,
    title: str = "Detected Corners",
    marker_color: str = "red",
    marker_size: int = 40,
) -> Image.Image:
    """Overlay detected corner points on the grayscale image.

    Creates a matplotlib figure showing the grayscale image with colored dots
    at each detected corner location, then converts it to a PIL Image.

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Original image to use as background.
    corners : np.ndarray
        Nx2 array of (row, col) corner coordinates.
    title : str
        Title displayed above the plot. Default is "Detected Corners".
    marker_color : str
        Color of the corner markers (e.g., "red", "cyan"). Default is "red".
    marker_size : int
        Size of each corner marker dot. Default is 40.

    Returns
    -------
    PIL.Image.Image
        RGB image with corners overlaid.
    """
    gray = _to_grayscale_float(image)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)

    # Show the grayscale image as background
    ax.imshow(gray, cmap="gray")

    # Plot each detected corner as a colored dot
    # corners[:, 0] = row (y-axis), corners[:, 1] = col (x-axis)
    if len(corners) > 0:
        ax.scatter(
            corners[:, 1],  # x = column
            corners[:, 0],  # y = row
            s=marker_size,
            c=marker_color,
            marker="o",
            linewidths=0.5,
            edgecolors="white",
            label=f"{len(corners)} corners",
        )
        ax.legend(loc="upper right", fontsize=9)

    ax.set_title(f"{title} ({len(corners)} points)", fontsize=12)

    fig.tight_layout()

    # Convert the matplotlib figure to a PIL Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def visualize_corners_comparison(
    image: Image.Image | np.ndarray,
    fast_corners: np.ndarray,
    harris_corners: np.ndarray,
) -> Image.Image:
    """Render a 2-panel comparison: FAST corners vs Harris corners.

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Original image.
    fast_corners : np.ndarray
        Nx2 array of FAST corner (row, col) coordinates.
    harris_corners : np.ndarray
        Nx2 array of Harris corner (row, col) coordinates.

    Returns
    -------
    PIL.Image.Image
        Side-by-side comparison figure as an RGB PIL Image.
    """
    gray = _to_grayscale_float(image)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)

    # Left panel: FAST corners (cyan dots)
    axes[0].imshow(gray, cmap="gray")
    if len(fast_corners) > 0:
        axes[0].scatter(
            fast_corners[:, 1], fast_corners[:, 0],
            s=30, c="cyan", marker="o", linewidths=0.5, edgecolors="blue",
        )
    axes[0].set_title(f"FAST corners ({len(fast_corners)} points)", fontsize=12)

    # Right panel: Harris corners (red dots)
    axes[1].imshow(gray, cmap="gray")
    if len(harris_corners) > 0:
        axes[1].scatter(
            harris_corners[:, 1], harris_corners[:, 0],
            s=30, c="red", marker="o", linewidths=0.5, edgecolors="yellow",
        )
    axes[1].set_title(f"Harris corners ({len(harris_corners)} points)", fontsize=12)

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ── Tool Class ──────────────────────────────────────────────────────────────

class CornerDetectionTool(ForensicsTool):
    """Set 5.1: Corner detection using FAST and Harris methods."""

    tool_id = "corner_detection"
    title = "Corner detection (FAST & Harris)"
    category = "Set 5: Descriptors & Matching"
    description = "Detect corners using FAST and Harris algorithms with configurable thresholds."

    def run(self, parent: tk.Misc | None, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        # 1. Ask which corner detection method to use
        method = ask_choice(
            parent,
            "Corner Detection Method",
            "Choose corner detection algorithm:",
            [
                ("both", "Both FAST & Harris (side-by-side comparison)"),
                ("fast", "FAST corner detection only"),
                ("harris", "Harris corner detection only"),
            ],
            initial="both",
        )
        if method is None:
            return None

        # 2. Ask for minimum distance between corners
        min_distance = ask_int(
            parent,
            "Corner Min Distance",
            "Minimum distance between detected corners (pixels):",
            initial=10,
            min_val=1,
            max_val=100,
        )
        if min_distance is None:
            return None

        # ── Run detection based on chosen method ──

        if method == "fast" or method == "both":
            # FAST parameters
            fast_threshold = 0.15  # Default FAST threshold
            if method == "fast":
                fast_threshold_val = ask_float(
                    parent,
                    "FAST Threshold",
                    "FAST intensity threshold (0.01 to 1.0):",
                    initial=0.15,
                    min_val=0.01,
                    max_val=1.0,
                )
                if fast_threshold_val is None:
                    return None
                fast_threshold = fast_threshold_val

            try:
                _, fast_corners = detect_fast_corners(
                    document.current,
                    n=12,
                    threshold=fast_threshold,
                    min_distance=min_distance,
                )
            except Exception as err:
                if parent is not None:
                    show_error(parent, "FAST Error", str(err))
                return None

        if method == "harris" or method == "both":
            # Harris parameters
            harris_k = 0.05  # Default Harris k
            if method == "harris":
                harris_k_val = ask_float(
                    parent,
                    "Harris k Parameter",
                    "Harris sensitivity (k), typical range 0.04–0.15:",
                    initial=0.05,
                    min_val=0.01,
                    max_val=0.5,
                )
                if harris_k_val is None:
                    return None
                harris_k = harris_k_val

            try:
                _, harris_corners = detect_harris_corners(
                    document.current,
                    k=harris_k,
                    min_distance=min_distance,
                )
            except Exception as err:
                if parent is not None:
                    show_error(parent, "Harris Error", str(err))
                return None

        # ── Generate visualization ──

        if method == "both":
            output_image = visualize_corners_comparison(
                document.current, fast_corners, harris_corners,
            )
            details: dict[str, Any] = {
                "Operation": "Corner Detection (FAST & Harris)",
                "FAST corners detected": len(fast_corners),
                "Harris corners detected": len(harris_corners),
                "Min distance": min_distance,
            }
            message = (
                f"FAST: {len(fast_corners)} corners, "
                f"Harris: {len(harris_corners)} corners detected."
            )

        elif method == "fast":
            output_image = visualize_corners(
                document.current, fast_corners,
                title="FAST Corners", marker_color="cyan",
            )
            details = {
                "Operation": "FAST Corner Detection",
                "Corners detected": len(fast_corners),
                "FAST threshold": f"{fast_threshold:.3f}",
                "Min distance": min_distance,
            }
            message = f"FAST detected {len(fast_corners)} corners."

        else:  # harris
            output_image = visualize_corners(
                document.current, harris_corners,
                title="Harris Corners", marker_color="red",
            )
            details = {
                "Operation": "Harris Corner Detection",
                "Corners detected": len(harris_corners),
                "Harris k": f"{harris_k:.4f}",
                "Min distance": min_distance,
            }
            message = f"Harris detected {len(harris_corners)} corners."

        return ToolResult(
            image=output_image, message=message, details=details
        )
