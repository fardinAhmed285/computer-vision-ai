"""Descriptor extraction (ORB & SIFT) and matching (Set 5.2 & 5.3).

This module implements:
  - Set 5.2: ORB and SIFT keypoint detection and descriptor extraction
    using skimage.feature.ORB and skimage.feature.SIFT.
  - Set 5.3: Descriptor matching between two images using
    skimage.feature.match_descriptors, with configurable cross_check,
    max_ratio, and distance metric.
  - Visualization for keypoints and matched keypoints between two images.
"""

from __future__ import annotations

import io
import tkinter as tk
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Off-screen backend for rendering plots
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import skimage.color as color
import skimage.feature as feature

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .dialogs import ask_choice, ask_float, ask_image_file, ask_int, show_error


# ── Image Conversion Helper ────────────────────────────────────────────────

def _to_grayscale_float(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert any image to a 2D float64 grayscale array in [0.0, 1.0].

    This is needed because ORB and SIFT in skimage expect a 2D float array.
    """
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = image

    if arr.ndim == 3:
        return color.rgb2gray(arr)

    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0

    return arr.astype(np.float64)


# ── ORB Feature Extraction ─────────────────────────────────────────────────

def extract_orb(
    image: Image.Image | np.ndarray,
    n_keypoints: int = 500,
    fast_n: int = 9,
    fast_threshold: float = 0.08,
    harris_k: float = 0.04,
    n_scales: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ORB keypoints and descriptors from an image.

    How ORB works (plain English):
      1. Detect keypoints using FAST corner detection (quick and efficient).
      2. Score each keypoint with Harris corner response to pick the best ones.
      3. Compute orientation for each keypoint so descriptors are rotation-
         invariant.
      4. Extract binary descriptors (BRIEF-like) around each keypoint.
         Binary descriptors are compact (each descriptor is a bit string).

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Input image.
    n_keypoints : int
        Maximum number of keypoints to detect. Default is 500.
    fast_n : int
        FAST detector arc size (9, 10, 11, or 12). Default is 9.
    fast_threshold : float
        FAST intensity threshold. Default is 0.08.
    harris_k : float
        Harris corner detector sensitivity parameter. Default is 0.04.
    n_scales : int
        Number of image scales (pyramid levels) to search. Default is 8.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (keypoints, descriptors)
        - keypoints: Nx2 array of (row, col) keypoint positions.
        - descriptors: NxD binary descriptor array (dtype bool).
    """
    # Step 1: Convert to grayscale float (ORB requires 2D float input)
    gray = _to_grayscale_float(image)

    # Step 2: Create the ORB detector with configurable parameters
    orb = feature.ORB(
        n_keypoints=n_keypoints,
        fast_n=fast_n,
        fast_threshold=fast_threshold,
        harris_k=harris_k,
        n_scales=n_scales,
    )

    # Step 3: Detect keypoints and extract descriptors in one call
    orb.detect_and_extract(gray)

    # Step 4: Retrieve the results
    # keypoints = Nx2 array of (row, col) coordinates
    # descriptors = NxD array of binary descriptors (bool values)
    keypoints = orb.keypoints
    descriptors = orb.descriptors

    return keypoints, descriptors


# ── SIFT Feature Extraction ────────────────────────────────────────────────

def extract_sift(
    image: Image.Image | np.ndarray,
    n_octaves: int = 8,
    n_scales: int = 3,
    sigma_min: float = 1.6,
    c_dog: float = 0.013333,
    c_edge: float = 10,
    n_bins: int = 36,
    n_hist: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract SIFT keypoints and descriptors from an image.

    How SIFT works (plain English):
      1. Build a "scale space" — a pyramid of progressively blurred images.
         Each level (octave) is half the resolution of the previous one.
      2. Compute Difference-of-Gaussian (DoG) between adjacent blur levels
         to find "blob-like" features at various scales.
      3. Locate keypoints at extrema (peaks/valleys) in the DoG images.
      4. Assign an orientation to each keypoint based on local gradient
         directions, making the descriptor rotation-invariant.
      5. Compute a 128-dimensional float descriptor for each keypoint
         based on gradient histograms in the neighborhood.

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Input image.
    n_octaves : int
        Number of octaves (scale-space levels). Default is 8.
    n_scales : int
        Number of scales per octave. Default is 3.
    sigma_min : float
        Smallest blur sigma at the base of the scale space. Default is 1.6.
    c_dog : float
        Threshold on DoG response for keypoint acceptance. Default is 0.013333.
    c_edge : float
        Ratio threshold for eliminating edge-like responses. Default is 10.
    n_bins : int
        Number of bins for orientation histogram. Default is 36.
    n_hist : int
        Number of spatial histogram bins per direction in descriptor. Default is 4.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (keypoints, descriptors)
        - keypoints: Nx2 array of (row, col) keypoint positions.
        - descriptors: Nx128 float descriptor array.
    """
    # Step 1: Convert to grayscale float (SIFT requires 2D float input)
    gray = _to_grayscale_float(image)

    # Step 2: Create the SIFT detector with configurable parameters
    sift = feature.SIFT(
        n_octaves=n_octaves,
        n_scales=n_scales,
        sigma_min=sigma_min,
        c_dog=c_dog,
        c_edge=c_edge,
        n_bins=n_bins,
        n_hist=n_hist,
    )

    # Step 3: Detect keypoints and extract descriptors in one call
    sift.detect_and_extract(gray)

    # Step 4: Retrieve the results
    # keypoints = Nx2 array of (row, col) coordinates
    # descriptors = Nx128 float array
    keypoints = sift.keypoints
    descriptors = sift.descriptors

    return keypoints, descriptors


# ── Descriptor Matching ─────────────────────────────────────────────────────

def match_descriptors_between(
    descriptors1: np.ndarray,
    descriptors2: np.ndarray,
    metric: str = "hamming",
    cross_check: bool = True,
    max_ratio: float = 1.0,
) -> np.ndarray:
    """Match descriptors from two images using skimage.feature.match_descriptors.

    How descriptor matching works (plain English):
      1. For each descriptor in image 1, find the closest descriptor in image 2
         using the chosen distance metric (Hamming for binary, Euclidean for float).
      2. If cross_check is True, a match is only kept when both descriptors
         agree they are each other's best match (reduces false matches).
      3. If max_ratio < 1.0, Lowe's ratio test is applied: a match is only kept
         if (distance to best match) / (distance to second-best) < max_ratio.
         Lower max_ratio = stricter filtering = fewer but more reliable matches.

    Parameters
    ----------
    descriptors1 : np.ndarray
        Descriptors from image 1 (NxD array).
    descriptors2 : np.ndarray
        Descriptors from image 2 (MxD array).
    metric : str
        Distance metric: "hamming" for binary descriptors (ORB),
        "euclidean" for float descriptors (SIFT). Default is "hamming".
    cross_check : bool
        If True, only mutual best matches are returned. Default is True.
    max_ratio : float
        Maximum ratio for Lowe's ratio test (0.0 to 1.0). A value of 1.0
        disables the test. Default is 1.0 (disabled).

    Returns
    -------
    np.ndarray
        Mx2 array of matched index pairs: [[idx1, idx2], ...].
        Each row means descriptors1[idx1] matched descriptors2[idx2].
    """
    # Use skimage's built-in matching function
    matches = feature.match_descriptors(
        descriptors1,
        descriptors2,
        metric=metric,
        cross_check=cross_check,
        max_ratio=max_ratio,
    )

    return matches


# ── Visualization Functions ─────────────────────────────────────────────────

def visualize_keypoints(
    image: Image.Image | np.ndarray,
    keypoints: np.ndarray,
    title: str = "Keypoints",
    marker_color: str = "lime",
    marker_size: int = 20,
) -> Image.Image:
    """Overlay detected keypoints on the grayscale image.

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        Original image to use as background.
    keypoints : np.ndarray
        Nx2 array of (row, col) keypoint positions.
    title : str
        Title text for the plot.
    marker_color : str
        Color for keypoint markers. Default is "lime".
    marker_size : int
        Size of keypoint markers. Default is 20.

    Returns
    -------
    PIL.Image.Image
        RGB image with keypoints overlaid.
    """
    gray = _to_grayscale_float(image)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
    ax.imshow(gray, cmap="gray")

    # Plot keypoints: keypoints[:, 0] = row (y), keypoints[:, 1] = col (x)
    if len(keypoints) > 0:
        ax.scatter(
            keypoints[:, 1],   # x = column
            keypoints[:, 0],   # y = row
            s=marker_size,
            c=marker_color,
            marker="+",
            linewidths=0.8,
            label=f"{len(keypoints)} keypoints",
        )
        ax.legend(loc="upper right", fontsize=9)

    ax.set_title(f"{title} ({len(keypoints)} keypoints)", fontsize=12)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def visualize_matches(
    image1: Image.Image | np.ndarray,
    image2: Image.Image | np.ndarray,
    keypoints1: np.ndarray,
    keypoints2: np.ndarray,
    matches: np.ndarray,
    title: str = "Descriptor Matches",
    max_lines: int = 100,
) -> Image.Image:
    """Visualize matched keypoints between two images with connecting lines.

    This creates a side-by-side view of both images and draws lines between
    matched keypoint pairs, similar to OpenCV's drawMatches.

    Parameters
    ----------
    image1, image2 : PIL.Image.Image or np.ndarray
        The two images being matched.
    keypoints1, keypoints2 : np.ndarray
        Keypoints from each image, Nx2 arrays of (row, col).
    matches : np.ndarray
        Mx2 array of matched index pairs from match_descriptors_between.
    title : str
        Title for the figure.
    max_lines : int
        Maximum number of match lines to draw (to keep the plot readable).
        Default is 100.

    Returns
    -------
    PIL.Image.Image
        RGB image showing the two images side by side with match lines.
    """
    gray1 = _to_grayscale_float(image1)
    gray2 = _to_grayscale_float(image2)

    # Create a single wide image by placing the two images side by side
    h1, w1 = gray1.shape
    h2, w2 = gray2.shape
    max_h = max(h1, h2)

    # Pad shorter image with zeros so both have the same height
    canvas1 = np.zeros((max_h, w1))
    canvas1[:h1, :w1] = gray1
    canvas2 = np.zeros((max_h, w2))
    canvas2[:h2, :w2] = gray2

    # Concatenate side by side
    combined = np.concatenate([canvas1, canvas2], axis=1)

    fig, ax = plt.subplots(1, 1, figsize=(14, 6), dpi=100)
    ax.imshow(combined, cmap="gray")

    # Draw match lines (limit to max_lines for readability)
    num_to_draw = min(len(matches), max_lines)
    for i in range(num_to_draw):
        idx1 = matches[i, 0]  # Index into keypoints1
        idx2 = matches[i, 1]  # Index into keypoints2

        # Keypoint positions: (row, col) format
        row1, col1 = keypoints1[idx1]
        row2, col2 = keypoints2[idx2]

        # Shift image2 keypoints by the width of image1 for the combined view
        col2_shifted = col2 + w1

        # Draw a line connecting the matched keypoints
        ax.plot(
            [col1, col2_shifted],
            [row1, row2],
            color="lime",
            linewidth=0.5,
            alpha=0.7,
        )

    # Draw keypoints as dots on both images
    if len(keypoints1) > 0:
        ax.scatter(
            keypoints1[:, 1], keypoints1[:, 0],
            s=10, c="cyan", marker="o", linewidths=0.3, edgecolors="blue",
        )
    if len(keypoints2) > 0:
        ax.scatter(
            keypoints2[:, 1] + w1, keypoints2[:, 0],
            s=10, c="red", marker="o", linewidths=0.3, edgecolors="yellow",
        )

    ax.set_title(f"{title} ({len(matches)} matches)", fontsize=12)
    ax.set_axis_off()
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ── Tool Class: Descriptor Extraction ───────────────────────────────────────

class DescriptorExtractorTool(ForensicsTool):
    """Set 5.2: ORB and SIFT keypoint detection and descriptor extraction."""

    tool_id = "descriptor_extractor"
    title = "Descriptor extraction (ORB & SIFT)"
    category = "Set 5: Descriptors & Matching"
    description = "Extract ORB or SIFT keypoints and descriptors with configurable parameters."

    def run(self, parent: tk.Misc | None, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        # 1. Choose descriptor type
        method = ask_choice(
            parent,
            "Descriptor Method",
            "Choose feature descriptor algorithm:",
            [
                ("orb", "ORB (fast, binary descriptors)"),
                ("sift", "SIFT (accurate, float descriptors)"),
            ],
            initial="orb",
        )
        if method is None:
            return None

        if method == "orb":
            # 2a. Configure ORB parameters
            n_keypoints = ask_int(
                parent,
                "ORB Keypoints",
                "Maximum number of keypoints to detect:",
                initial=500,
                min_val=10,
                max_val=5000,
            )
            if n_keypoints is None:
                return None

            try:
                keypoints, descriptors = extract_orb(
                    document.current,
                    n_keypoints=n_keypoints,
                )
            except Exception as err:
                if parent is not None:
                    show_error(parent, "ORB Error", str(err))
                return None

            output_image = visualize_keypoints(
                document.current, keypoints,
                title="ORB Keypoints", marker_color="lime",
            )
            details: dict[str, Any] = {
                "Operation": "ORB Feature Extraction",
                "Keypoints detected": len(keypoints),
                "Descriptor shape": f"{descriptors.shape}",
                "Descriptor type": "Binary (bool)",
                "Max keypoints setting": n_keypoints,
            }
            message = f"ORB extracted {len(keypoints)} keypoints with binary descriptors."

        else:  # sift
            # 2b. Configure SIFT parameters
            n_octaves = ask_int(
                parent,
                "SIFT Octaves",
                "Number of octaves (scale-space levels):",
                initial=8,
                min_val=1,
                max_val=16,
            )
            if n_octaves is None:
                return None

            n_scales = ask_int(
                parent,
                "SIFT Scales",
                "Number of scales per octave:",
                initial=3,
                min_val=1,
                max_val=10,
            )
            if n_scales is None:
                return None

            try:
                keypoints, descriptors = extract_sift(
                    document.current,
                    n_octaves=n_octaves,
                    n_scales=n_scales,
                )
            except Exception as err:
                if parent is not None:
                    show_error(parent, "SIFT Error", str(err))
                return None

            output_image = visualize_keypoints(
                document.current, keypoints,
                title="SIFT Keypoints", marker_color="orange",
            )
            details = {
                "Operation": "SIFT Feature Extraction",
                "Keypoints detected": len(keypoints),
                "Descriptor shape": f"{descriptors.shape}",
                "Descriptor type": "Float (128-D)",
                "Octaves": n_octaves,
                "Scales per octave": n_scales,
            }
            message = f"SIFT extracted {len(keypoints)} keypoints with 128-D descriptors."

        return ToolResult(image=output_image, message=message, details=details)


# ── Tool Class: Descriptor Matching ─────────────────────────────────────────

class DescriptorMatchingTool(ForensicsTool):
    """Set 5.3: Match descriptors between the current image and a second image."""

    tool_id = "descriptor_matching"
    title = "Descriptor matching"
    category = "Set 5: Descriptors & Matching"
    description = "Match ORB or SIFT descriptors between two images with configurable parameters."

    def run(self, parent: tk.Misc | None, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        # 1. Choose descriptor method
        method = ask_choice(
            parent,
            "Matching Method",
            "Choose descriptor algorithm for matching:",
            [
                ("orb", "ORB (binary descriptors, Hamming distance)"),
                ("sift", "SIFT (float descriptors, Euclidean distance)"),
            ],
            initial="orb",
        )
        if method is None:
            return None

        # 2. Select the second image to match against
        second_image = self._get_second_image(parent)
        if second_image is None:
            return None

        # 3. Configure matching parameters
        cross_check_choice = ask_choice(
            parent,
            "Cross-Check",
            "Enable cross-check? (mutual best match verification):",
            [
                ("yes", "Yes – only keep mutual best matches (more reliable)"),
                ("no", "No – keep all nearest-neighbor matches (more matches)"),
            ],
            initial="yes",
        )
        if cross_check_choice is None:
            return None
        cross_check = cross_check_choice == "yes"

        max_ratio = ask_float(
            parent,
            "Lowe's Ratio Test",
            "Max ratio for Lowe's ratio test (0.5–1.0, 1.0 = disabled):",
            initial=0.8 if method == "sift" else 1.0,
            min_val=0.1,
            max_val=1.0,
        )
        if max_ratio is None:
            return None

        # 4. Extract descriptors from both images
        try:
            if method == "orb":
                kp1, desc1 = extract_orb(document.current, n_keypoints=500)
                kp2, desc2 = extract_orb(second_image, n_keypoints=500)
                metric = "hamming"
            else:  # sift
                kp1, desc1 = extract_sift(document.current)
                kp2, desc2 = extract_sift(second_image)
                metric = "euclidean"
        except Exception as err:
            if parent is not None:
                show_error(parent, "Extraction Error", str(err))
            return None

        # Check that we have descriptors to match
        if desc1 is None or len(desc1) == 0:
            if parent is not None:
                show_error(parent, "Matching Error", "No descriptors found in image 1.")
            return None
        if desc2 is None or len(desc2) == 0:
            if parent is not None:
                show_error(parent, "Matching Error", "No descriptors found in image 2.")
            return None

        # 5. Match descriptors
        try:
            matches = match_descriptors_between(
                desc1, desc2,
                metric=metric,
                cross_check=cross_check,
                max_ratio=max_ratio,
            )
        except Exception as err:
            if parent is not None:
                show_error(parent, "Matching Error", str(err))
            return None

        # 6. Visualize the matches
        output_image = visualize_matches(
            document.current, second_image,
            kp1, kp2, matches,
            title=f"{method.upper()} Matches",
        )

        details: dict[str, Any] = {
            "Operation": f"Descriptor Matching ({method.upper()})",
            "Image 1 keypoints": len(kp1),
            "Image 2 keypoints": len(kp2),
            "Matches found": len(matches),
            "Metric": metric,
            "Cross-check": cross_check,
            "Max ratio": f"{max_ratio:.2f}",
        }
        message = (
            f"{method.upper()} matching: {len(matches)} matches "
            f"({len(kp1)} vs {len(kp2)} keypoints)."
        )

        return ToolResult(image=output_image, message=message, details=details)

    @staticmethod
    def _get_second_image(parent: tk.Misc | None) -> Image.Image | None:
        """Prompt the user to select a second image for matching."""
        file_path = ask_image_file(parent, title="Select Second Image for Matching")
        if not file_path:
            return None
        try:
            with Image.open(file_path) as img:
                return img.copy()
        except Exception as err:
            if parent is not None:
                show_error(parent, "Image Error", f"Could not open image: {err}")
            return None
