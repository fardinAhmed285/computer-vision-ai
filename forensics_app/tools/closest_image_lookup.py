"""Lookup closest matching image from a folder (Set 5.4).

This module implements:
  - A function that takes a reference image and a folder of candidate images.
  - For each candidate, it extracts features/descriptors, matches them against
    the reference, and returns the image with the most valid matches.
  - Includes a ForensicsTool class for integration with the GUI sidebar.
"""

from __future__ import annotations

import io
import os
import tkinter as tk
from tkinter import filedialog
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Off-screen backend
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .descriptor_matching import (
    _to_grayscale_float,
    extract_orb,
    extract_sift,
    match_descriptors_between,
    visualize_matches,
)
from .dialogs import ask_choice, show_error


# ── Supported image extensions ──────────────────────────────────────────────

# File extensions we recognize as images when scanning a folder
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ── Core Lookup Function ───────────────────────────────────────────────────

def find_closest_image(
    reference: Image.Image,
    folder_path: str,
    method: str = "orb",
    n_keypoints: int = 500,
    cross_check: bool = True,
    max_ratio: float = 1.0,
) -> tuple[str | None, int, list[dict[str, Any]]]:
    """Find the image in a folder that best matches the reference image.

    How this works (plain English):
      1. Extract descriptors from the reference image (using ORB or SIFT).
      2. Scan the folder for all image files.
      3. For each candidate image:
         a. Extract its descriptors.
         b. Match them against the reference descriptors.
         c. Count how many valid matches we get.
      4. The candidate with the MOST matches is the "closest" image.
      5. Return the best match filename and the full results list.

    Parameters
    ----------
    reference : PIL.Image.Image
        The reference image to compare against.
    folder_path : str
        Path to the folder containing candidate images.
    method : str
        Feature extraction method: "orb" or "sift". Default is "orb".
    n_keypoints : int
        Number of keypoints for ORB. Default is 500.
    cross_check : bool
        Whether to use cross-check in matching. Default is True.
    max_ratio : float
        Lowe's ratio test threshold. Default is 1.0 (disabled).

    Returns
    -------
    tuple[str | None, int, list[dict[str, Any]]]
        (best_filename, best_match_count, all_results)
        - best_filename: Name of the best matching image file (or None if no matches).
        - best_match_count: Number of descriptor matches for the best image.
        - all_results: List of dicts with "filename" and "matches" for every candidate.
    """
    # Step 1: Extract descriptors from the reference image
    if method == "orb":
        ref_kp, ref_desc = extract_orb(reference, n_keypoints=n_keypoints)
        metric = "hamming"
    else:  # sift
        ref_kp, ref_desc = extract_sift(reference)
        metric = "euclidean"

    # Check that the reference image has descriptors
    if ref_desc is None or len(ref_desc) == 0:
        return None, 0, []

    # Step 2: Gather all image files from the folder
    image_files = []
    for filename in sorted(os.listdir(folder_path)):
        # Check if the file extension is a recognized image format
        ext = os.path.splitext(filename)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            image_files.append(filename)

    if not image_files:
        return None, 0, []

    # Step 3: Match each candidate against the reference
    all_results: list[dict[str, Any]] = []
    best_filename: str | None = None
    best_match_count = 0

    for filename in image_files:
        filepath = os.path.join(folder_path, filename)

        try:
            # Load the candidate image
            with Image.open(filepath) as img:
                candidate = img.copy()

            # Extract descriptors from the candidate
            if method == "orb":
                cand_kp, cand_desc = extract_orb(candidate, n_keypoints=n_keypoints)
            else:
                cand_kp, cand_desc = extract_sift(candidate)

            # Skip if no descriptors were found in this candidate
            if cand_desc is None or len(cand_desc) == 0:
                all_results.append({"filename": filename, "matches": 0})
                continue

            # Match descriptors between reference and candidate
            matches = match_descriptors_between(
                ref_desc, cand_desc,
                metric=metric,
                cross_check=cross_check,
                max_ratio=max_ratio,
            )

            match_count = len(matches)

        except Exception:
            # If any error occurs with this image, record 0 matches and continue
            match_count = 0

        all_results.append({"filename": filename, "matches": match_count})

        # Update best match if this candidate has more matches
        if match_count > best_match_count:
            best_match_count = match_count
            best_filename = filename

    return best_filename, best_match_count, all_results


# ── Visualization ───────────────────────────────────────────────────────────

def visualize_lookup_results(
    reference: Image.Image,
    best_image: Image.Image,
    ref_name: str,
    best_name: str,
    best_match_count: int,
    all_results: list[dict[str, Any]],
    method: str = "orb",
) -> Image.Image:
    """Render a 2-panel figure: Reference image and Best match, with a results table.

    Parameters
    ----------
    reference : PIL.Image.Image
        The reference image.
    best_image : PIL.Image.Image
        The best matching image.
    ref_name : str
        Filename of the reference image.
    best_name : str
        Filename of the best matching image.
    best_match_count : int
        Number of matches for the best image.
    all_results : list[dict[str, Any]]
        All per-candidate results for the summary text.
    method : str
        Method used ("orb" or "sift").

    Returns
    -------
    PIL.Image.Image
        Figure showing reference vs best match.
    """
    ref_gray = _to_grayscale_float(reference)
    best_gray = _to_grayscale_float(best_image)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)

    # Left: Reference image
    axes[0].imshow(ref_gray, cmap="gray")
    axes[0].set_title(f"Reference: {ref_name}", fontsize=11)
    axes[0].set_axis_off()

    # Right: Best match image
    axes[1].imshow(best_gray, cmap="gray")
    axes[1].set_title(f"Best: {best_name} ({best_match_count} matches)", fontsize=11)
    axes[1].set_axis_off()

    # Add summary text below
    summary_lines = [f"Method: {method.upper()}"]
    # Show top 5 candidates sorted by match count
    sorted_results = sorted(all_results, key=lambda r: r["matches"], reverse=True)
    for i, result in enumerate(sorted_results[:5]):
        marker = " ★" if result["filename"] == best_name else ""
        summary_lines.append(f"  {i+1}. {result['filename']}: {result['matches']} matches{marker}")
    if len(sorted_results) > 5:
        summary_lines.append(f"  ... and {len(sorted_results) - 5} more candidates")

    fig.text(
        0.5, 0.02, "\n".join(summary_lines),
        ha="center", va="bottom", fontsize=8, family="monospace",
    )

    fig.tight_layout(rect=[0, 0.12, 1, 1])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ── Tool Class ──────────────────────────────────────────────────────────────

class ClosestImageLookupTool(ForensicsTool):
    """Set 5.4: Find the closest matching image in a folder."""

    tool_id = "closest_image_lookup"
    title = "Lookup closest image from folder"
    category = "Set 5: Descriptors & Matching"
    description = "Find the image in a folder that best matches the current image using descriptor matching."

    def run(self, parent: tk.Misc | None, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        # 1. Choose descriptor method
        method = ask_choice(
            parent,
            "Lookup Method",
            "Choose feature descriptor for image comparison:",
            [
                ("orb", "ORB (fast, good for general matching)"),
                ("sift", "SIFT (more accurate, slower)"),
            ],
            initial="orb",
        )
        if method is None:
            return None

        # 2. Select folder containing candidate images
        folder_path = self._ask_folder(parent)
        if folder_path is None:
            return None

        # 3. Run the lookup
        try:
            best_filename, best_match_count, all_results = find_closest_image(
                reference=document.current,
                folder_path=folder_path,
                method=method,
            )
        except Exception as err:
            if parent is not None:
                show_error(parent, "Lookup Error", str(err))
            return None

        # 4. Handle case when no match is found
        if best_filename is None or best_match_count == 0:
            return ToolResult(
                message="No matching images found in the selected folder.",
                details={
                    "Operation": "Closest Image Lookup",
                    "Folder": folder_path,
                    "Candidates scanned": len(all_results),
                    "Result": "No matches found",
                },
            )

        # 5. Build the reference image name
        ref_name = os.path.basename(str(document.path)) if document.path else "current"

        # 6. Load the best matching image for visualization
        best_path = os.path.join(folder_path, best_filename)
        try:
            with Image.open(best_path) as img:
                best_image = img.copy()
        except Exception:
            best_image = None

        # 7. Build details dictionary
        details: dict[str, Any] = {
            "Operation": "Closest Image Lookup",
            "Method": method.upper(),
            "Reference": ref_name,
            "Best match": best_filename,
            "Best match count": best_match_count,
            "Folder": folder_path,
            "Candidates scanned": len(all_results),
        }

        # Print result summary (as specified in requirements)
        message = f"Reference: {ref_name} <-> Best: {best_filename} (matches={best_match_count})"
        print(message)  # Also print to console as required

        # 8. Generate visualization if we have the best image
        output_image = None
        if best_image is not None:
            try:
                output_image = visualize_lookup_results(
                    reference=document.current,
                    best_image=best_image,
                    ref_name=ref_name,
                    best_name=best_filename,
                    best_match_count=best_match_count,
                    all_results=all_results,
                    method=method,
                )
            except Exception:
                pass  # Visualization failure is non-critical

        return ToolResult(image=output_image, message=message, details=details)

    @staticmethod
    def _ask_folder(parent: tk.Misc | None) -> str | None:
        """Prompt the user to select a folder containing candidate images."""
        if parent is None:
            return None  # Headless mode: no folder selection available

        folder = filedialog.askdirectory(
            parent=parent,
            title="Select Folder with Candidate Images",
        )
        return folder if folder else None
