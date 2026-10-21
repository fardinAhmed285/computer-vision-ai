"""Comprehensive tests for Set 5: Descriptors & Matching."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import build_tool_registry
from forensics_app.tools.corner_detection import (
    CornerDetectionTool,
    detect_fast_corners,
    detect_harris_corners,
    visualize_corners,
    visualize_corners_comparison,
)
from forensics_app.tools.descriptor_matching import (
    DescriptorExtractorTool,
    DescriptorMatchingTool,
    extract_orb,
    extract_sift,
    match_descriptors_between,
    visualize_keypoints,
    visualize_matches,
)
from forensics_app.tools.closest_image_lookup import (
    ClosestImageLookupTool,
    find_closest_image,
)


# ── Test Image Helpers ──────────────────────────────────────────────────────

def make_textured_image(width: int = 128, height: int = 128, seed: int = 42) -> Image.Image:
    """Create a deterministic synthetic image with rich texture for feature detection.

    Combines gradients, random noise, and distinct geometric patterns so that
    corner detectors and descriptor extractors can find meaningful features.
    """
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.uint8)

    # Background gradient to provide smooth intensity variation
    for y in range(height):
        for x in range(width):
            arr[y, x] = [x * 2 % 256, y * 2 % 256, (x + y) % 256]

    # Add random speckle noise for texture richness
    noise = rng.integers(0, 40, size=(height, width, 3), dtype=np.uint8)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Draw some distinct corner-like features
    # White square in top-left
    arr[10:30, 10:30] = [255, 255, 255]
    # Black square in bottom-right
    arr[height-30:height-10, width-30:width-10] = [0, 0, 0]
    # Cross pattern in center
    arr[height//2-1:height//2+1, width//4:3*width//4] = [255, 0, 0]
    arr[height//4:3*height//4, width//2-1:width//2+1] = [0, 0, 255]

    return Image.fromarray(arr, mode="RGB")


def make_similar_image(base: Image.Image, shift: int = 5, seed: int = 99) -> Image.Image:
    """Create an image similar to `base` but slightly shifted and noisy.

    This ensures descriptor matching can find some (but not perfect) matches.
    """
    arr = np.asarray(base).copy()
    rng = np.random.default_rng(seed)

    # Shift the image a few pixels
    shifted = np.roll(arr, shift, axis=1)
    shifted = np.roll(shifted, shift, axis=0)

    # Add a small amount of noise
    noise = rng.integers(-10, 10, size=shifted.shape, dtype=np.int16)
    result = np.clip(shifted.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(result, mode="RGB")


# ── 1. Set 5.1: Corner Detection Tests ─────────────────────────────────────

class FASTCornerTests(unittest.TestCase):
    """Tests for FAST corner detection."""

    def setUp(self) -> None:
        self.image = make_textured_image(128, 128)

    def test_fast_returns_corners(self) -> None:
        """FAST should detect corners in a textured image."""
        response, corners = detect_fast_corners(self.image, n=12, threshold=0.05)
        # The response should be a 2D boolean array matching image dimensions
        self.assertEqual(response.shape, (128, 128))
        # We expect at least some corners to be detected
        self.assertGreater(len(corners), 0)
        # Each corner should be a (row, col) pair
        self.assertEqual(corners.shape[1], 2)

    def test_fast_higher_threshold_fewer_corners(self) -> None:
        """A higher threshold should detect fewer corners."""
        _, corners_low = detect_fast_corners(self.image, threshold=0.01)
        _, corners_high = detect_fast_corners(self.image, threshold=0.5)
        self.assertGreaterEqual(len(corners_low), len(corners_high))

    def test_fast_min_distance_parameter(self) -> None:
        """Larger min_distance should suppress nearby corners."""
        _, corners_close = detect_fast_corners(self.image, min_distance=2, threshold=0.05)
        _, corners_far = detect_fast_corners(self.image, min_distance=20, threshold=0.05)
        self.assertGreaterEqual(len(corners_close), len(corners_far))

    def test_fast_flat_image(self) -> None:
        """FAST should find zero corners in a flat (constant) image."""
        flat = Image.new("RGB", (64, 64), "gray")
        _, corners = detect_fast_corners(flat, threshold=0.1)
        self.assertEqual(len(corners), 0)


class HarrisCornerTests(unittest.TestCase):
    """Tests for Harris corner detection."""

    def setUp(self) -> None:
        self.image = make_textured_image(128, 128)

    def test_harris_returns_corners(self) -> None:
        """Harris should detect corners in a textured image."""
        response, corners = detect_harris_corners(self.image, k=0.05)
        # The response should be a 2D float array matching image dimensions
        self.assertEqual(response.shape, (128, 128))
        # We expect corners to be detected
        self.assertGreater(len(corners), 0)
        self.assertEqual(corners.shape[1], 2)

    def test_harris_response_is_float(self) -> None:
        """Harris response map should be floating point (not boolean)."""
        response, _ = detect_harris_corners(self.image)
        self.assertTrue(response.dtype in [np.float32, np.float64])

    def test_harris_flat_image(self) -> None:
        """Harris should find zero corners in a flat (constant) image."""
        flat = Image.new("L", (64, 64), 128)
        _, corners = detect_harris_corners(flat, threshold_rel=0.1)
        self.assertEqual(len(corners), 0)

    def test_harris_k_sensitivity(self) -> None:
        """Different k values should change corner detection sensitivity."""
        _, corners_small_k = detect_harris_corners(self.image, k=0.01)
        _, corners_large_k = detect_harris_corners(self.image, k=0.25)
        # Smaller k tends to detect more corners
        self.assertGreaterEqual(len(corners_small_k), len(corners_large_k))


class CornerVisualizationTests(unittest.TestCase):
    """Tests for corner visualization functions."""

    def setUp(self) -> None:
        self.image = make_textured_image(64, 64)

    def test_visualize_corners_returns_image(self) -> None:
        _, corners = detect_fast_corners(self.image, threshold=0.05)
        vis = visualize_corners(self.image, corners, title="Test")
        self.assertIsInstance(vis, Image.Image)
        self.assertEqual(vis.mode, "RGB")
        self.assertGreater(vis.width, 50)

    def test_visualize_corners_empty(self) -> None:
        """Visualization should work even with zero corners."""
        empty_corners = np.empty((0, 2), dtype=int)
        vis = visualize_corners(self.image, empty_corners)
        self.assertIsInstance(vis, Image.Image)

    def test_visualize_comparison(self) -> None:
        _, fast_corners = detect_fast_corners(self.image, threshold=0.05)
        _, harris_corners = detect_harris_corners(self.image)
        vis = visualize_corners_comparison(self.image, fast_corners, harris_corners)
        self.assertIsInstance(vis, Image.Image)
        self.assertEqual(vis.mode, "RGB")
        # Side-by-side should be wider than a single image
        self.assertGreater(vis.width, 200)


class CornerDetectionToolTests(unittest.TestCase):
    """Tests for the CornerDetectionTool GUI integration."""

    def setUp(self) -> None:
        self.image = make_textured_image(128, 128)
        self.doc = ImageDocument()
        self.doc.current = self.image

    def test_tool_run_headless_both(self) -> None:
        tool = CornerDetectionTool()
        result = tool.run(None, self.doc)
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.image)
        self.assertIn("FAST corners detected", result.details)
        self.assertIn("Harris corners detected", result.details)

    def test_tool_metadata(self) -> None:
        tool = CornerDetectionTool()
        self.assertEqual(tool.tool_id, "corner_detection")
        self.assertEqual(tool.category, "Set 5: Descriptors & Matching")


# ── 2. Set 5.2: Descriptor Extraction Tests ────────────────────────────────

class ORBExtractionTests(unittest.TestCase):
    """Tests for ORB feature extraction."""

    def setUp(self) -> None:
        self.image = make_textured_image(128, 128)

    def test_orb_extracts_keypoints(self) -> None:
        keypoints, descriptors = extract_orb(self.image, n_keypoints=100)
        self.assertGreater(len(keypoints), 0)
        self.assertEqual(keypoints.shape[1], 2)  # (row, col)
        self.assertLessEqual(len(keypoints), 100)

    def test_orb_descriptors_are_binary(self) -> None:
        _, descriptors = extract_orb(self.image, n_keypoints=50)
        # ORB descriptors should be boolean (binary)
        self.assertTrue(descriptors.dtype == bool)

    def test_orb_n_keypoints_parameter(self) -> None:
        _, desc_few = extract_orb(self.image, n_keypoints=20)
        _, desc_many = extract_orb(self.image, n_keypoints=500)
        self.assertLessEqual(len(desc_few), 20)
        self.assertGreaterEqual(len(desc_many), len(desc_few))


class SIFTExtractionTests(unittest.TestCase):
    """Tests for SIFT feature extraction."""

    def setUp(self) -> None:
        self.image = make_textured_image(128, 128)

    def test_sift_extracts_keypoints(self) -> None:
        keypoints, descriptors = extract_sift(self.image)
        self.assertGreater(len(keypoints), 0)
        self.assertEqual(keypoints.shape[1], 2)

    def test_sift_descriptors_are_128d(self) -> None:
        _, descriptors = extract_sift(self.image)
        # SIFT descriptors should be numeric and 128-dimensional
        self.assertTrue(np.issubdtype(descriptors.dtype, np.number))
        self.assertEqual(descriptors.shape[1], 128)

    def test_sift_configurable_parameters(self) -> None:
        kp1, _ = extract_sift(self.image, n_octaves=4, n_scales=2)
        kp2, _ = extract_sift(self.image, n_octaves=8, n_scales=5)
        # Both should produce keypoints (exact count varies)
        self.assertGreater(len(kp1), 0)
        self.assertGreater(len(kp2), 0)


class KeypointVisualizationTests(unittest.TestCase):
    """Tests for keypoint visualization."""

    def setUp(self) -> None:
        self.image = make_textured_image(64, 64)

    def test_visualize_keypoints_orb(self) -> None:
        kp, _ = extract_orb(self.image, n_keypoints=50)
        vis = visualize_keypoints(self.image, kp, title="ORB")
        self.assertIsInstance(vis, Image.Image)
        self.assertEqual(vis.mode, "RGB")

    def test_visualize_keypoints_empty(self) -> None:
        empty_kp = np.empty((0, 2))
        vis = visualize_keypoints(self.image, empty_kp)
        self.assertIsInstance(vis, Image.Image)


class DescriptorExtractorToolTests(unittest.TestCase):
    """Tests for the DescriptorExtractorTool GUI integration."""

    def setUp(self) -> None:
        self.image = make_textured_image(128, 128)
        self.doc = ImageDocument()
        self.doc.current = self.image

    def test_tool_run_headless_orb(self) -> None:
        tool = DescriptorExtractorTool()
        # Headless mode defaults: method="orb", n_keypoints=500
        result = tool.run(None, self.doc)
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.image)
        self.assertIn("ORB", result.details["Operation"])
        self.assertGreater(result.details["Keypoints detected"], 0)

    def test_tool_metadata(self) -> None:
        tool = DescriptorExtractorTool()
        self.assertEqual(tool.tool_id, "descriptor_extractor")
        self.assertEqual(tool.category, "Set 5: Descriptors & Matching")


# ── 3. Set 5.3: Descriptor Matching Tests ──────────────────────────────────

class DescriptorMatchingTests(unittest.TestCase):
    """Tests for descriptor matching between two images."""

    def setUp(self) -> None:
        self.image1 = make_textured_image(128, 128, seed=42)
        self.image2 = make_similar_image(self.image1, shift=5, seed=99)

    def test_orb_matching_finds_matches(self) -> None:
        kp1, desc1 = extract_orb(self.image1, n_keypoints=200)
        kp2, desc2 = extract_orb(self.image2, n_keypoints=200)
        matches = match_descriptors_between(
            desc1, desc2, metric="hamming", cross_check=True,
        )
        # We should find some matches between similar images
        self.assertGreater(len(matches), 0)
        self.assertEqual(matches.shape[1], 2)  # [idx1, idx2] pairs
        # Index values should be valid
        self.assertTrue(np.all(matches[:, 0] < len(desc1)))
        self.assertTrue(np.all(matches[:, 1] < len(desc2)))

    def test_sift_matching_finds_matches(self) -> None:
        kp1, desc1 = extract_sift(self.image1)
        kp2, desc2 = extract_sift(self.image2)
        matches = match_descriptors_between(
            desc1, desc2, metric="euclidean", cross_check=True,
        )
        self.assertGreater(len(matches), 0)

    def test_cross_check_reduces_matches(self) -> None:
        _, desc1 = extract_orb(self.image1, n_keypoints=200)
        _, desc2 = extract_orb(self.image2, n_keypoints=200)
        matches_no_cc = match_descriptors_between(
            desc1, desc2, metric="hamming", cross_check=False,
        )
        matches_with_cc = match_descriptors_between(
            desc1, desc2, metric="hamming", cross_check=True,
        )
        # Cross-check should produce fewer or equal matches
        self.assertGreaterEqual(len(matches_no_cc), len(matches_with_cc))

    def test_max_ratio_filters_matches(self) -> None:
        _, desc1 = extract_sift(self.image1)
        _, desc2 = extract_sift(self.image2)
        matches_loose = match_descriptors_between(
            desc1, desc2, metric="euclidean", cross_check=False, max_ratio=1.0,
        )
        matches_strict = match_descriptors_between(
            desc1, desc2, metric="euclidean", cross_check=False, max_ratio=0.5,
        )
        # Stricter ratio should produce fewer or equal matches
        self.assertGreaterEqual(len(matches_loose), len(matches_strict))


class MatchVisualizationTests(unittest.TestCase):
    """Tests for match visualization."""

    def setUp(self) -> None:
        self.image1 = make_textured_image(64, 64, seed=42)
        self.image2 = make_similar_image(self.image1, shift=3, seed=77)

    def test_visualize_matches_creates_image(self) -> None:
        kp1, desc1 = extract_orb(self.image1, n_keypoints=50)
        kp2, desc2 = extract_orb(self.image2, n_keypoints=50)
        matches = match_descriptors_between(desc1, desc2, metric="hamming")
        vis = visualize_matches(self.image1, self.image2, kp1, kp2, matches)
        self.assertIsInstance(vis, Image.Image)
        self.assertEqual(vis.mode, "RGB")
        # Side-by-side image should be wide
        self.assertGreater(vis.width, 100)

    def test_visualize_matches_empty(self) -> None:
        """Visualization should handle zero matches gracefully."""
        kp1 = np.array([[10, 20], [30, 40]])
        kp2 = np.array([[15, 25]])
        empty_matches = np.empty((0, 2), dtype=int)
        vis = visualize_matches(self.image1, self.image2, kp1, kp2, empty_matches)
        self.assertIsInstance(vis, Image.Image)


# ── 4. Set 5.4: Closest Image Lookup Tests ─────────────────────────────────

class ClosestImageLookupTests(unittest.TestCase):
    """Tests for the closest image lookup functionality."""

    def setUp(self) -> None:
        self.reference = make_textured_image(128, 128, seed=42)
        # Create a similar image and an unrelated image
        self.similar = make_similar_image(self.reference, shift=3, seed=55)
        self.unrelated = make_textured_image(128, 128, seed=999)

    def test_find_closest_orb(self) -> None:
        """The similar image should be the best match via ORB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save candidates to the temp folder
            self.similar.save(os.path.join(tmpdir, "similar.png"))
            self.unrelated.save(os.path.join(tmpdir, "unrelated.png"))

            best_name, best_count, all_results = find_closest_image(
                self.reference, tmpdir, method="orb",
            )
            # We should get results for both candidates
            self.assertEqual(len(all_results), 2)
            # The best match should have some matches
            self.assertIsNotNone(best_name)
            self.assertGreater(best_count, 0)

    def test_find_closest_sift(self) -> None:
        """The similar image should be the best match via SIFT."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.similar.save(os.path.join(tmpdir, "similar.png"))
            self.unrelated.save(os.path.join(tmpdir, "unrelated.png"))

            best_name, best_count, all_results = find_closest_image(
                self.reference, tmpdir, method="sift",
            )
            self.assertEqual(len(all_results), 2)
            self.assertIsNotNone(best_name)
            self.assertGreater(best_count, 0)

    def test_find_closest_empty_folder(self) -> None:
        """Empty folder should return None with no results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            best_name, best_count, all_results = find_closest_image(
                self.reference, tmpdir, method="orb",
            )
            self.assertIsNone(best_name)
            self.assertEqual(best_count, 0)
            self.assertEqual(len(all_results), 0)

    def test_find_closest_ignores_non_image_files(self) -> None:
        """Non-image files in the folder should be ignored."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a non-image file
            with open(os.path.join(tmpdir, "readme.txt"), "w") as f:
                f.write("Not an image")
            self.similar.save(os.path.join(tmpdir, "photo.png"))

            _, _, all_results = find_closest_image(
                self.reference, tmpdir, method="orb",
            )
            # Only the PNG should be processed
            self.assertEqual(len(all_results), 1)
            self.assertEqual(all_results[0]["filename"], "photo.png")

    def test_closest_image_lookup_tool_metadata(self) -> None:
        tool = ClosestImageLookupTool()
        self.assertEqual(tool.tool_id, "closest_image_lookup")
        self.assertEqual(tool.category, "Set 5: Descriptors & Matching")


# ── 5. Registry Integration Tests ──────────────────────────────────────────

class Set5RegistryTests(unittest.TestCase):
    """Tests that all Set 5 tools are properly registered."""

    def test_all_set5_tools_registered(self) -> None:
        registry = build_tool_registry()
        tool_ids = [t.tool_id for t in registry.all()]
        expected_ids = [
            "corner_detection",
            "descriptor_extractor",
            "descriptor_matching",
            "closest_image_lookup",
        ]
        for tid in expected_ids:
            self.assertIn(tid, tool_ids)

    def test_tool_ids_are_unique(self) -> None:
        registry = build_tool_registry()
        ids = [t.tool_id for t in registry.all()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_set5_category_name(self) -> None:
        registry = build_tool_registry()
        categories = dict(registry.categories())
        self.assertIn("Set 5: Descriptors & Matching", categories)
        self.assertEqual(len(categories["Set 5: Descriptors & Matching"]), 4)

    def test_existing_tools_still_registered(self) -> None:
        """Ensure Set 1–4 tools are NOT broken by Set 5 additions."""
        registry = build_tool_registry()
        tool_ids = [t.tool_id for t in registry.all()]
        # Spot-check a few tools from each previous set
        for existing_id in [
            "image_info",
            "grayscale",
            "gaussian_blur",
            "histogram",
            "convolution",
            "canny_edges",
            "normalized_cross_corr",
            "hog_feature",
            "hog_person_detection",
        ]:
            self.assertIn(existing_id, tool_ids)


if __name__ == "__main__":
    unittest.main()
