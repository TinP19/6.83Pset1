#!/usr/bin/env python3
"""
Local Test Suite for All Parts
6.8300 - Advances in Computer Vision

Run this to verify your implementations before submitting to Gradescope.
Tests compare against pre-computed expected outputs stored in test_data/.

Point values match Gradescope (90 total):
- Part 1: 28 points
- Part 2: 30 points
- Part 3: 32 points

Usage:
    python test_all_local.py [--part1 NOTEBOOK] [--part2 NOTEBOOK] [--part3 NOTEBOOK]

Examples:
    python test_all_local.py  # Auto-detect all notebooks
    python test_all_local.py --part1 1_image_formation_solutions.ipynb
"""

import sys
import argparse
import unittest
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import nbformat

# Try to import torch (needed for parts 1 and 3)
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Load test data
TEST_DATA_DIR = Path(__file__).parent / "test_data"


def load_test_data(filename):
    """Load test data from npz file."""
    path = TEST_DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Test data not found: {path}\nRun 'python generate_test_data.py' first.")
    return np.load(path, allow_pickle=True)


# ============================================================================
# Common utilities
# ============================================================================

def extract_functions_from_notebook(notebook_path: str, namespace: dict) -> dict:
    """Extract and execute code cells from a Jupyter notebook."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    for cell in nb.cells:
        if cell.cell_type == 'code':
            code = cell.source
            if code.strip().startswith('%') or code.strip().startswith('!'):
                continue
            if 'plt.show()' in code or 'fig,' in code or 'plt.figure' in code:
                continue
            if 'from helper_code' in code or 'from src.' in code:
                continue
            if 'load_video' in code or 'save_video' in code:
                continue
            if 'load_image(' in code and 'def load_image' not in code:
                continue
            try:
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    exec(code, namespace)
            except Exception:
                pass

    return namespace


def find_notebook(pattern: str) -> str:
    """Find a notebook matching the pattern."""
    search_path = Path(".")
    notebooks = list(search_path.glob(f"*{pattern}*.ipynb"))
    if notebooks:
        for nb in notebooks:
            if "solution" in nb.name.lower():
                return str(nb)
        return str(notebooks[0])
    return None


# ============================================================================
# Part 1: Image Formation (33 points)
# ============================================================================

PART1_NAMESPACE = {}
PART1_NOTEBOOK = None
PART1_DATA = None


def load_part1_functions():
    """Load functions from Part 1 notebook."""
    global PART1_NAMESPACE, PART1_DATA
    if PART1_NAMESPACE:
        return

    if not HAS_TORCH:
        return

    # Load test data
    PART1_DATA = load_test_data("part1_test_data.npz")

    notebook_path = PART1_NOTEBOOK or find_notebook("image_formation")
    if notebook_path:
        print(f"  Part 1: Loading from {notebook_path}")
        namespace = {
            'torch': torch,
            'np': np,
            'numpy': np,
            'pi': np.pi,
        }
        PART1_NAMESPACE = extract_functions_from_notebook(notebook_path, namespace)
    else:
        print("  Part 1: No notebook found")


def get_part1_func(name):
    return PART1_NAMESPACE.get(name)


class TestPart1Homogenize(unittest.TestCase):
    """Part 1: Tests for homogenize functions (9 points)."""

    @classmethod
    def setUpClass(cls):
        load_part1_functions()

    def test_homogenize_points_basic(self):
        """[3 pts] homogenize_points adds 1 as last coordinate."""
        func = get_part1_func('homogenize_points')
        if func is None:
            self.skipTest("homogenize_points not implemented")

        inp = torch.from_numpy(PART1_DATA['hp_input'])
        expected = torch.from_numpy(PART1_DATA['hp_expected'])
        result = func(inp)

        self.assertTrue(torch.allclose(result, expected, atol=1e-6),
                        f"Expected {expected}, got {result}")

    def test_homogenize_points_batch(self):
        """[3 pts] homogenize_points handles batched input."""
        func = get_part1_func('homogenize_points')
        if func is None:
            self.skipTest("homogenize_points not implemented")

        inp = torch.from_numpy(PART1_DATA['hp_batch_input'])
        expected = torch.from_numpy(PART1_DATA['hp_batch_expected'])
        result = func(inp)

        self.assertTrue(torch.allclose(result, expected, atol=1e-6),
                        f"Expected {expected}, got {result}")

    def test_homogenize_vectors_basic(self):
        """[3 pts] homogenize_vectors adds 0 as last coordinate."""
        func = get_part1_func('homogenize_vectors')
        if func is None:
            self.skipTest("homogenize_vectors not implemented")

        inp = torch.from_numpy(PART1_DATA['hv_input'])
        expected = torch.from_numpy(PART1_DATA['hv_expected'])
        result = func(inp)

        self.assertTrue(torch.allclose(result, expected, atol=1e-6),
                        f"Expected {expected}, got {result}")


class TestPart1Transforms(unittest.TestCase):
    """Part 1: Tests for rigid transformations (11 points)."""

    @classmethod
    def setUpClass(cls):
        load_part1_functions()

    def test_transform_rigid_translation(self):
        """[3 pts] transform_rigid applies translation correctly."""
        func = get_part1_func('transform_rigid')
        if func is None:
            self.skipTest("transform_rigid not implemented")

        transform = torch.from_numpy(PART1_DATA['tr_transform'])[None, None]
        points = torch.from_numpy(PART1_DATA['tr_points'])
        expected = torch.from_numpy(PART1_DATA['tr_expected'])
        result = func(points, transform)

        self.assertTrue(torch.allclose(result, expected, atol=1e-5),
                        f"Expected {expected}, got {result}")

    def test_transform_world2cam(self):
        """[4 pts] world-to-camera transformation."""
        func = get_part1_func('transform_world2cam')
        if func is None:
            self.skipTest("transform_world2cam not implemented")

        xyz = torch.from_numpy(PART1_DATA['w2c_xyz'])
        pose = torch.from_numpy(PART1_DATA['w2c_pose'])
        expected = torch.from_numpy(PART1_DATA['w2c_expected'])
        result = func(xyz, pose)

        self.assertTrue(torch.allclose(result, expected, atol=1e-5),
                        f"Expected {expected}, got {result}")

    def test_transform_cam2world(self):
        """[4 pts] camera-to-world transformation."""
        func = get_part1_func('transform_cam2world')
        if func is None:
            self.skipTest("transform_cam2world not implemented")

        xyz = torch.from_numpy(PART1_DATA['c2w_xyz'])
        pose = torch.from_numpy(PART1_DATA['c2w_pose'])
        expected = torch.from_numpy(PART1_DATA['c2w_expected'])
        result = func(xyz, pose)

        self.assertTrue(torch.allclose(result, expected, atol=1e-5),
                        f"Expected {expected}, got {result}")


class TestPart1Projection(unittest.TestCase):
    """Part 1: Tests for projection (6 points)."""

    @classmethod
    def setUpClass(cls):
        load_part1_functions()

    def test_project_basic(self):
        """[3 pts] Basic projection."""
        func = get_part1_func('project')
        if func is None:
            self.skipTest("project not implemented")

        xyz = torch.from_numpy(PART1_DATA['proj_xyz'])
        intrinsics = torch.from_numpy(PART1_DATA['proj_intrinsics'])
        expected = torch.from_numpy(PART1_DATA['proj_expected'])
        result = func(xyz, intrinsics)

        self.assertTrue(torch.allclose(result, expected, atol=1e-4),
                        f"Expected {expected}, got {result}")

    def test_project_with_principal_point(self):
        """[3 pts] Projection with principal point offset."""
        func = get_part1_func('project')
        if func is None:
            self.skipTest("project not implemented")

        xyz = torch.from_numpy(PART1_DATA['proj2_xyz'])
        intrinsics = torch.from_numpy(PART1_DATA['proj2_intrinsics'])
        expected = torch.from_numpy(PART1_DATA['proj2_expected'])
        result = func(xyz, intrinsics)

        self.assertTrue(torch.allclose(result, expected, atol=1e-4),
                        f"Expected {expected}, got {result}")


class TestPart1Rendering(unittest.TestCase):
    """Part 1: Tests for rendering (7 points)."""

    @classmethod
    def setUpClass(cls):
        load_part1_functions()

    def test_render_basic(self):
        """[4 pts] Basic rendering of visible points."""
        func = get_part1_func('render_point_cloud')
        if func is None:
            self.skipTest("render_point_cloud not implemented")

        vertices = torch.from_numpy(PART1_DATA['render_vertices'])
        extrinsics = torch.from_numpy(PART1_DATA['render_extrinsics'])
        intrinsics = torch.from_numpy(PART1_DATA['render_intrinsics'])
        expected_zeros = int(PART1_DATA['render_expected_zeros'])

        result = func(vertices, extrinsics, intrinsics, (128, 128))
        zeros_count = (result == 0).sum().item()

        self.assertEqual(expected_zeros, zeros_count,
                         f"Expected {expected_zeros} black pixels, got {zeros_count}")

    def test_render_behind_camera(self):
        """[3 pts] Points behind camera are not rendered."""
        func = get_part1_func('render_point_cloud')
        if func is None:
            self.skipTest("render_point_cloud not implemented")

        vertices = torch.from_numpy(PART1_DATA['render2_vertices'])
        extrinsics = torch.from_numpy(PART1_DATA['render_extrinsics'])
        intrinsics = torch.from_numpy(PART1_DATA['render_intrinsics'])
        expected_zeros = int(PART1_DATA['render2_expected_zeros'])

        result = func(vertices, extrinsics, intrinsics, (128, 128))
        zeros_count = (result == 0).sum().item()

        self.assertEqual(expected_zeros, zeros_count,
                         f"Expected {expected_zeros} black pixels, got {zeros_count}")


# ============================================================================
# Part 2: Motion Magnification (33 points)
# ============================================================================

PART2_NAMESPACE = {}
PART2_NOTEBOOK = None
PART2_DATA = None


def load_part2_functions():
    """Load functions from Part 2 notebook."""
    global PART2_NAMESPACE, PART2_DATA
    if PART2_NAMESPACE:
        return

    # Load test data
    PART2_DATA = load_test_data("part2_test_data.npz")

    notebook_path = PART2_NOTEBOOK or find_notebook("motion_magnification")
    if notebook_path:
        print(f"  Part 2: Loading from {notebook_path}")
        namespace = {
            'np': np,
            'numpy': np,
            'pi': np.pi,
        }
        PART2_NAMESPACE = extract_functions_from_notebook(notebook_path, namespace)
    else:
        print("  Part 2: No notebook found")


def get_part2_func(name):
    return PART2_NAMESPACE.get(name)


class TestPart2GlobalMagnification(unittest.TestCase):
    """Part 2: Tests for global motion magnification (8 points)."""

    @classmethod
    def setUpClass(cls):
        load_part2_functions()

    def test_magnify_single_point_right(self):
        """[4 pts] Magnification of point moving right."""
        func = get_part2_func('magnify_change')
        if func is None:
            self.skipTest("magnify_change not implemented")

        im1 = PART2_DATA['mag1_im1']
        im2 = PART2_DATA['mag1_im2']
        factor = int(PART2_DATA['mag1_factor'])
        expected = PART2_DATA['mag1_expected']

        result = func(im1, im2, factor)

        self.assertTrue(np.allclose(result, expected, atol=1e-6),
                        f"Output doesn't match expected magnification result")

    def test_magnify_no_motion(self):
        """[4 pts] No motion produces minimal change."""
        func = get_part2_func('magnify_change')
        if func is None:
            self.skipTest("magnify_change not implemented")

        im1 = PART2_DATA['mag2_im1']
        im2 = PART2_DATA['mag2_im2']
        factor = int(PART2_DATA['mag2_factor'])
        expected = PART2_DATA['mag2_expected']

        result = func(im1, im2, factor)

        self.assertTrue(np.allclose(result, expected, atol=1e-6),
                        f"With no motion, output should equal input")


class TestPart2GlobalQuestion(unittest.TestCase):
    """Part 2: Test for global magnification question (4 points)."""

    @classmethod
    def setUpClass(cls):
        load_part2_functions()

    def test_expected_local_positions(self):
        """[4 pts] Expected local positions for global question."""
        func = get_part2_func('magnify_motion_global_question')
        if func is None:
            self.skipTest("magnify_motion_global_question not implemented")

        result = func()

        self.assertEqual(result.shape, (9, 9),
                         f"Expected shape (9, 9), got {result.shape}")
        self.assertGreater(result[0, 4], 0.5,
                           "Position (0, 4) should be marked")
        self.assertGreater(result[4, 8], 0.5,
                           "Position (4, 8) should be marked")
        self.assertEqual(np.count_nonzero(result), 2,
                         f"Expected 2 non-zero positions, got {np.count_nonzero(result)}")


class TestPart2LocalMagnification(unittest.TestCase):
    """Part 2: Tests for local motion magnification (9 points)."""

    @classmethod
    def setUpClass(cls):
        load_part2_functions()

    def test_local_magnify_output_shape(self):
        """[3 pts] Local magnification returns correct shape."""
        func = get_part2_func('magnify_motion_local')
        if func is None:
            self.skipTest("magnify_motion_local not implemented")

        im1 = PART2_DATA['loc1_im1']
        im2 = PART2_DATA['loc1_im2']
        factor = int(PART2_DATA['loc1_factor'])
        sigma = int(PART2_DATA['loc1_sigma'])
        expected = PART2_DATA['loc1_expected']

        result = func(im1, im2, factor, sigma)

        self.assertEqual(result.shape, expected.shape,
                         f"Expected shape {expected.shape}, got {result.shape}")
        self.assertTrue(np.allclose(result, expected, atol=1e-5),
                        "Output doesn't match expected local magnification")

    def test_local_magnify_single_point(self):
        """[3 pts] Local magnification moves single point correctly."""
        func = get_part2_func('magnify_motion_local')
        if func is None:
            self.skipTest("magnify_motion_local not implemented")

        im1 = PART2_DATA['loc2_im1']
        im2 = PART2_DATA['loc2_im2']
        factor = int(PART2_DATA['loc2_factor'])
        sigma = int(PART2_DATA['loc2_sigma'])
        expected = PART2_DATA['loc2_expected']

        result = func(im1, im2, factor, sigma)

        self.assertTrue(np.allclose(result, expected, atol=1e-5),
                        "Output doesn't match expected for single point magnification")

    def test_local_magnify_independent_motions(self):
        """[3 pts] Local magnification handles different motions independently."""
        func = get_part2_func('magnify_motion_local')
        if func is None:
            self.skipTest("magnify_motion_local not implemented")

        im1 = PART2_DATA['loc3_im1']
        im2 = PART2_DATA['loc3_im2']
        factor = int(PART2_DATA['loc3_factor'])
        sigma = int(PART2_DATA['loc3_sigma'])
        expected = PART2_DATA['loc3_expected']

        result = func(im1, im2, factor, sigma)

        self.assertTrue(np.allclose(result, expected, atol=1e-5),
                        "Output doesn't match expected for independent motions")


class TestPart2VideoMagnification(unittest.TestCase):
    """Part 2: Tests for video motion magnification (12 points)."""

    @classmethod
    def setUpClass(cls):
        load_part2_functions()

    def test_video_magnify_output_shape(self):
        """[3 pts] Video magnification returns correct shape."""
        func = get_part2_func('magnify_motion_video')
        if func is None:
            self.skipTest("magnify_motion_video not implemented")

        frames = PART2_DATA['vid1_frames']
        factor = int(PART2_DATA['vid1_factor'])
        sigma = int(PART2_DATA['vid1_sigma'])
        alpha = float(PART2_DATA['vid1_alpha'])

        result = func(frames, magnification_factor=factor, sigma=sigma, alpha=alpha)

        self.assertEqual(result.shape, frames.shape,
                         f"Expected shape {frames.shape}, got {result.shape}")

    def test_video_magnify_finite(self):
        """[3 pts] Video magnification output is finite."""
        func = get_part2_func('magnify_motion_video')
        if func is None:
            self.skipTest("magnify_motion_video not implemented")

        frames = PART2_DATA['vid2_frames']
        factor = int(PART2_DATA['vid2_factor'])
        sigma = int(PART2_DATA['vid2_sigma'])
        alpha = float(PART2_DATA['vid2_alpha'])

        result = func(frames, magnification_factor=factor, sigma=sigma, alpha=alpha)

        self.assertTrue(np.all(np.isfinite(result)),
                        "Output contains non-finite values (inf or nan)")

    def test_video_magnify_static_stable(self):
        """[3 pts] Static video produces stable output."""
        func = get_part2_func('magnify_motion_video')
        if func is None:
            self.skipTest("magnify_motion_video not implemented")

        frames = PART2_DATA['vid3_frames']
        factor = int(PART2_DATA['vid3_factor'])
        sigma = int(PART2_DATA['vid3_sigma'])
        alpha = float(PART2_DATA['vid3_alpha'])

        result = func(frames, magnification_factor=factor, sigma=sigma, alpha=alpha)
        frame_variance = np.var(result, axis=0).mean()

        self.assertLess(frame_variance, 0.1,
                        f"Static input should have low variance, got {frame_variance}")

    def test_video_magnify_motion_detected(self):
        """[3 pts] Moving point in video produces magnified motion."""
        func = get_part2_func('magnify_motion_video')
        if func is None:
            self.skipTest("magnify_motion_video not implemented")

        frames = PART2_DATA['vid4_frames']
        factor = int(PART2_DATA['vid4_factor'])
        sigma = int(PART2_DATA['vid4_sigma'])
        alpha = float(PART2_DATA['vid4_alpha'])

        result = func(frames, magnification_factor=factor, sigma=sigma, alpha=alpha)

        peak_col_0 = np.argmax(result[0, 6, :, 0])
        peak_col_5 = np.argmax(result[5, 6, :, 0])

        self.assertNotEqual(peak_col_0, peak_col_5,
                            "Motion should cause different peak positions across frames")


# ============================================================================
# Part 3: Channel Alignment (34 points)
# ============================================================================

PART3_NAMESPACE = {}
PART3_NOTEBOOK = None
PART3_DATA = None


def load_part3_functions():
    """Load functions from Part 3 notebook."""
    global PART3_NAMESPACE, PART3_DATA
    if PART3_NAMESPACE:
        return

    if not HAS_TORCH:
        return

    # Load test data
    PART3_DATA = load_test_data("part3_test_data.npz")

    notebook_path = PART3_NOTEBOOK or find_notebook("channel_alignment")
    if notebook_path:
        print(f"  Part 3: Loading from {notebook_path}")
        namespace = {
            'torch': torch,
            'np': np,
            'numpy': np,
        }
        PART3_NAMESPACE = extract_functions_from_notebook(notebook_path, namespace)
    else:
        print("  Part 3: No notebook found")


def get_part3_func(name):
    return PART3_NAMESPACE.get(name)


class TestPart3NCC(unittest.TestCase):
    """Part 3: Tests for normalized cross-correlation (9 points)."""

    @classmethod
    def setUpClass(cls):
        load_part3_functions()

    def test_ncc_identical_images(self):
        """[3 pts] NCC of identical images equals 1."""
        func = get_part3_func('normalized_cross_correlation')
        if func is None:
            self.skipTest("normalized_cross_correlation not implemented")

        img = torch.from_numpy(PART3_DATA['ncc1_img'])
        expected = float(PART3_DATA['ncc1_expected'])

        result = func(img, img)

        self.assertAlmostEqual(result.item(), expected, places=5,
                               msg=f"Expected {expected}, got {result.item()}")

    def test_ncc_negated_images(self):
        """[3 pts] NCC of negated images equals -1."""
        func = get_part3_func('normalized_cross_correlation')
        if func is None:
            self.skipTest("normalized_cross_correlation not implemented")

        img = torch.from_numpy(PART3_DATA['ncc2_img'])
        expected = float(PART3_DATA['ncc2_expected'])

        result = func(img, -img)

        self.assertAlmostEqual(result.item(), expected, places=5,
                               msg=f"Expected {expected}, got {result.item()}")

    def test_ncc_scale_invariance(self):
        """[3 pts] NCC is invariant to scaling."""
        func = get_part3_func('normalized_cross_correlation')
        if func is None:
            self.skipTest("normalized_cross_correlation not implemented")

        img = torch.from_numpy(PART3_DATA['ncc3_img'])
        scale = float(PART3_DATA['ncc3_scale'])
        expected = float(PART3_DATA['ncc3_expected'])

        result = func(img, img * scale)

        self.assertAlmostEqual(result.item(), expected, places=5,
                               msg=f"Expected {expected}, got {result.item()}")


class TestPart3WindowSearch(unittest.TestCase):
    """Part 3: Tests for window search (12 points)."""

    @classmethod
    def setUpClass(cls):
        load_part3_functions()

    def test_window_search_no_offset(self):
        """[4 pts] Window search finds zero offset for identical images."""
        func = get_part3_func('window_search')
        if func is None:
            self.skipTest("window_search not implemented")

        img = torch.from_numpy(PART3_DATA['ws1_img'])
        radius = int(PART3_DATA['ws1_radius'])
        expected = (int(PART3_DATA['ws1_expected_i']), int(PART3_DATA['ws1_expected_j']))

        result = func(img, img, window_radius=radius)

        self.assertEqual(result, expected,
                         f"Expected offset {expected}, got {result}")

    def test_window_search_horizontal_shift(self):
        """[4 pts] Window search finds horizontal shift."""
        func = get_part3_func('window_search')
        if func is None:
            self.skipTest("window_search not implemented")

        img = torch.from_numpy(PART3_DATA['ws2_img'])
        shifted = torch.from_numpy(PART3_DATA['ws2_shifted'])
        radius = int(PART3_DATA['ws2_radius'])
        expected = (int(PART3_DATA['ws2_expected_i']), int(PART3_DATA['ws2_expected_j']))

        result = func(img, shifted, window_radius=radius)

        self.assertEqual(result, expected,
                         f"Expected offset {expected}, got {result}")

    def test_window_search_diagonal_shift(self):
        """[4 pts] Window search finds diagonal shift."""
        func = get_part3_func('window_search')
        if func is None:
            self.skipTest("window_search not implemented")

        img = torch.from_numpy(PART3_DATA['ws3_img'])
        shifted = torch.from_numpy(PART3_DATA['ws3_shifted'])
        radius = int(PART3_DATA['ws3_radius'])
        expected = (int(PART3_DATA['ws3_expected_i']), int(PART3_DATA['ws3_expected_j']))

        result = func(img, shifted, window_radius=radius)

        self.assertEqual(result, expected,
                         f"Expected offset {expected}, got {result}")


class TestPart3RecursiveSearch(unittest.TestCase):
    """Part 3: Tests for recursive search (8 points)."""

    @classmethod
    def setUpClass(cls):
        load_part3_functions()

    def test_recursive_search_no_offset(self):
        """[4 pts] Recursive search finds zero offset."""
        func = get_part3_func('window_search_recursive')
        if func is None:
            self.skipTest("window_search_recursive not implemented")

        img = torch.from_numpy(PART3_DATA['rs1_img'])
        radius = int(PART3_DATA['rs1_radius'])
        levels = int(PART3_DATA['rs1_levels'])
        expected = (int(PART3_DATA['rs1_expected_i']), int(PART3_DATA['rs1_expected_j']))

        result = func(img, img, window_radius=radius, levels=levels)

        self.assertEqual(result, expected,
                         f"Expected offset {expected}, got {result}")

    def test_recursive_search_small_shift(self):
        """[4 pts] Recursive search finds small shift."""
        func = get_part3_func('window_search_recursive')
        if func is None:
            self.skipTest("window_search_recursive not implemented")

        img = torch.from_numpy(PART3_DATA['rs2_img'])
        shifted = torch.from_numpy(PART3_DATA['rs2_shifted'])
        radius = int(PART3_DATA['rs2_radius'])
        levels = int(PART3_DATA['rs2_levels'])
        expected = (int(PART3_DATA['rs2_expected_i']), int(PART3_DATA['rs2_expected_j']))

        result = func(img, shifted, window_radius=radius, levels=levels)

        self.assertEqual(result, expected,
                         f"Expected offset {expected}, got {result}")


class TestPart3TotalGrad(unittest.TestCase):
    """Part 3: Tests for gradient computation (5 points)."""

    @classmethod
    def setUpClass(cls):
        load_part3_functions()

    def test_grad_output_shape(self):
        """[2 pts] Gradient output has same shape as input."""
        func = get_part3_func('total_grad')
        if func is None:
            self.skipTest("total_grad not implemented")

        img = torch.from_numpy(PART3_DATA['grad1_img'])
        expected = torch.from_numpy(PART3_DATA['grad1_expected'])

        result = func(img)

        self.assertEqual(result.shape, expected.shape,
                         f"Expected shape {expected.shape}, got {result.shape}")
        self.assertTrue(torch.allclose(result, expected, atol=1e-6),
                        "Gradient values don't match expected")

    def test_grad_constant_image(self):
        """[2 pts] Gradient of constant image is zero."""
        func = get_part3_func('total_grad')
        if func is None:
            self.skipTest("total_grad not implemented")

        img = torch.from_numpy(PART3_DATA['grad2_img'])
        expected = torch.from_numpy(PART3_DATA['grad2_expected'])

        result = func(img)

        self.assertTrue(torch.allclose(result, expected, atol=1e-6),
                        f"Gradient of constant image should be zero")

    def test_grad_non_negative(self):
        """[1 pt] Gradient magnitude is non-negative."""
        func = get_part3_func('total_grad')
        if func is None:
            self.skipTest("total_grad not implemented")

        img = torch.from_numpy(PART3_DATA['grad3_img'])
        expected = torch.from_numpy(PART3_DATA['grad3_expected'])

        result = func(img)

        self.assertTrue(torch.all(result >= 0),
                        "Gradient magnitude should be non-negative")
        self.assertTrue(torch.allclose(result, expected, atol=1e-6),
                        "Gradient values don't match expected")


# ============================================================================
# Main
# ============================================================================

def run_tests(parts=None):
    """Run tests for specified parts."""
    print("=" * 70)
    print("Local Test Suite - 6.8300 Advances in Computer Vision")
    print("=" * 70)
    print("\nPoint breakdown (90 total):")
    print("  Part 1: Image Formation      - 28 points")
    print("  Part 2: Motion Magnification - 30 points")
    print("  Part 3: Channel Alignment    - 32 points")
    print("\nTests compare against pre-computed expected outputs.\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    if parts is None or 1 in parts:
        if HAS_TORCH:
            suite.addTests(loader.loadTestsFromTestCase(TestPart1Homogenize))
            suite.addTests(loader.loadTestsFromTestCase(TestPart1Transforms))
            suite.addTests(loader.loadTestsFromTestCase(TestPart1Projection))
            suite.addTests(loader.loadTestsFromTestCase(TestPart1Rendering))
        else:
            print("Part 1: Skipped (torch not available)")

    if parts is None or 2 in parts:
        suite.addTests(loader.loadTestsFromTestCase(TestPart2GlobalMagnification))
        suite.addTests(loader.loadTestsFromTestCase(TestPart2GlobalQuestion))
        suite.addTests(loader.loadTestsFromTestCase(TestPart2LocalMagnification))
        suite.addTests(loader.loadTestsFromTestCase(TestPart2VideoMagnification))

    if parts is None or 3 in parts:
        if HAS_TORCH:
            suite.addTests(loader.loadTestsFromTestCase(TestPart3NCC))
            suite.addTests(loader.loadTestsFromTestCase(TestPart3WindowSearch))
            suite.addTests(loader.loadTestsFromTestCase(TestPart3RecursiveSearch))
            suite.addTests(loader.loadTestsFromTestCase(TestPart3TotalGrad))
        else:
            print("Part 3: Skipped (torch not available)")

    print()
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    passed = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed}/{result.testsRun} tests passed")
    if result.failures:
        print(f"         {len(result.failures)} failures")
    if result.errors:
        print(f"         {len(result.errors)} errors")
    if result.skipped:
        print(f"         {len(result.skipped)} skipped")
    print("=" * 70)

    if result.wasSuccessful():
        print("\nAll tests passed! Your implementation appears correct.")
    else:
        print("\nSome tests failed. Review the errors above.")

    return result.wasSuccessful()


def main():
    global PART1_NOTEBOOK, PART2_NOTEBOOK, PART3_NOTEBOOK

    parser = argparse.ArgumentParser(
        description='Local test suite (90 points total)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test_all_local.py
    python test_all_local.py --part1 1_image_formation_solutions.ipynb
    python test_all_local.py --part 1 2  # Only test parts 1 and 2
"""
    )
    parser.add_argument('--part1', help='Path to Part 1 notebook')
    parser.add_argument('--part2', help='Path to Part 2 notebook')
    parser.add_argument('--part3', help='Path to Part 3 notebook')
    parser.add_argument('--part', nargs='+', type=int, choices=[1, 2, 3],
                        help='Which parts to test (default: all)')
    args = parser.parse_args()

    if args.part1:
        PART1_NOTEBOOK = args.part1
    if args.part2:
        PART2_NOTEBOOK = args.part2
    if args.part3:
        PART3_NOTEBOOK = args.part3

    success = run_tests(args.part)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
