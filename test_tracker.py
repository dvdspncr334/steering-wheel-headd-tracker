import ctypes
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np


spec = importlib.util.spec_from_file_location("head_tracker", Path(__file__).with_name("test1.py"))
tracker = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, {"mediapipe": mock.MagicMock(),
                                  "mss": mock.MagicMock()}):
    with mock.patch.object(ctypes, "WinDLL", create=True):
        spec.loader.exec_module(tracker)


class ScreenCalibrationTests(unittest.TestCase):
    def test_disabled_calibration_does_not_capture_or_move(self):
        with mock.patch.object(tracker, "USE_SCREEN_MATCH", False), \
             mock.patch.object(tracker, "grab_screen") as grab, \
             mock.patch.object(tracker, "measure") as measure, \
             mock.patch.object(tracker, "return_home") as return_home:
            reference, ppc = tracker.calibrate_screen(mock.sentinel.screen)

        self.assertIsNone(reference)
        np.testing.assert_array_equal(ppc, [0, 0])
        grab.assert_not_called()
        measure.assert_not_called()
        return_home.assert_not_called()

    def test_enabled_calibration_measures_and_returns_home(self):
        with mock.patch.object(tracker, "USE_SCREEN_MATCH", True), \
             mock.patch.object(tracker, "grab_screen", return_value=mock.sentinel.image), \
             mock.patch.object(tracker, "save_reference", return_value=mock.sentinel.reference), \
             mock.patch.object(tracker, "measure", return_value=-2.0) as measure, \
             mock.patch.object(tracker, "return_home") as return_home:
            reference, ppc = tracker.calibrate_screen(mock.sentinel.screen)

        self.assertIs(reference, mock.sentinel.reference)
        np.testing.assert_array_equal(ppc, [-2, -2])
        measure.assert_called_once_with(mock.sentinel.screen, reference, 0)
        return_home.assert_called_once_with(mock.sentinel.screen, reference, -2.0)

    def test_failed_measurement_disables_correction(self):
        with mock.patch.object(tracker, "USE_SCREEN_MATCH", True), \
             mock.patch.object(tracker, "grab_screen"), \
             mock.patch.object(tracker, "save_reference"), \
             mock.patch.object(tracker, "measure", return_value=0), \
             mock.patch.object(tracker, "return_home") as return_home:
            _, ppc = tracker.calibrate_screen(mock.sentinel.screen)

        np.testing.assert_array_equal(ppc, [0, 0])
        return_home.assert_not_called()

    def test_featureless_reference_skips_test_movement(self):
        with mock.patch.object(tracker, "USE_SCREEN_MATCH", True), \
             mock.patch.object(tracker, "grab_screen"), \
             mock.patch.object(tracker, "save_reference", return_value=None), \
             mock.patch.object(tracker, "measure") as measure:
            reference, ppc = tracker.calibrate_screen(mock.sentinel.screen)

        self.assertIsNone(reference)
        np.testing.assert_array_equal(ppc, [0, 0])
        measure.assert_not_called()


class FeatureMatchingTests(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(42)
        self.screen = np.zeros((480, 640), dtype=np.uint8)
        # Distinct textured areas spread across the configured cockpit region.
        self.screen[264:345, 243:397] = random.integers(
            0, 256, (81, 154), dtype=np.uint8)
        self.reference = tracker.save_reference(self.screen)
        self.assertIsNotNone(self.reference)

    def test_matches_multiple_features_after_translation(self):
        matrix = np.float32([[1, 0, 18], [0, 1, -12]])
        shifted = cv2.warpAffine(self.screen, matrix, (640, 480))
        error = tracker.find_error(shifted, self.reference)
        self.assertIsNotNone(error)
        np.testing.assert_allclose(error, [36, -24], atol=3)

    def test_matches_despite_partial_occlusion(self):
        matrix = np.float32([[1, 0, 12], [0, 1, 8]])
        shifted = cv2.warpAffine(self.screen, matrix, (640, 480))
        shifted[272:315, 255:300] = 0
        error = tracker.find_error(shifted, self.reference)
        self.assertIsNotNone(error)
        np.testing.assert_allclose(error, [24, 16], atol=4)

    def test_missing_or_changed_reference_is_not_a_match(self):
        self.assertIsNone(tracker.find_error(np.zeros_like(self.screen), self.reference))
        self.assertIsNone(tracker.find_error(self.screen[:400], self.reference))
        random = np.random.default_rng(99)
        unrelated = random.integers(0, 256, self.screen.shape, dtype=np.uint8)
        self.assertIsNone(tracker.find_error(unrelated, self.reference))

    def test_featureless_reference_is_rejected(self):
        self.assertIsNone(tracker.save_reference(np.zeros_like(self.screen)))


class TrackingResponseTests(unittest.TestCase):
    def test_fast_turn_increases_response_and_step_limit(self):
        still = tracker.tracking_response(np.array([0., 0.]), np.array([0., 0.]),
                                          0.1, np.zeros(2), np.zeros(2))
        fast = tracker.tracking_response(np.array([18., 0.]), np.array([0., 0.]),
                                         0.1, np.zeros(2), np.zeros(2))
        self.assertEqual(still, (tracker.SMOOTH_STILL, tracker.MAX_STEP, tracker.RETURN_STEP))
        self.assertAlmostEqual(fast[0], tracker.SMOOTH_FAST)
        self.assertEqual(fast[1:], (tracker.FAST_MAX_STEP, tracker.FAST_MAX_STEP))

    def test_lost_face_or_long_gap_does_not_create_speed_spike(self):
        raw = np.array([30., 0.])
        for previous, elapsed in ((None, 0.1), (np.zeros(2), 1.0)):
            alpha, step, return_step = tracker.tracking_response(
                raw, previous, elapsed, np.zeros(2), np.zeros(2))
            self.assertEqual(alpha, tracker.SMOOTH_STILL)
            self.assertEqual((step, return_step), (tracker.MAX_STEP, tracker.RETURN_STEP))


class SnapChecksTests(unittest.TestCase):
    def test_only_consistent_large_errors_accumulate(self):
        count, previous = 0, None
        for error in ([80, 0], [82, 2], [79, 3], [81, 2], [80, 1]):
            count, previous = tracker.update_snap_checks(np.array(error), previous, count)
        self.assertEqual(count, tracker.SNAP_CHECKS)

    def test_missing_or_small_match_resets_checks(self):
        for error in (None, np.array([10, 0])):
            count, previous = tracker.update_snap_checks(error, np.array([80, 0]), 3)
            self.assertEqual(count, 0)
            self.assertIsNone(previous)

    def test_unstable_match_restarts_checks(self):
        count, previous = tracker.update_snap_checks(np.array([-80, 0]), np.array([80, 0]), 3)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(previous, [-80, 0])

    def test_slowly_drifting_match_restarts_checks(self):
        count, previous = 0, None
        for error in ([80, 0], [90, 0], [100, 0], [110, 0]):
            count, previous = tracker.update_snap_checks(np.array(error), previous, count)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(previous, [110, 0])


if __name__ == "__main__":
    unittest.main()
