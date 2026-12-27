import ctypes
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np


spec = importlib.util.spec_from_file_location("head_tracker", Path(__file__).with_name("test1.py"))
tracker = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, {"cv2": mock.MagicMock(),
                                  "mediapipe": mock.MagicMock(),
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
