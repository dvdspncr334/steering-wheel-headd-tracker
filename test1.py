"""Webcam head tracking -> mouse look (Windows).

Install:  pip install mediapipe==0.10.21 opencv-python numpy mss
Download https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
and put face_landmarker.task beside this script.
Run:      python test1.py

F9  = calibrate and turn on / turn off
F10 = quit

Set REGION to a textured, mostly stationary part of the cockpit.
Screen correction pauses when there are not enough reliable feature matches.
Fast head turns get less smoothing and a higher movement limit.

Privacy: this script collects and sends nothing. Camera frames and screen
captures are processed in memory and not saved (unless SAVE_DEBUG_IMAGE
is on). The MediaPipe library it uses has its own metrics reporting.
"""
import ctypes
import math
import os
import time
from ctypes import wintypes

import cv2
import mediapipe as mp
import mss
import numpy as np

# ---------------- settings ----------------
CAMERA_INDEX = 0
SENS_X = 6.0            # mouse counts per degree of head turn
SENS_Y = 4.0            # mouse counts per degree of head tilt
DEADZONE = 1.0           # degrees ignored at center (lower = more sensitive)
FORWARD_ZONE = 5.0       # coming back inside this counts as returning home
STILL_MOVE = 1.5         # degrees of jitter still counted as holding still
STILL_TIME = 0.2         # seconds held still, facing forward, before recentering
SMOOTH_STILL = 0.12      # lower = less jitter on small movements
SMOOTH_MOVING = 0.55     # higher = less lag on big movements
SMOOTH_FAST = 0.85       # less smoothing during fast head turns
FAST_HEAD_SPEED = 180.0  # degrees/second for maximum fast-turn response
USE_BOOST = False        # True = faster turning past BOOST_START
BOOST_START = 18.0       # head turn (degrees) where the boost begins
BOOST_RIGHT = 6.0        # speed multiplier looking right (1 = off)
BOOST_LEFT = 4.5         # speed multiplier looking left (1 = off)
INVERT_X = False
INVERT_Y = False
HOLD_RIGHT_CLICK = True  # hold right mouse button while tracking is on

ADAPT = 0.002            # slowly relearns forward (0 = never)
MODE = "relative"         # or "relative" (see notes)
RECENTER_SCANCODE = 0x4C  # game's center-camera key (numpad 5); None = off
GAME_TITLES = ("beamng", "city car")  # key is only sent to these windows
LIMIT_X = 1500           # most mouse counts left/right from home
LIMIT_Y = 600            # most mouse counts up/down from home
RETURN_STEP = 50         # counts per frame heading home (lower = gentler)
# Select a mostly stationary part of the cockpit, as fractions of the screen.
REGION = (0.38, 0.55, 0.62, 0.72)   # left, top, right, bottom
SEARCH = 0.2             # how far (fraction of screen) to look for the dash
MIN_FEATURES = 8         # minimum agreeing cockpit features
MIN_FEATURE_CELLS = 3    # features must cover this many parts of REGION
GLIDE = 0.6              # share of the measured error to correct each time
MAX_NUDGE = 2            # most mouse counts per frame while gliding
HOLD_WITHIN = 6          # screen pixels of error that count as lined up
SNAP_OVER = 60           # screen pixels off that snaps instead of gliding
SNAP_CHECKS = 5          # consistent checks in a row before snapping
SNAP_TOLERANCE = 20      # maximum error change from first snap check (pixels)
MAX_SNAPS = 3            # give up until you move, if snapping doesn't help
MAX_STEP = 50            # most mouse counts per frame while tracking
FAST_MAX_STEP = 120      # larger limit during fast head turns
USE_SCREEN_MATCH = True  # False = turn picture correction off
SAVE_DEBUG_IMAGE = False # True = write reference.png for troubleshooting
CALIBRATE_SECONDS = 1.5  # look straight ahead during this
# ------------------------------------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "face_landmarker.task")

MOVE, RIGHT_DOWN, RIGHT_UP = 0x0001, 0x0008, 0x0010
VK_F9, VK_F10 = 0x78, 0x79


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


user32 = ctypes.WinDLL("user32", use_last_error=True)


def mouse(flags, dx=0, dy=0):
    """Send raw relative mouse input, which games can read."""
    event = INPUT(type=0)
    event.mi = MOUSEINPUT(dx, dy, 0, flags, 0, 0)
    user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))


def game_focused():
    title = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(user32.GetForegroundWindow(), title, 256)
    return any(name in title.value.lower() for name in GAME_TITLES)


def tap_key(scan):
    """Press and release a key by scan code."""
    for flags in (0x0008, 0x0008 | 0x0002):   # down, then up
        event = INPUT(type=1)
        event.ki = KEYBDINPUT(0, scan, flags, 0, 0)
        user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))
        time.sleep(0.05)


def grab_screen(sct):
    """Half-size grayscale picture of the main screen."""
    shot = np.array(sct.grab(sct.monitors[1]))
    gray = cv2.cvtColor(shot, cv2.COLOR_BGRA2GRAY)
    return cv2.resize(gray, None, fx=0.5, fy=0.5)


def save_reference(screen):
    h, w = screen.shape
    x1, y1 = int(w * REGION[0]), int(h * REGION[1])
    x2, y2 = int(w * REGION[2]), int(h * REGION[3])
    if SAVE_DEBUG_IMAGE:
        cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "reference.png"), screen[y1:y2, x1:x2])
    mask = np.zeros(screen.shape, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    detector = cv2.ORB_create(nfeatures=1500, edgeThreshold=15, fastThreshold=12)
    keypoints, descriptors = detector.detectAndCompute(screen, mask)
    if descriptors is None or len(keypoints) < MIN_FEATURES:
        print("Not enough cockpit features. Adjust REGION and recalibrate.")
        return None
    points = np.float32([keypoint.pt for keypoint in keypoints])
    if feature_cells(points, (x1, y1, x2, y2)) < MIN_FEATURE_CELLS:
        print("Cockpit features are too close together. Adjust REGION and recalibrate.")
        return None
    return points, descriptors, (x1, y1, x2, y2), screen.shape


def feature_cells(points, bounds):
    x1, y1, x2, y2 = bounds
    columns = np.clip(((points[:, 0] - x1) * 3 / (x2 - x1)).astype(int), 0, 2)
    rows = np.clip(((points[:, 1] - y1) * 2 / (y2 - y1)).astype(int), 0, 1)
    return len(set(zip(columns, rows)))


def find_error(screen, reference):
    """Estimate cockpit displacement in full-size screen pixels, or None."""
    points, descriptors, bounds, original_shape = reference
    if screen.shape != original_shape:
        return None
    x1, y1, x2, y2 = bounds
    pad_x = int(screen.shape[1] * SEARCH)
    pad_y = int(screen.shape[0] * SEARCH)
    mask = np.zeros(screen.shape, dtype=np.uint8)
    mask[max(y1 - pad_y, 0):min(y2 + pad_y, screen.shape[0]),
         max(x1 - pad_x, 0):min(x2 + pad_x, screen.shape[1])] = 255
    detector = cv2.ORB_create(nfeatures=1500, edgeThreshold=15, fastThreshold=12)
    keypoints, current_descriptors = detector.detectAndCompute(screen, mask)
    if current_descriptors is None or len(current_descriptors) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors, current_descriptors, k=2)
    candidates = sorted((pair[0] for pair in pairs
                         if len(pair) == 2 and pair[0].distance < 64
                         and pair[0].distance < 0.75 * pair[1].distance),
                        key=lambda match: match.distance)
    matches, used = [], set()
    for match in candidates:
        if match.trainIdx not in used:
            matches.append(match)
            used.add(match.trainIdx)
    if len(matches) < MIN_FEATURES:
        return None
    source = np.float32([points[match.queryIdx] for match in matches])
    target = np.float32([keypoints[match.trainIdx].pt for match in matches])
    transform, inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if transform is None or inliers is None:
        return None
    inliers = inliers.ravel().astype(bool)
    if (inliers.sum() < MIN_FEATURES or inliers.mean() < 0.6
            or feature_cells(source[inliers], bounds) < MIN_FEATURE_CELLS):
        return None
    scale = np.hypot(transform[0, 0], transform[1, 0])
    if not 0.8 <= scale <= 1.25:
        return None
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    displacement = transform[:, :2] @ center + transform[:, 2] - center
    if abs(displacement[0]) > pad_x or abs(displacement[1]) > pad_y:
        return None
    return displacement * 2


def measure(sct, reference, axis):
    """Screen pixels the dash moves per mouse count (0 if unknown)."""
    for counts in (10, 20, 40, 80):
        step = [0, 0]
        step[axis] = counts
        mouse(MOVE, step[0], step[1])
        time.sleep(0.35)
        found = find_error(grab_screen(sct), reference)
        mouse(MOVE, -step[0], -step[1])
        time.sleep(0.35)
        if found is not None and abs(found[axis]) >= 20:
            return found[axis] / counts
    return 0.0


def return_home(sct, reference, ppc):
    """After the test movement, steer back until the dash lines up."""
    for _ in range(12):
        found = find_error(grab_screen(sct), reference)
        if found is None or abs(found[0]) <= HOLD_WITHIN:
            break
        counts = -found[0] / ppc * 0.7
        mouse(MOVE, int(round(counts)) or int(math.copysign(1, counts)), 0)
        time.sleep(0.2)


def calibrate_screen(sct):
    if not USE_SCREEN_MATCH:
        return None, np.zeros(2)
    reference = save_reference(grab_screen(sct))
    if reference is None:
        print("Screen correction is disabled until recalibration.")
        return None, np.zeros(2)
    across = measure(sct, reference, 0)
    ppc = np.array([across, across])  # assume up/down has the same sensitivity
    if across:
        return_home(sct, reference, across)
    print("Pixels per mouse count:", ppc.round(2))
    if not ppc.all():
        print("Could not measure movement. Screen correction is disabled; "
              "adjust REGION and recalibrate.")
    return reference, ppc


def update_snap_checks(diff, previous, count):
    if diff is None or np.abs(diff).max() <= SNAP_OVER:
        return 0, None
    if previous is None or np.abs(diff - previous).max() > SNAP_TOLERANCE:
        return 1, diff.copy()
    return count + 1, previous


def pressed(vk, state={}):
    """True once per key press, even when the game has focus."""
    down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
    was = state.get(vk, False)
    state[vk] = down
    return down and not was


def head_angles(matrix):
    """Return (look right, look down) in degrees."""
    forward = np.array(matrix)[:3, 2]
    forward = forward / np.linalg.norm(forward)
    yaw = math.degrees(math.atan2(forward[0], forward[2]))
    pitch = math.degrees(math.asin(float(np.clip(forward[1], -1, 1))))
    return -yaw, -pitch


def apply_deadzone(angles):
    """Round soft zone, so neither axis locks and nothing jumps."""
    size = float(np.hypot(*angles))
    if size <= DEADZONE:
        return np.zeros(2)
    return angles * ((size - DEADZONE) / size)


def tracking_response(raw, previous, elapsed, offset, smooth):
    speed = 0.0
    if previous is not None and 0 < elapsed <= 0.25:
        speed = float(np.hypot(*(raw - previous))) / elapsed
    fast = min(speed / FAST_HEAD_SPEED, 1.0)
    lag = min(float(np.hypot(*(offset - smooth))) / 8.0, 1.0)
    alpha = max(SMOOTH_STILL + (SMOOTH_MOVING - SMOOTH_STILL) * lag,
                SMOOTH_STILL + (SMOOTH_FAST - SMOOTH_STILL) * fast)
    max_step = round(MAX_STEP + (FAST_MAX_STEP - MAX_STEP) * fast)
    return_step = round(RETURN_STEP + (FAST_MAX_STEP - RETURN_STEP) * fast)
    return alpha, max_step, return_step


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("face_landmarker.task is missing. Download it from "
                         "https://storage.googleapis.com/mediapipe-models/"
                         "face_landmarker/face_landmarker/float16/1/"
                         "face_landmarker.task and put it beside this script.")

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True)

    cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cam.isOpened():
        raise SystemExit("Could not open camera. Try CAMERA_INDEX = 1.")

    active = False
    samples = None              # list while calibrating
    started = 0.0
    center = None
    smooth = np.zeros(2)
    sent = np.zeros(2, dtype=int)
    last_ms = 0
    anchor, anchor_time = None, 0.0
    reference, last_fix = None, 0.0
    ppc = np.zeros(2)           # screen pixels per mouse count
    game_window = None
    pending = np.zeros(2)       # correction still to be applied
    bad_checks, snaps = 0, 0
    snap_error = None
    screen_status = "OFF"
    previous_raw, previous_time = None, 0.0
    sct = getattr(mss, "MSS", mss.mss)()
    mid = np.array([user32.GetSystemMetrics(0) // 2,
                    user32.GetSystemMetrics(1) // 2])
    print("F9 = calibrate + on / off, F10 = quit")

    def move_to(target):
        """Put the mouse at this offset from the middle."""
        if MODE == "absolute":
            user32.SetCursorPos(int(mid[0] + target[0]), int(mid[1] + target[1]))
        else:
            dx, dy = target - sent
            if dx or dy:
                mouse(MOVE, int(dx), int(dy))
        sent[:] = target

    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = cam.read()
                if not ok:
                    print("Camera stopped sending frames.")
                    break

                last_ms = max(last_ms + 1, int(time.monotonic() * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = tracker.detect_for_video(image, last_ms)
                raw = None
                resting = False
                if result.facial_transformation_matrixes:
                    raw = np.array(head_angles(
                        result.facial_transformation_matrixes[0]))

                if pressed(VK_F10):
                    break
                if pressed(VK_F9):
                    if active or samples is not None:
                        if active and HOLD_RIGHT_CLICK:
                            mouse(RIGHT_UP)
                        active, samples = False, None
                        screen_status = "OFF"
                        print("OFF")
                    else:
                        user32.SetCursorPos(int(mid[0]), int(mid[1]))
                        samples, started = [], time.monotonic()
                        print("Calibrating, look straight ahead...")

                if samples is not None:
                    if raw is not None:
                        samples.append(raw)
                    if (time.monotonic() - started >= CALIBRATE_SECONDS
                            and len(samples) >= 10):
                        center = np.median(samples, axis=0)
                        samples, active = None, True
                        smooth[:] = 0
                        sent[:] = 0
                        anchor, anchor_time = None, 0.0
                        previous_raw, previous_time = None, 0.0
                        pending[:] = 0
                        bad_checks, snaps, snap_error = 0, 0, None
                        last_fix = 0.0
                        user32.SetCursorPos(int(mid[0]), int(mid[1]))
                        if RECENTER_SCANCODE is not None and game_focused():
                            tap_key(RECENTER_SCANCODE)
                        if HOLD_RIGHT_CLICK:
                            mouse(RIGHT_DOWN)
                        game_window = user32.GetForegroundWindow()
                        if USE_SCREEN_MATCH:
                            time.sleep(0.5)   # let the camera settle
                        reference, ppc = calibrate_screen(sct)
                        screen_status = "WAITING" if reference is not None and ppc.all() else "OFF"
                        print("ON")

                if active and raw is not None:
                    offset = raw - center
                    # holding still? jitter inside STILL_MOVE doesn't count
                    if anchor is None or np.hypot(*(raw - anchor)) > STILL_MOVE:
                        anchor, anchor_time = raw, time.monotonic()
                    resting = (time.monotonic() - anchor_time >= STILL_TIME
                               and np.hypot(*(raw - center)) < FORWARD_ZONE)
                    now = time.monotonic()
                    alpha, max_step, return_step = tracking_response(
                        raw, previous_raw, now - previous_time, offset, smooth)
                    previous_raw, previous_time = raw.copy(), now
                    smooth += alpha * (offset - smooth)
                    if float(np.hypot(*offset)) < DEADZONE:
                        center = center + ADAPT * offset

                    scale = np.array([SENS_X * (-1 if INVERT_X else 1),
                                      SENS_Y * (-1 if INVERT_Y else 1)])
                    turned = apply_deadzone(smooth)
                    # extra left/right turn past BOOST_START, to see behind
                    extra = max(abs(smooth[0]) - BOOST_START, 0.0) * ((BOOST_RIGHT if smooth[0] > 0 else BOOST_LEFT) - 1)
                    if USE_BOOST:
                        turned[0] += math.copysign(extra, smooth[0])
                    target = np.round(turned * scale).astype(int)
                    # never push past the camera's stops
                    limit = np.array([LIMIT_X, LIMIT_Y])
                    target = np.clip(target, -limit, limit)
                    # ease back toward home instead of jumping
                    returning = np.abs(target) < np.abs(sent)
                    step = target - sent
                    step[returning] = np.clip(step[returning],
                                              -return_step, return_step)
                    move_to(sent + np.clip(step, -max_step, max_step))

                    # head still and near forward: glide the view into line
                    if (USE_SCREEN_MATCH and reference is not None and ppc.all() and resting
                            and user32.GetForegroundWindow() == game_window):
                        if np.abs(pending).max() >= 1:
                            # a little every frame, so it doesn't pulse
                            move = np.clip(np.round(pending * 0.3),
                                           -MAX_NUDGE, MAX_NUDGE)
                            move = np.where((move == 0) & (np.abs(pending) >= 1),
                                            np.sign(pending), move)
                            mouse(MOVE, int(move[0]), int(move[1]))
                            pending -= move
                            last_fix = max(last_fix, time.monotonic())
                        elif time.monotonic() - last_fix > 0.12:
                            last_fix = time.monotonic()
                            found = find_error(grab_screen(sct), reference)
                            screen_status = "NO MATCH" if found is None else "MATCHED"
                            diff = None if found is None else found - sent * ppc
                            bad_checks, snap_error = update_snap_checks(
                                diff, snap_error, bad_checks)
                            if diff is not None:
                                off_by = np.abs(diff).max()
                                if off_by <= SNAP_OVER:
                                    snaps = 0
                            if (bad_checks >= SNAP_CHECKS and snaps < MAX_SNAPS
                                    and RECENTER_SCANCODE is not None
                                    and game_focused()):
                                print("Snapping: pressing center key")
                                snaps, bad_checks = snaps + 1, 0
                                snap_error = None
                                tap_key(RECENTER_SCANCODE)
                                center = raw.copy()
                                smooth[:] = 0
                                sent[:] = 0
                                last_fix = time.monotonic() + 0.3
                            elif diff is not None and off_by <= SNAP_OVER:
                                off = np.abs(diff) > np.maximum(HOLD_WITHIN, np.abs(ppc))
                                pending = np.where(off, -diff / ppc * GLIDE, 0.0)
                                if off.any():
                                    print("Gliding, off by", diff.round())
                    else:
                        pending = np.zeros(2)
                        bad_checks = 0
                        snap_error = None
                        if not resting:
                            snaps = 0

                if not resting:
                    pending[:] = 0
                    bad_checks, snap_error = 0, None

                if raw is None:
                    previous_raw, previous_time = None, 0.0

                view = cv2.flip(frame, 1)
                status = ("NO FACE" if raw is None else
                          "CALIBRATING" if samples is not None else
                          "ON" if active else "OFF")
                cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)
                alignment = screen_status
                if (active and screen_status != "OFF"
                        and (not resting or user32.GetForegroundWindow() != game_window)):
                    alignment = "PAUSED"
                cv2.putText(view, f"ALIGNMENT: {alignment}", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if raw is not None and center is not None:
                    turn = raw - center
                    label = ("FORWARD" if np.hypot(*turn) <= FORWARD_ZONE
                             else "LOOKING AWAY")
                    cv2.putText(view, f"{label} {turn[0]:+.0f} {turn[1]:+.0f}",
                                (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 255), 2)
                cv2.imshow("Head Look", view)
                cv2.waitKey(1)
    finally:
        if active and HOLD_RIGHT_CLICK:
            mouse(RIGHT_UP)
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()