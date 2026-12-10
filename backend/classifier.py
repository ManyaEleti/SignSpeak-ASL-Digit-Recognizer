"""
SignSpeak - ASL Digit Classifier
Rule-based classifier using 21 MediaPipe hand landmarks.
No neural network — runs in <2ms per frame.
"""

import numpy as np

# ASL digit rules: (finger_states, thumb_index_dist_range, index_pinky_spread_range)
# finger_states: [thumb, index, middle, ring, pinky] — 1=extended, 0=curled
# Ranges are normalized (0.0–1.0) relative to hand bounding box diagonal

ASL_DIGIT_RULES = {
    0: {"fingers": [0, 1, 1, 1, 1], "thumb_index": (0.10, 0.35), "spread": (0.25, 0.60)},
    1: {"fingers": [0, 1, 0, 0, 0], "thumb_index": (0.10, 0.50), "spread": (0.00, 0.30)},
    2: {"fingers": [0, 1, 1, 0, 0], "thumb_index": (0.10, 0.50), "spread": (0.10, 0.45)},
    3: {"fingers": [1, 1, 1, 0, 0], "thumb_index": (0.10, 0.45), "spread": (0.10, 0.45)},
    4: {"fingers": [0, 1, 1, 1, 1], "thumb_index": (0.30, 0.70), "spread": (0.30, 0.70)},
    5: {"fingers": [1, 1, 1, 1, 1], "thumb_index": (0.30, 0.80), "spread": (0.35, 0.80)},
    6: {"fingers": [1, 1, 1, 1, 0], "thumb_index": (0.10, 0.50), "spread": (0.25, 0.65)},
    7: {"fingers": [1, 1, 1, 0, 1], "thumb_index": (0.10, 0.50), "spread": (0.25, 0.65)},
    8: {"fingers": [1, 1, 0, 1, 1], "thumb_index": (0.10, 0.50), "spread": (0.25, 0.65)},
    9: {"fingers": [1, 1, 0, 0, 0], "thumb_index": (0.05, 0.30), "spread": (0.00, 0.30)},
}

# MediaPipe landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def landmarks_to_array(hand_landmarks) -> np.ndarray:
    """Convert MediaPipe hand landmarks to (21, 3) numpy array."""
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])


def normalize_landmarks(lms: np.ndarray, is_left: bool = False) -> np.ndarray:
    """
    Normalize landmarks to [0,1] range relative to bounding box.
    Flip x-axis for left hand so classifier sees consistent orientation.
    """
    lms = lms.copy()
    if is_left:
        lms[:, 0] = 1.0 - lms[:, 0]  # mirror left hand

    min_xy = lms[:, :2].min(axis=0)
    max_xy = lms[:, :2].max(axis=0)
    extent = max_xy - min_xy
    if extent.min() < 1e-6:
        return lms
    lms[:, :2] = (lms[:, :2] - min_xy) / extent
    return lms


def get_finger_states(lms: np.ndarray) -> list:
    """
    Returns [thumb, index, middle, ring, pinky] — 1=extended, 0=curled.
    Thumb uses x-axis comparison; others use y-axis (smaller y = higher = extended).
    """
    thumb = 1 if lms[THUMB_TIP, 0] > lms[THUMB_IP, 0] else 0
    index = 1 if lms[INDEX_TIP, 1] < lms[INDEX_PIP, 1] else 0
    middle = 1 if lms[MIDDLE_TIP, 1] < lms[MIDDLE_PIP, 1] else 0
    ring = 1 if lms[RING_TIP, 1] < lms[RING_PIP, 1] else 0
    pinky = 1 if lms[PINKY_TIP, 1] < lms[PINKY_PIP, 1] else 0
    return [thumb, index, middle, ring, pinky]


def get_geometric_ratios(lms: np.ndarray) -> tuple:
    """
    Returns (thumb_index_dist, index_pinky_spread) normalized to bounding box diagonal.
    """
    bbox_diag = np.linalg.norm(lms[:, :2].max(axis=0) - lms[:, :2].min(axis=0))
    if bbox_diag < 1e-6:
        return 0.0, 0.0

    thumb_index = np.linalg.norm(lms[THUMB_TIP, :2] - lms[INDEX_TIP, :2]) / bbox_diag
    spread = np.linalg.norm(lms[INDEX_TIP, :2] - lms[PINKY_TIP, :2]) / bbox_diag
    return float(thumb_index), float(spread)


def classify(lms: np.ndarray) -> tuple:
    """
    Classify normalized landmarks into an ASL digit.
    Returns (digit, confidence) or (-1, 0.0) if no match.
    confidence = fraction of matching rules (0.0–1.0).
    """
    fingers = get_finger_states(lms)
    thumb_idx, spread = get_geometric_ratios(lms)

    best_digit = -1
    best_score = -1

    for digit, rules in ASL_DIGIT_RULES.items():
        # Finger state match score (0–5 bits)
        finger_match = sum(f == r for f, r in zip(fingers, rules["fingers"]))

        # Geometric ratio checks
        ti_lo, ti_hi = rules["thumb_index"]
        sp_lo, sp_hi = rules["spread"]
        ti_ok = ti_lo <= thumb_idx <= ti_hi
        sp_ok = sp_lo <= spread <= sp_hi

        # Weighted score: fingers count for 5 points, each ratio for 1
        score = finger_match + int(ti_ok) + int(sp_ok)

        if score > best_score:
            best_score = score
            best_digit = digit

    confidence = best_score / 7.0  # max possible = 5 fingers + 2 ratios
    if confidence < 0.70:  # reject low-confidence frames
        return -1, confidence
    return best_digit, confidence


class DwellBuffer:
    """
    Smoothing + dwell confirmation buffer.
    - 5-frame majority vote removes per-frame noise.
    - 0.5 s dwell (15 frames at 30 fps) before confirming a digit.
    Prevents double-entry and accidental triggers.
    """

    def __init__(self, vote_window: int = 5, dwell_frames: int = 15):
        self.vote_window = vote_window
        self.dwell_frames = dwell_frames
        self._votes: list = []
        self._dwell_digit: int = -1
        self._dwell_count: int = 0
        self._locked: bool = False

    def update(self, digit: int) -> int:
        """
        Feed one classified digit (-1 = no detection).
        Returns confirmed digit when dwell threshold is met, else -1.
        """
        self._votes.append(digit)
        if len(self._votes) > self.vote_window:
            self._votes.pop(0)

        # Majority vote over the window
        counts = {}
        for d in self._votes:
            counts[d] = counts.get(d, 0) + 1
        voted = max(counts, key=counts.get)

        if voted == -1:
            self._dwell_digit = -1
            self._dwell_count = 0
            self._locked = False
            return -1

        if voted != self._dwell_digit:
            self._dwell_digit = voted
            self._dwell_count = 1
            self._locked = False
        elif not self._locked:
            self._dwell_count += 1

        # Fire once per hold; the sign must change (or the hand leave) to re-arm.
        if not self._locked and self._dwell_count >= self.dwell_frames:
            self._locked = True
            return voted

        return -1

    def reset(self):
        self._votes.clear()
        self._dwell_digit = -1
        self._dwell_count = 0
        self._locked = False
