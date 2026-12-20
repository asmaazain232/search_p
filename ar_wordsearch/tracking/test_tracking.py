import sys
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tracking.state_machine import State, StateMachine
from tracking.motion_analyzer import MotionAnalyzer
from tracking.lighting import IlluminationNormalizer
from tracking.pose_tracker import PoseTracker
from tracking.temporal_reader import TemporalLetterVoter, PaperSwapDetector
from tracking.occlusion import OcclusionDetector, rotate_mask


SNAPSHOT = BASE_DIR.parent.parent / "snapshot" / "snapshot_20261214_142156_532218.jpg"


# ==========================================
# 1. State Machine
# ==========================================

def test_state_machine():

    sm = StateMachine(lock_frames=2, lost_hold_frames=2)

    assert sm.current == State.SEARCH

    sm.tick()
    sm.transition(State.LOCK, "grid detected")
    sm.transition(State.READ, "paper still")
    sm.transition(State.TRACK, "letters read")
    sm.transition(State.LOST, "tracking failed")
    sm.transition(State.SEARCH, "search again")

    assert sm.current == State.SEARCH
    assert len(sm.history) == 5
    assert sm.history[0]["from"] == "SEARCH"
    assert sm.history[0]["to"] == "LOCK"

    # Illegal jump must be rejected
    failed = False
    try:
        sm.transition(State.TRACK, "illegal")
    except ValueError:
        failed = True
    assert failed

    # Same state is not a new transition
    transitions = sm.transitions
    sm.transition(State.SEARCH, "same")
    assert sm.transitions == transitions

    sm.reset()
    assert sm.current == State.SEARCH
    assert sm.history == []

    print("State machine: OK")


# ==========================================
# 2. Motion Analyzer
# ==========================================

def make_sharp_frame():

    frame = np.full((480, 640, 3), 255, dtype=np.uint8)

    for i in range(10, 600, 24):
        cv2.putText(
            frame, "ABCDEFGH", (i % 520, 40 + (i * 7) % 420),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA
        )
        cv2.line(frame, (i % 640, 0), ((i * 3) % 640, 479), (0, 0, 0), 1)

    return frame


def test_motion_analyzer():

    frame = make_sharp_frame()

    analyzer = MotionAnalyzer(min_stable_frames=3)

    for _ in range(3):
        result = analyzer.update(frame)

    assert result["blurry"] is False
    assert result["stable"] is True
    assert result["ready_to_read"] is True

    # A still frame is stable after only a few frames
    analyzer.reset()
    first = analyzer.update(frame)
    assert first["ready_to_read"] is False

    # Heavy motion blur must block reading
    blurred = MotionAnalyzer.apply_motion_blur(frame, length=31)
    blurry = cv2.GaussianBlur(blurred, (15, 15), 4)
    analyzer.reset()
    result = analyzer.update(blurry)
    assert result["blurry"] is True
    assert result["ready_to_read"] is False

    print("Motion analyzer: OK")


# ==========================================
# 3. Temporal Letter Voter
# ==========================================

def make_cells(letters, confidences=None):

    cells = []

    for row in range(len(letters)):
        for col in range(len(letters[0])):
            confidence = (
                confidences[row][col] if confidences is not None else 0.9
            )
            cells.append({
                "row": row,
                "col": col,
                "letter": letters[row][col],
                "confidence": confidence
            })

    return cells


def test_temporal_voter():

    voter = TemporalLetterVoter(2, 2, min_votes=2, vote_threshold=0.6, decay=1.0)

    letters = [["A", "B"], ["C", "D"]]
    voter.observe(make_cells(letters))
    proposal = voter.commit(force=True)

    assert proposal["letters"] == letters

    # One wrong reading does not change a stable cell
    wrong = [["X", "B"], ["C", "D"]]
    voter.observe(make_cells(wrong))
    proposal = voter.commit()
    assert proposal["changed"] is False
    assert proposal["letters"][0][0] == "A"

    # Two wrong readings win the vote
    voter.observe(make_cells(wrong))
    voter.observe(make_cells(wrong))
    proposal = voter.commit()
    assert proposal["changed"] is True
    assert proposal["letters"][0][0] == "X"

    # Occluded cells are not voted and keep their letter
    mask = [[False, False], [False, False]]
    mask[1][1] = True
    for _ in range(4):
        voter.observe(make_cells([["X", "B"], ["C", "Z"]]), occluded_mask=mask)

    proposal = voter.commit(occluded_mask=mask)
    assert proposal["letters"][1][1] == "D"

    rotated = rotate_mask(mask, 1)
    assert rotated.shape == (2, 2)
    # Clockwise 90 degrees: bottom-right (1, 1) moves to (1, 0)
    assert bool(rotated[1][0]) is True

    print("Temporal letter voter: OK")


# ==========================================
# 4. Paper Swap Detector
# ==========================================

def test_paper_swap():

    detector = PaperSwapDetector(mismatch_ratio=0.5)

    grid_a = [["A"] * 5 for _ in range(5)]
    grid_b = [["B"] * 5 for _ in range(5)]

    detector.set_reference(grid_a)

    same = detector.compare_letters(grid_a)
    assert same["swapped"] is False
    assert same["mismatch_ratio"] == 0.0

    different = detector.compare_letters(grid_b)
    assert different["swapped"] is True
    assert different["mismatch_ratio"] == 1.0

    smaller = [["A"] * 4 for _ in range(4)]
    assert detector.compare_letters(smaller)["swapped"] is True

    print("Paper swap detector: OK")


# ==========================================
# 5. Occlusion Detector
# ==========================================

def make_grid_image(rows=5, cols=5, size=500):

    image = np.full((size, size), 255, dtype=np.uint8)
    cell = size / rows

    for row in range(rows):
        for col in range(cols):
            x = int((col + 0.35) * cell)
            y = int((row + 0.7) * cell)
            cv2.putText(
                image, chr(ord("A") + (row * cols + col) % 26),
                (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA
            )

    return image


def test_occlusion_detector():

    detector = OcclusionDetector(max_occlusion_ratio=0.25)
    grid = make_grid_image(5, 5)

    clean = detector.detect(grid, 5, 5)
    assert clean["covered_count"] == 0
    assert clean["within_limit"] is True

    covered = grid.copy()
    cell = covered.shape[0] / 5
    cv2.rectangle(
        covered,
        (int(cell * 1.02), int(cell * 1.02)),
        (int(cell * 1.98), int(cell * 1.98)),
        0,
        -1
    )

    result = detector.detect(covered, 5, 5)
    assert bool(result["mask"][1][1]) is True
    assert bool(result["mask"][0][0]) is False
    assert result["within_limit"] is True

    # A mostly covered grid goes over the limit
    heavy = grid.copy()
    cv2.rectangle(heavy, (0, 0), (int(heavy.shape[0] * 0.7), heavy.shape[1]), 0, -1)
    heavy_result = detector.detect(heavy, 5, 5)
    assert heavy_result["within_limit"] is False

    print("Occlusion detector: OK")


# ==========================================
# 6. Illumination Normalizer
# ==========================================

def test_illumination_normalizer():

    normalizer = IlluminationNormalizer()
    grid = make_grid_image(5, 5).astype(np.float32)

    # Strong shadow from left to right
    gradient = np.tile(np.linspace(0.35, 1.0, grid.shape[1]), (grid.shape[0], 1))
    shaded = np.clip(grid * gradient, 0, 255).astype(np.uint8)

    flat = normalizer.flatten_for_reader(shaded)
    assert flat.shape == shaded.shape
    assert flat.dtype == np.uint8

    binary = normalizer.binarize(shaded, method="otsu", normalize=True)
    assert set(np.unique(binary)).issubset({0, 255})
    assert 0 < binary.mean() < 255

    print("Illumination normalizer: OK")


# ==========================================
# 7. Pose Tracker
# ==========================================

def test_pose_tracker():

    from grid_detection.grid_detector import GridDetector

    frame = cv2.imread(str(SNAPSHOT))
    assert frame is not None, f"Snapshot not found: {SNAPSHOT}"

    detector = GridDetector(final_warp_size=700)
    small = cv2.resize(frame, (800, int(frame.shape[0] * 800 / frame.shape[1])))
    scale = frame.shape[1] / 800.0

    detection = detector.detect(small, save_homography=False)
    assert detection["success"] is True

    corners = detection["refined_corners"].astype(np.float32) / scale

    tracker = PoseTracker(warp_size=700)
    result = tracker.init(frame, corners)

    assert result["success"] is True
    assert tracker.active is True

    # Same frame: tracking stays alive and the pose does not move
    result = tracker.track(frame)
    assert result["success"] is True
    assert tracker.active is True
    assert result["reprojection_error"] < 1.0
    assert np.allclose(result["corners"], corners, atol=2.0)
    assert tracker.warp(frame) is not None

    # Shifted frame: corners follow the paper
    shift = np.float32([[1, 0, 25], [0, 1, -15]])
    shifted = cv2.warpAffine(frame, shift, (frame.shape[1], frame.shape[0]))
    result = tracker.track(shifted)
    assert result["success"] is True
    # PoseSmoother (alpha = 0.75) moves corners by 75% of the real shift
    expected = corners + 0.75 * np.float32([25, -15])
    assert np.allclose(result["corners"], expected, atol=4.0)

    # A black frame must stop the tracking
    result = tracker.track(np.zeros_like(frame))
    assert result["success"] is False
    assert tracker.active is False

    # Regression: an LK failure followed by an ORB success keeps the
    # tracker active (the LK failure must not leave active = False).
    tracker.init(frame, corners)
    canonical = tracker.canonical_points.reshape(-1, 2)
    good_new = cv2.perspectiveTransform(
        canonical.reshape(-1, 1, 2), tracker.H_from_warp
    ).reshape(-1, 2)
    inliers = np.ones((len(good_new), 1), dtype=np.uint8)

    tracker.active = False  # state left by a failed LK attempt
    result = tracker._finish_tracking(
        canonical, good_new, tracker.H_from_warp, inliers,
        VisionGrayscale(frame), "orb"
    )
    assert result["success"] is True
    assert tracker.active is True

    print("Pose tracker: OK")


def VisionGrayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# ==========================================
# 8. Pipeline Integration (static paper)
# ==========================================

def test_pipeline_static():

    from tracking.pipeline import TrackingPipeline
    from letter_recognition.search_engine import load_words

    frame = cv2.imread(str(SNAPSHOT))
    assert frame is not None

    words = load_words(str(BASE_DIR.parent.parent / "data" / "words" / "word.txt"))
    pipeline = TrackingPipeline(words, lock_frames=3, read_interval=3)

    states = []

    for _ in range(10):
        result = pipeline.process_frame(frame)
        states.append(result["state"])

    assert "LOCK" in states
    assert "READ" in states
    assert states[-1] == "TRACK"

    stats = pipeline.get_stats()
    assert stats["detection_ratio"] <= 0.2
    assert stats["tracked_frames"] >= 5
    assert stats["lost_events"] == 0

    found = pipeline.get_found_summary()
    assert "CAMERA" in found["exact"]
    assert "ROBOT" in found["missing"]

    # Search runs only when the letter matrix changed
    assert stats["searches"] == 1

    # Reset returns the pipeline to SEARCH with empty results
    pipeline.reset()
    assert pipeline.get_stats()["state_summary"]["current"] == "SEARCH"
    assert pipeline.get_found_summary()["exact"] == []

    print("Pipeline integration (static paper): OK")

    # Timing report
    print(
        f"  detection_ratio={stats['detection_ratio']}, "
        f"tracked_frames={stats['tracked_frames']}, "
        f"reads={stats['reads']}, searches={stats['searches']}"
    )


if __name__ == "__main__":
    test_state_machine()
    test_motion_analyzer()
    test_temporal_voter()
    test_paper_swap()
    test_occlusion_detector()
    test_illumination_normalizer()
    test_pose_tracker()
    test_pipeline_static()

    print("\n==================================")
    print("T4 Tracking Test Passed!")
    print("==================================")
