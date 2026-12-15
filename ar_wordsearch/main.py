import cv2
from pathlib import Path
from datetime import datetime

from video_pipeline import (
    UnifiedVideoSource,
    FramePreprocessor,
    PerformanceMonitor,
    FilterProcessor
)


# ======================================
# Configuration
# ======================================

SOURCE_TYPE = "images"  # camera / video / images

CAMERA_URL = "http://192.168.20.49:8080/video"

VIDEO_PATH = (
    "C:/Users/ASUS/Desktop/AR_Word_Search/"
    "sample_videos/test_video.mp4"
)

IMAGES_FOLDER = (
    "C:/Users/ASUS/Desktop/AR_Word_Search/snapshot"
)

MAX_WIDTH = 800

SNAPSHOTS_DIR = Path(
    "C:/Users/ASUS/Desktop/AR_Word_Search/snapshot"
)

SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)


# ======================================
# Select Source
# ======================================

if SOURCE_TYPE == "camera":
    source_value = CAMERA_URL

elif SOURCE_TYPE == "video":
    source_value = VIDEO_PATH

elif SOURCE_TYPE == "images":
    source_value = IMAGES_FOLDER

else:
    raise ValueError("Unknown SOURCE_TYPE!")


# ======================================
# Initialize Classes
# ======================================

video_source = UnifiedVideoSource(
    SOURCE_TYPE,
    source_value
)

filter_processor = FilterProcessor(
    gaussian_kernel=(3, 3),
    median_kernel=5,
    bilateral_d=9,
    bilateral_sigma_color=75,
    bilateral_sigma_space=75
)

preprocessor = FramePreprocessor(
    max_width=MAX_WIDTH,
    filter_processor=filter_processor,
    default_filter="gaussian"
)
monitor = PerformanceMonitor(
    fps_window=30
)


# ======================================
# Open Source
# ======================================

if not video_source.open():
    raise SystemExit("Could not open video source!")

print("Source opened successfully!")


# ======================================
# Variables
# ======================================

paused = False

last_frame = None
last_processed = None
last_detection = None

cv2.namedWindow(
    "Unified Video Source",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Unified Video Source",
    1100,
    750
)


# ======================================
# Main Loop
# ======================================

try:

    while True:

        new_frame = not paused or last_frame is None

        # ----------------------------------
        # 1. Read and Process a New Frame
        # ----------------------------------

        if new_frame:

            monitor.start_frame()

            # Reading
            monitor.start_stage("Reading")

            ret, frame = video_source.read()

            monitor.end_stage("Reading")

            if not ret or frame is None:

                monitor.abort_frame()

                print("End of source or reading error.")
                break

            # ----------------------------------
            # 2. Orientation
            # ----------------------------------

            monitor.start_stage("Orientation")

            if SOURCE_TYPE == "camera":

                frame = cv2.rotate(
                    frame,
                    cv2.ROTATE_90_CLOCKWISE
                )

            monitor.end_stage("Orientation")

            # ----------------------------------
            # 3. Preprocessing
            # ----------------------------------

            monitor.start_stage("Preprocessing")

            results = preprocessor.process(frame)

            monitor.end_stage("Preprocessing")

            # Save results
            last_frame = results["original"]

            last_processed = results["processed"]

            last_detection = results["detection_gray"]

            # Finish processing before display
            monitor.finish_processing()

        # ----------------------------------
        # 4. Prepare Display Frame
        # ----------------------------------

        display_frame = cv2.cvtColor(
            last_processed,
            cv2.COLOR_GRAY2BGR
        )

        # ----------------------------------
        # 5. Draw Performance Information
        # ----------------------------------

        display_frame = monitor.draw_performance(
            display_frame
        )

        if paused:

            cv2.putText(
                display_frame,
                "PAUSED",
                (15, display_frame.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # ----------------------------------
        # 6. Display Frame
        # ----------------------------------

        if new_frame:
            monitor.start_stage("Display")

        cv2.imshow(
            "Unified Video Source",
            display_frame
        )

        # Images wait for a key press.
        # Paused mode waits briefly for keyboard input.

        if SOURCE_TYPE == "images" and not paused:
            delay = 0

        elif paused:
            delay = 30

        else:
            delay = 1

        key = cv2.waitKey(delay) & 0xFF

        if new_frame:

            monitor.end_stage("Display")

            # Finish the complete cycle after display/waitKey
            monitor.finish_frame(
                update_fps=(SOURCE_TYPE != "images")
            )

        # ----------------------------------
        # 7. Keyboard Controls
        # ----------------------------------

        # Quit
        if key == ord("q"):

            print("Exiting...")
            break

        # Pause / Resume
        elif key == ord("p"):

            paused = not paused

            if paused:

                print("Video Paused")

            else:

                print("Video Resumed")

                # Do not include pause time in FPS history
                monitor.reset_fps()

        # Save Snapshot
        elif key == ord("s"):

            if last_frame is not None:

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                filename = f"snapshot_{timestamp}.jpg"

                save_path = SNAPSHOTS_DIR / filename

                success = cv2.imwrite(
                    str(save_path),
                    last_frame
                )

                if success:

                    print("Snapshot saved:", save_path)

                else:

                    print("Failed to save snapshot!")


finally:

    # ======================================
    # Release Resources
    # ======================================

    video_source.release()

    cv2.destroyAllWindows()

    print("\nVideo source closed.")

    # ======================================
    # Final Performance Results
    # ======================================

    print("\n========== Performance Results ==========")

    print(
        "Median Pipeline FPS:",
        round(monitor.get_median_fps(), 2)
    )

    print(
        "Last Processing Time:",
        round(monitor.get_processing_time(), 2),
        "ms"
    )

    print(
        "Last Pipeline Cycle Time:",
        round(monitor.get_pipeline_time(), 2),
        "ms"
    )

    print("\nLast Stage Times:")

    for stage, elapsed in monitor.get_stage_times().items():

        print(f"{stage}: {elapsed:.2f} ms")