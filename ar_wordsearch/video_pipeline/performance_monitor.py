
import cv2
import time
import statistics
from collections import deque


class PerformanceMonitor:
    """
    Measures processing time and complete pipeline performance.

    Processing Time:
        Time from the beginning of frame reading until preprocessing ends.

    Pipeline FPS:
        Frame rate measured between completed display cycles.

    Median FPS:
        Median of the most recent FPS samples.
    """

    def __init__(self, fps_window=30):

        if fps_window < 2:
            raise ValueError("fps_window must be at least 2.")

        self.fps_window = fps_window

        # Recent FPS samples
        self.fps_samples = deque(maxlen=fps_window)

        # Stage timing
        self.stage_times = {}
        self.stage_start_times = {}

        # Frame timing
        self.frame_start_time = None
        self.processing_end_time = None
        self.previous_frame_end = None

        # Measurements in milliseconds
        self.processing_time = 0.0
        self.pipeline_time = 0.0

        # FPS
        self.fps = 0.0
        self.median_fps = 0.0

    # --------------------------------------
    # Start a new frame
    # --------------------------------------

    def start_frame(self):

        self.frame_start_time = time.perf_counter()
        self.processing_end_time = None

        self.stage_times.clear()
        self.stage_start_times.clear()

    # --------------------------------------
    # Start a processing stage
    # --------------------------------------

    def start_stage(self, stage_name):

        self.stage_start_times[stage_name] = time.perf_counter()

    # --------------------------------------
    # End a processing stage
    # --------------------------------------

    def end_stage(self, stage_name):

        if stage_name not in self.stage_start_times:
            return 0.0

        end_time = time.perf_counter()

        elapsed = (
            end_time - self.stage_start_times[stage_name]
        ) * 1000

        self.stage_times[stage_name] = elapsed

        del self.stage_start_times[stage_name]

        return elapsed

    # --------------------------------------
    # Finish processing (before display)
    # --------------------------------------

    def finish_processing(self):

        if self.frame_start_time is None:
            return 0.0

        self.processing_end_time = time.perf_counter()

        self.processing_time = (
            self.processing_end_time - self.frame_start_time
        ) * 1000

        return self.processing_time

    # --------------------------------------
    # Finish complete pipeline cycle
    # --------------------------------------

    def finish_frame(self, update_fps=True):

        if self.frame_start_time is None:
            return 0.0

        current_time = time.perf_counter()

        # Complete cycle time, including display/waitKey
        self.pipeline_time = (
            current_time - self.frame_start_time
        ) * 1000

        # If finish_processing was not called, use elapsed time
        # as a fallback processing measurement.
        if self.processing_end_time is None:

            self.processing_time = self.pipeline_time

        # Calculate FPS between completed pipeline cycles
        if update_fps and self.previous_frame_end is not None:

            elapsed = current_time - self.previous_frame_end

            if elapsed > 0:

                current_fps = 1.0 / elapsed

                self.fps_samples.append(current_fps)

                self.median_fps = statistics.median(
                    self.fps_samples
                )

                self.fps = self.median_fps

        if update_fps:
            self.previous_frame_end = current_time

        self.frame_start_time = None
        self.processing_end_time = None

        return self.pipeline_time

    # --------------------------------------
    # Abort an incomplete frame
    # --------------------------------------

    def abort_frame(self):

        self.frame_start_time = None
        self.processing_end_time = None
        self.stage_start_times.clear()

    # --------------------------------------
    # Get FPS
    # --------------------------------------

    def get_fps(self):
        return self.median_fps

    def get_median_fps(self):
        return self.median_fps

    # --------------------------------------
    # Get timing information
    # --------------------------------------

    def get_stage_times(self):
        return self.stage_times.copy()

    def get_processing_time(self):
        return self.processing_time

    def get_pipeline_time(self):
        return self.pipeline_time

    def get_total_frame_time(self):
        # Backward-compatible name
        return self.processing_time

    # --------------------------------------
    # Draw performance information
    # --------------------------------------

    def draw_performance(self, frame):

        output = frame.copy()

        y = 30

        lines = [
            (f"Median Pipeline FPS: {self.median_fps:.2f}",
             (0, 255, 0)),
            (f"Processing: {self.processing_time:.2f} ms",
             (255, 255, 0)),
            (f"Pipeline Cycle: {self.pipeline_time:.2f} ms",
             (255, 200, 0))
        ]

        for text, color in lines:

            cv2.putText(
                output,
                text,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            y += 28

        for stage, elapsed in self.stage_times.items():

            cv2.putText(
                output,
                f"{stage}: {elapsed:.2f} ms",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            y += 24

        return output

    # --------------------------------------
    # Reset FPS history
    # --------------------------------------

    def reset_fps(self):

        self.fps_samples.clear()

        self.fps = 0.0
        self.median_fps = 0.0

        self.previous_frame_end = None

    # --------------------------------------
    # Reset everything
    # --------------------------------------

    def reset(self):

        self.stage_times.clear()
        self.stage_start_times.clear()

        self.frame_start_time = None
        self.processing_end_time = None
        self.previous_frame_end = None

        self.processing_time = 0.0
        self.pipeline_time = 0.0

        self.reset_fps()