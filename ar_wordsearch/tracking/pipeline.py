import json
import time
from pathlib import Path

import cv2
import numpy as np

from grid_detection.grid_detector import GridDetector
from letter_recognition.grid_reader import GridReader
from letter_recognition.cell_extractor import extract_cells
from letter_recognition.search_engine import SearchEngine
from letter_recognition.orientation_detector import OrientationResolver

from tracking.state_machine import State, StateMachine, STATE_COLORS
from tracking.motion_analyzer import MotionAnalyzer
from tracking.lighting import IlluminationNormalizer
from tracking.pose_tracker import PoseTracker
from tracking.temporal_reader import TemporalLetterVoter, PaperSwapDetector
from tracking.occlusion import OcclusionDetector, rotate_mask


# ==========================================
# 1. Fast Grid Reader Adapter (T4)
# ==========================================

class _FastGridReader:
    """
    T4 adapter for the T3 GridReader.

    It keeps the same read_grid output, but recognizes the cells with
    the T4 fast template matcher instead of calling the T3 recognizer
    for every cell. All other calls go to the T3 reader unchanged.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def read_grid(self, warped_grid, rows, columns, top_k=3):

        cells = extract_cells(warped_grid, rows, columns)

        recognized_grid = [
            [""] * columns
            for _ in range(rows)
        ]

        cell_results = []

        for cell in cells:

            row = cell["row"]
            col = cell["col"]

            candidates = self.pipeline._recognize_cell(
                cell["image"],
                top_k=top_k
            )

            if not candidates:
                raise ValueError(
                    f"No candidates for cell ({row}, {col})"
                )

            best = candidates[0]

            recognized_grid[row][col] = best["letter"]

            cell_results.append({
                "row": row,
                "col": col,
                "letter": best["letter"],
                "confidence": best["confidence"],
                "similarity": best["score"],
                "candidates": candidates
            })

        return recognized_grid, cell_results

    def __getattr__(self, name):
        return getattr(self.pipeline.reader, name)


# ==========================================
# 2. Tracking Pipeline (T4)
# ==========================================

class TrackingPipeline:
    """
    T4 integration of tracking and robustness on top of T1, T2 and T3.

    The pipeline uses the existing modules without changing them:
    - T2 GridDetector for the full detection (SEARCH state)
    - T3 GridReader, OrientationResolver, SearchEngine for reading
      and word search (READ state)
    - new T4 modules: StateMachine, MotionAnalyzer, PoseTracker,
      TemporalLetterVoter, PaperSwapDetector, OcclusionDetector,
      IlluminationNormalizer

    Frame flow by state:
    SEARCH: run full detection -> LOCK
    LOCK  : track the grid, wait for sharp and still frames -> READ
    READ  : read the grid once, search the words -> TRACK
    TRACK : follow the paper with LK optical flow every frame,
            vote letters over multiple frames, re-search only when
            the letter matrix changes, detect paper swap -> LOST/SEARCH
    LOST  : stop using the old grid, go back to SEARCH
    """

    def __init__(
        self,
        words,
        detector=None,
        reader=None,
        search_engine=None,
        warp_size=700,
        detection_max_width=800,
        lock_frames=3,
        lost_hold_frames=3,
        blur_hold_frames=3,
        search_interval=1,
        read_interval=3,
        enable_orientation=True,
        use_lighting_normalization=True,
        illumination_method="otsu",
        max_occlusion_ratio=0.25,
        vote_min_votes=3,
        vote_threshold=0.6,
        swap_mismatch_ratio=0.5,
        tracker_options=None,
        motion_options=None,
        debug_reads_dir=None,
        debug_reads_max=10
    ):

        self.words = [
            str(word).strip().upper()
            for word in words
            if str(word).strip()
        ]

        if not self.words:
            raise ValueError("Words list is empty!")

        self.warp_size = warp_size
        self.detection_max_width = detection_max_width
        self.search_interval = max(1, int(search_interval))
        self.read_interval = max(1, int(read_interval))
        self.enable_orientation = enable_orientation
        self.use_lighting_normalization = use_lighting_normalization

        # T2 and T3 modules (unchanged)
        self.detector = (
            detector
            if detector is not None
            else GridDetector(final_warp_size=warp_size)
        )
        self.reader = reader if reader is not None else GridReader()
        self.engine = (
            search_engine
            if search_engine is not None
            else SearchEngine()
        )
        self._init_fast_matcher()

        self.orientation = (
            OrientationResolver(_FastGridReader(self), self.engine)
            if enable_orientation
            else None
        )

        # T4 modules
        self.sm = StateMachine(
            lock_frames=lock_frames,
            lost_hold_frames=lost_hold_frames
        )

        if motion_options is None:
            motion_options = {}
        motion_options = dict(motion_options)
        motion_options.setdefault("min_stable_frames", lock_frames)
        self.motion = MotionAnalyzer(**motion_options)

        self.normalizer = IlluminationNormalizer()
        self.illumination_method = illumination_method

        self.occlusion_detector = OcclusionDetector(
            max_occlusion_ratio=max_occlusion_ratio
        )

        if tracker_options is None:
            tracker_options = {}
        self.tracker = PoseTracker(
            warp_size=warp_size,
            **tracker_options
        )

        self.vote_min_votes = vote_min_votes
        self.vote_threshold = vote_threshold

        self.swap_detector = PaperSwapDetector(
            mismatch_ratio=swap_mismatch_ratio
        )

        self.blur_hold_frames = max(0, int(blur_hold_frames))
        self._blur_held = 0

        self.frame_count = 0

        # Optional debug saving of the warped grid image and its letters
        self.debug_reads_dir = (
            Path(debug_reads_dir) if debug_reads_dir else None
        )
        self.debug_reads_max = max(0, int(debug_reads_max))
        self._debug_reads_saved = 0

        self._clear_reading_state()

        self.stats = {
            "frames": 0,
            "full_detections": 0,
            "detection_successes": 0,
            "reads": 0,
            "read_failures": 0,
            "searches": 0,
            "tracked_frames": 0,
            "lost_events": 0,
            "swaps": 0
        }

    # --------------------------------------
    # Fast cell recognition (T4)
    # --------------------------------------

    def _init_fast_matcher(self):
        """
        Prepare the T3 templates once, so the normalized correlation
        (TM_CCOEFF_NORMED) is computed for all templates in one matrix
        multiply. The T3 reader and templates are not changed.
        """

        self._fast_templates = False

        letter_reader = getattr(self.reader, "letter_reader", None)
        templates = getattr(letter_reader, "templates", None)
        preprocess = getattr(letter_reader, "preprocess_cell", None)

        if not templates or preprocess is None:
            return

        keys = list(templates.keys())

        matrix = np.stack([
            templates[key].astype(np.float32).ravel()
            for key in keys
        ])

        matrix -= matrix.mean(axis=1, keepdims=True)

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        self._fast_matrix = matrix / norms
        self._fast_letters = [key[0] for key in keys]
        self._fast_fonts = [key[1] for key in keys]
        self._fast_letter_reader = letter_reader
        self._fast_templates = True

    def _recognize_cell(self, cell_image, top_k=3):

        if not self._fast_templates:
            try:
                return self.reader.letter_reader.recognize_cell(
                    cell_image,
                    top_k=top_k
                )
            except ValueError:
                return []

        try:
            processed = self._preprocess_cell(cell_image)
        except ValueError:
            return []

        vector = processed.astype(np.float32).ravel()
        vector -= vector.mean()

        norm = float(np.linalg.norm(vector))

        if norm <= 0.0:
            scores = np.zeros(len(self._fast_letters), dtype=np.float32)
        else:
            scores = self._fast_matrix @ (vector / norm)

        best = {}

        for index, score in enumerate(scores.tolist()):

            letter = self._fast_letters[index]

            if letter not in best or score > best[letter]["score"]:

                best[letter] = {
                    "letter": letter,
                    "score": float(score),
                    "confidence": max(0.0, float(score)),
                    "font": self._fast_fonts[index]
                }

        ranked = sorted(
            best.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked[:top_k]

    @staticmethod
    def _preprocess_cell(cell_image, output_size=64, padding=8):
        """
        T4 cell cleanup for camera images, same output format as the T3
        normalize_character (centered black letter on a white canvas).

        Main differences from T3, which stays unchanged:
        - every real stroke is kept (the union of the dark parts),
          not only the largest connected component,
        - a long thin line that touches the cell border (a piece of a
          grid line) is removed.
        """

        if cell_image is None or cell_image.size == 0:
            raise ValueError("Invalid cell image!")

        if len(cell_image.shape) == 3:
            gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = cell_image.copy()

        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        height, width = binary.shape

        number, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )

        if number <= 1:
            raise ValueError("No character detected!")

        keep = np.zeros_like(binary)

        for label in range(1, number):

            x = stats[label, cv2.CC_STAT_LEFT]
            y = stats[label, cv2.CC_STAT_TOP]
            w = stats[label, cv2.CC_STAT_WIDTH]
            h = stats[label, cv2.CC_STAT_HEIGHT]
            area = stats[label, cv2.CC_STAT_AREA]

            touches_border = (
                x <= 1
                or y <= 1
                or x + w >= width - 1
                or y + h >= height - 1
            )

            thin_long = (
                (w > 0.6 * width and h < 0.35 * height)
                or (h > 0.6 * height and w < 0.35 * width)
            )

            if touches_border and thin_long:
                continue

            if area < 4:
                continue

            keep[labels == label] = 255

        ys, xs = np.where(keep > 0)

        if len(xs) == 0:
            raise ValueError("No character detected!")

        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1

        character = keep[y0:y1, x0:x1]

        char_width = x1 - x0
        char_height = y1 - y0

        available = output_size - 2 * padding
        scale = min(available / char_width, available / char_height)

        new_width = max(1, round(char_width * scale))
        new_height = max(1, round(char_height * scale))

        resized = cv2.resize(
            character,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        canvas = np.zeros((output_size, output_size), dtype=np.uint8)

        x_offset = (output_size - new_width) // 2
        y_offset = (output_size - new_height) // 2

        canvas[
            y_offset:y_offset + new_height,
            x_offset:x_offset + new_width
        ] = resized

        return 255 - canvas

    # --------------------------------------
    # Internal state
    # --------------------------------------

    def _clear_reading_state(self):

        self.rows = 0
        self.columns = 0

        self.rotation = 0
        self.read_rows = 0
        self.read_columns = 0

        self.voter = TemporalLetterVoter(1, 1)

        self.committed_letters = None
        self.search_results = []
        self.occluded_mask = None
        self.occluded_mask_unrotated = None
        self.last_occlusion = None

        self.swap_detector.reset()

        self._frames_since_read = 0

    def has_grid(self):
        return self.committed_letters is not None

    def get_letters(self):

        if self.committed_letters is None:
            return None

        return [list(row) for row in self.committed_letters]

    def get_found_summary(self):

        if not self.search_results:
            return {
                "exact": [],
                "doubtful": [],
                "missing": list(self.words)
            }

        return self.engine.summarize(self.search_results)

    def reset(self):
        """Full reset, also used by the Reset key of the app."""

        self.tracker.stop()
        self.motion.reset()
        self.sm.reset()
        self._clear_reading_state()
        self._blur_held = 0
        self.frame_count = 0

        for key in self.stats:
            self.stats[key] = 0

    # --------------------------------------
    # Detection (SEARCH state)
    # --------------------------------------

    def _detect_grid(self, frame):

        self.stats["full_detections"] += 1

        height, width = frame.shape[:2]
        scale = 1.0

        if (
            self.detection_max_width
            and width > self.detection_max_width
        ):
            scale = self.detection_max_width / width
            small = cv2.resize(
                frame,
                (int(round(width * scale)), int(round(height * scale))),
                interpolation=cv2.INTER_AREA
            )
        else:
            small = frame

        detection = self.detector.detect(
            small,
            save_homography=False
        )

        # Camera frames are often soft and washed out, so the grid
        # border can be a thin broken edge. Retry the T2 detector on a
        # T4-side cleaned copy (adaptive threshold + thicker dark lines)
        # without changing the T2 module.
        if not detection.get("success"):
            for cleaned in self._detection_fallbacks(small):
                retry = self.detector.detect(
                    cleaned,
                    save_homography=False
                )
                if retry.get("success"):
                    detection = retry
                    break

        if not detection.get("success"):
            return detection

        detection = dict(detection)
        detection["corners_full"] = (
            detection["refined_corners"].astype(np.float32) / scale
        )
        detection["detection_scale"] = scale
        self.stats["detection_successes"] += 1

        return detection

    @staticmethod
    def _detection_fallbacks(image):
        """Cleaned copies of the frame for the T2 grid detector."""

        if image is None or image.size == 0:
            return

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        configs = (
            (31, 7, 5),
            (31, 7, 7),
            (41, 9, 7),
        )

        for block, c_value, dilate_size in configs:
            lines = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                block,
                c_value
            )
            thick = cv2.dilate(
                lines,
                np.ones((dilate_size, dilate_size), np.uint8)
            )
            # dark lines on white background, same size as the input
            cleaned = cv2.cvtColor(255 - thick, cv2.COLOR_GRAY2BGR)
            yield cleaned

    # --------------------------------------
    # Start a new grid (SEARCH -> LOCK)
    # --------------------------------------

    def _acquire_grid(self, frame, frame_index, detection, motion):

        corners = detection["corners_full"]

        tracker_result = self.tracker.init(frame, corners)

        if not tracker_result["success"]:
            return None

        self._clear_reading_state()

        self.rows = int(detection["rows"])
        self.columns = int(detection["columns"])
        self.read_rows = self.rows
        self.read_columns = self.columns

        self.sm.transition(State.LOCK, "grid detected", frame_index)

        return tracker_result

    # --------------------------------------
    # Reading helpers
    # --------------------------------------

    @staticmethod
    def _find_edge_line(profile, start, end, min_ratio=0.25):

        segment = profile[start:end]

        if len(segment) == 0:
            return None

        index = int(np.argmax(segment))

        if segment[index] < min_ratio:
            return None

        a = max(0, index - 6)
        b = min(len(segment), index + 7)

        offsets = np.arange(a, b)
        weights = segment[a:b]

        total = float(weights.sum())

        if total <= 0:
            return None

        return start + float((offsets * weights).sum() / total)

    @staticmethod
    def _align_grid(image):
        """
        Crop the warped grid to its outer border lines and resize it back.
        The detected grid often keeps the thick paper border inside the
        warp, which shifts the cells off the even split and adds border
        pieces to the edge cells. If the border is not found on all four
        sides, the image is returned unchanged.
        """

        if image is None or image.size == 0:
            return image

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        dark = (binary > 0).astype(np.float32)
        height, width = dark.shape

        column_profile = dark.mean(axis=0)
        row_profile = dark.mean(axis=1)

        band_x = max(4, int(round(0.05 * width)))
        band_y = max(4, int(round(0.05 * height)))

        left = TrackingPipeline._find_edge_line(
            column_profile, 0, band_x
        )
        right = TrackingPipeline._find_edge_line(
            column_profile, width - band_x, width
        )
        top = TrackingPipeline._find_edge_line(
            row_profile, 0, band_y
        )
        bottom = TrackingPipeline._find_edge_line(
            row_profile, height - band_y, height
        )

        if None in (left, right, top, bottom):
            return image

        x0 = int(round(left))
        x1 = int(round(right))
        y0 = int(round(top))
        y1 = int(round(bottom))

        if (
            x1 - x0 < 0.5 * width
            or y1 - y0 < 0.5 * height
            or x0 < 0
            or y0 < 0
            or x1 > width
            or y1 > height
        ):
            return image

        crop = image[y0:y1, x0:x1]

        if crop.size == 0:
            return image

        return cv2.resize(
            crop,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

    def _reader_input(self, warped_grid):

        if self.use_lighting_normalization:
            reader_input = self.normalizer.flatten_for_reader(warped_grid)
        else:
            reader_input = warped_grid

        return self._align_grid(reader_input)

    def _clean_candidates(self, cell_results, rows, columns, mask):

        clean_grid = [
            [None for _ in range(columns)]
            for _ in range(rows)
        ]

        for cell in cell_results:

            row = cell["row"]
            col = cell["col"]

            if mask[row][col]:
                clean_grid[row][col] = {
                    "row": row,
                    "col": col,
                    "letter": "",
                    "confidence": 0.0,
                    "similarity": 0.0,
                    "candidates": []
                }
            else:
                clean_grid[row][col] = {
                    "row": row,
                    "col": col,
                    "letter": cell["letter"],
                    "confidence": cell["confidence"],
                    "similarity": cell.get("similarity", cell["confidence"]),
                    "candidates": cell["candidates"]
                }

        return clean_grid

    @staticmethod
    def _cell_results_from_grid(cell_grid):

        results = []

        for row in cell_grid:
            for cell in row:
                results.append(cell)

        return results

    def _run_search(self, letters, candidates_grid):

        self.stats["searches"] += 1

        self.search_results = self.engine.search(
            letters,
            self.words,
            candidates=candidates_grid
        )

        return self.search_results

    # --------------------------------------
    # Safe cell reading (occlusion aware)
    # --------------------------------------

    @staticmethod
    def _empty_cell_result(row, col):

        return {
            "row": row,
            "col": col,
            "letter": "",
            "confidence": 0.0,
            "similarity": 0.0,
            "candidates": []
        }

    def _read_cells(self, warped_grid, rows, columns, mask=None):
        """
        Read every cell with the T3 LetterReader.
        Covered cells are skipped, and a cell that T3 cannot read
        (for example a cell fully covered by a hand) gives an empty
        result instead of stopping the whole grid reading.
        """

        cells = extract_cells(warped_grid, rows, columns)

        cell_results = []

        for cell in cells:

            row = cell["row"]
            col = cell["col"]

            if mask is not None and mask[row][col]:
                cell_results.append(self._empty_cell_result(row, col))
                continue

            candidates = self._recognize_cell(
                cell["image"],
                top_k=3
            )

            if not candidates:
                cell_results.append(self._empty_cell_result(row, col))
                continue

            best = candidates[0]

            cell_results.append({
                "row": row,
                "col": col,
                "letter": best["letter"],
                "confidence": best["confidence"],
                "similarity": best["score"],
                "candidates": candidates
            })

        return cell_results

    def _resolve_orientation_safe(self, reader_input, rows, columns, mask):
        """
        Same idea as T3 OrientationResolver (try 0, 90, 180, 270 degrees
        and pick the rotation that finds the most words), but it skips
        covered cells and unreadable cells.
        Used when a hand is on the paper before the first reading.
        """

        best = None

        for rotation in range(4):

            rotated = np.rot90(reader_input, k=-rotation).copy()

            if rotation % 2 == 0:
                rotated_rows, rotated_columns = rows, columns
            else:
                rotated_rows, rotated_columns = columns, rows

            rotated_mask = rotate_mask(mask, rotation)

            cell_results = self._read_cells(
                rotated,
                rotated_rows,
                rotated_columns,
                rotated_mask
            )

            cell_grid = self.reader.to_cell_matrix(
                cell_results,
                rotated_rows,
                rotated_columns
            )

            letters = self.reader.to_letter_matrix(cell_grid)

            results = self.engine.search(
                letters,
                self.words,
                candidates=cell_grid
            )

            exact_found = sum(
                1 for result in results
                if result["found"] and not result["doubtful"]
            )

            doubtful_found = sum(
                1 for result in results if result["doubtful"]
            )

            confidence_sum = sum(
                cell["confidence"]
                for row in cell_grid
                for cell in row
            )

            score = (exact_found, -doubtful_found, confidence_sum)

            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "rotation": rotation,
                    "rotated_image": rotated,
                    "cell_grid": cell_grid,
                    "cell_results": cell_results,
                    "letters": letters,
                    "results": results,
                    "exact_found": exact_found,
                    "doubtful_found": doubtful_found
                }

        return best

    # --------------------------------------
    # Debug read snapshots (T4)
    # --------------------------------------

    def _save_read_debug(self, tag, image, letters, cell_grid):
        """Save the warped grid image and the read letters for checking."""

        if self.debug_reads_dir is None:
            return

        if self._debug_reads_saved >= self.debug_reads_max:
            return

        if image is None or letters is None:
            return

        try:
            self.debug_reads_dir.mkdir(parents=True, exist_ok=True)
            self._debug_reads_saved += 1
            number = self._debug_reads_saved

            name = f"read_{number:02d}_{tag}"

            cv2.imwrite(
                str(self.debug_reads_dir / f"{name}.png"),
                image
            )

            grid = []
            for row in cell_grid:
                grid.append([
                    {
                        "letter": cell["letter"],
                        "confidence": round(float(cell["confidence"]), 3),
                        "similarity": round(
                            float(cell.get("similarity", 0.0)), 3
                        )
                    }
                    for cell in row
                ])

            text_letters = [
                "".join(letter if letter else "." for letter in row)
                for row in letters
            ]

            data = {
                "tag": tag,
                "frame": self.frame_count,
                "rotation": self.rotation,
                "letters": [list(row) for row in letters],
                "text": text_letters,
                "grid": grid
            }

            path = self.debug_reads_dir / f"{name}.json"
            with open(path, "w", encoding="utf-8") as file:
                json.dump(data, file, indent=2, ensure_ascii=False)

            print("Read snapshot saved:", path)

        except Exception as error:
            print("Could not save read snapshot:", error)

    # --------------------------------------
    # READ state
    # --------------------------------------

    def _read_initial(self, frame, frame_index):

        warped = self.tracker.warp(frame)

        if warped is None:
            return None

        self.stats["reads"] += 1

        # Occlusion on the unrotated warped grid
        occlusion = self.occlusion_detector.detect(
            warped,
            self.rows,
            self.columns,
            frame=frame,
            H_to_warp=self.tracker.H_to_warp
        )

        reader_input = self._reader_input(warped)

        if self.enable_orientation:

            try:
                resolved = self.orientation.resolve(
                    reader_input,
                    self.rows,
                    self.columns,
                    self.words
                )

                rotation = resolved["rotation"]
                rotated_warped = resolved["rotated_image"]
                cell_grid = resolved["cell_grid"]
                letters = resolved["letters"]
                cell_results_flat = self._cell_results_from_grid(cell_grid)

            except ValueError:
                # A covered cell may have no readable character.
                # Use the occlusion aware orientation resolution.
                resolved = self._resolve_orientation_safe(
                    reader_input,
                    self.rows,
                    self.columns,
                    occlusion["mask"]
                )

                rotation = resolved["rotation"]
                rotated_warped = resolved["rotated_image"]
                cell_grid = resolved["cell_grid"]
                letters = resolved["letters"]
                cell_results_flat = resolved["cell_results"]

        else:
            rotation = 0
            occluded_grid = self.occlusion_detector.detect(
                warped,
                self.rows,
                self.columns
            )
            mask = occluded_grid["mask"]
            cell_results_flat = self._read_cells(
                reader_input,
                self.rows,
                self.columns,
                mask
            )
            cell_grid = self.reader.to_cell_matrix(
                cell_results_flat,
                self.rows,
                self.columns
            )
            letters = self.reader.to_letter_matrix(cell_grid)
            rotated_warped = reader_input

        read_rows = len(letters)
        read_columns = len(letters[0])

        mask = rotate_mask(occlusion["mask"], rotation)

        clean_grid = self._clean_candidates(
            cell_results_flat,
            read_rows,
            read_columns,
            mask
        )

        clean_letters = [
            [
                "" if mask[row][col] else clean_grid[row][col]["letter"]
                for col in range(read_columns)
            ]
            for row in range(read_rows)
        ]

        voter = TemporalLetterVoter(
            read_rows,
            read_columns,
            min_votes=self.vote_min_votes,
            vote_threshold=self.vote_threshold
        )

        voter.observe(
            self._cell_results_from_grid(clean_grid),
            occluded_mask=mask
        )

        proposal = voter.commit(occluded_mask=mask, force=True)

        self.voter = voter
        self.rotation = rotation
        self.read_rows = read_rows
        self.read_columns = read_columns
        self.committed_letters = proposal["letters"]
        self.occluded_mask = mask
        self.occluded_mask_unrotated = occlusion["mask"]
        self.last_occlusion = self._occlusion_summary(occlusion)
        self._frames_since_read = 0

        self.swap_detector.set_reference(
            self.committed_letters,
            rotated_warped
        )

        self._run_search(self.committed_letters, clean_grid)

        self._save_read_debug(
            "initial",
            rotated_warped,
            self.committed_letters,
            clean_grid
        )

        return {
            "letters": self.get_letters(),
            "rotation": rotation,
            "occlusion": self.last_occlusion
        }

    # --------------------------------------
    # TRACK state: read with voting
    # --------------------------------------

    def _occlusion_summary(self, occlusion):

        return {
            "covered_count": occlusion["covered_count"],
            "total_cells": occlusion["total_cells"],
            "covered_ratio": occlusion["covered_ratio"],
            "within_limit": occlusion["within_limit"],
            "skin_detected": occlusion["skin_detected"],
            "occluded_cells": list(occlusion["occluded_cells"])
        }

    def _tracking_read(self, frame, frame_index):

        warped = self.tracker.warp(frame)

        if warped is None:
            return None

        rotated = np.rot90(warped, k=-self.rotation).copy()

        occlusion = self.occlusion_detector.detect(
            warped,
            self.rows,
            self.columns,
            frame=frame,
            H_to_warp=self.tracker.H_to_warp
        )

        mask = rotate_mask(occlusion["mask"], self.rotation)

        self.stats["reads"] += 1

        reader_input = self._reader_input(rotated)

        cell_results = self._read_cells(
            reader_input,
            self.read_rows,
            self.read_columns,
            mask
        )

        self.voter.observe(cell_results, occluded_mask=mask)

        proposal = self.voter.commit(occluded_mask=mask)

        self.occluded_mask = mask
        self.occluded_mask_unrotated = occlusion["mask"]
        self.last_occlusion = self._occlusion_summary(occlusion)

        outcome = {
            "changed": proposal["changed"],
            "changed_cells": proposal["changed_cells"],
            "swapped": False,
            "swap": None,
            "occlusion": self.last_occlusion
        }

        if proposal["changed"]:

            swap = self.swap_detector.detect(
                proposal["letters"],
                current_warped=reader_input
            )

            outcome["swap"] = swap

            if swap["swapped"]:

                # Noisy camera letters can differ a lot on the same paper.
                # Accept the swap only when the grid image also changed.
                correlation = swap.get("image_correlation")

                if (
                    correlation is not None
                    and correlation >= self.swap_detector.image_correlation_threshold
                ):
                    swap = dict(swap)
                    swap["swapped"] = False
                    swap["rejected_by_image"] = True
                    outcome["swap"] = swap
                else:
                    outcome["swapped"] = True
                    return outcome

            self.committed_letters = proposal["letters"]

            clean_grid = self._clean_candidates(
                cell_results,
                self.read_rows,
                self.read_columns,
                mask
            )

            # Search only when the letter matrix changed
            self._run_search(self.committed_letters, clean_grid)

            self._save_read_debug(
                f"track",
                reader_input,
                self.committed_letters,
                clean_grid
            )

        return outcome

    # --------------------------------------
    # Process one frame
    # --------------------------------------

    def _track_once(self, frame, info):

        if info["tracking"] is not None:
            return info["tracking"]

        tracking = self.tracker.track(frame)

        info["tracking"] = tracking

        if tracking["success"]:
            info["tracked"] = True
            info["reprojection_error"] = tracking["reprojection_error"]

        return tracking

    def process_frame(self, frame, frame_index=None):

        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None!")

        t_start = time.perf_counter()

        if frame_index is None:
            frame_index = self.frame_count

        self.frame_count += 1
        self.stats["frames"] += 1

        motion = self.motion.update(frame)

        info = {
            "tracking": None,
            "tracked": False,
            "reprojection_error": None,
            "detected": False,
            "read_this_frame": False,
            "swapped": False,
            "occlusion": None
        }

        state = self.sm.state
        state_at_start = state

        # ----------------------------------
        # SEARCH
        # ----------------------------------

        if state_at_start == State.SEARCH:

            # Do not trust a blurred frame for the full detection.
            if (
                not motion["blurry"]
                and self.frame_count % self.search_interval == 0
            ):

                detection = self._detect_grid(frame)

                if detection.get("success"):

                    tracking = self._acquire_grid(
                        frame, frame_index, detection, motion
                    )

                    if tracking is not None:
                        info["detected"] = True
                        info["tracking"] = tracking
                        info["tracked"] = True
                        info["reprojection_error"] = tracking["reprojection_error"]
                        info["detection"] = {
                            "rows": detection["rows"],
                            "columns": detection["columns"],
                            "score": float(detection["score"]),
                            "final_score": float(detection["final_score"])
                        }

        # ----------------------------------
        # LOCK
        # ----------------------------------

        elif state_at_start == State.LOCK:

            tracking = self._track_once(frame, info)

            if not tracking["success"]:

                # Grid lost before reading: try a new detection
                detection = self._detect_grid(frame)
                new_tracking = None

                if detection.get("success"):
                    new_tracking = self._acquire_grid(
                        frame, frame_index, detection, motion
                    )

                if new_tracking is not None:
                    info["detected"] = True
                    info["tracking"] = new_tracking
                    info["tracked"] = True
                    info["reprojection_error"] = new_tracking["reprojection_error"]
                else:
                    self.tracker.stop()
                    self._clear_reading_state()
                    self.sm.transition(
                        State.SEARCH,
                        f"grid lost before reading: {tracking['reason']}",
                        frame_index
                    )

            elif motion["ready_to_read"]:
                # READ runs on the next frame, so the READ state is
                # visible on screen for at least one frame.
                self.sm.transition(
                    State.READ,
                    "grid locked and paper is still",
                    frame_index
                )

        # ----------------------------------
        # READ
        # ----------------------------------

        elif state_at_start == State.READ:

            if motion["blurry"]:
                self.sm.transition(
                    State.LOCK,
                    "motion blur while waiting to read",
                    frame_index
                )

            else:

                tracking = self._track_once(frame, info)

                if not tracking["success"]:
                    self.stats["lost_events"] += 1
                    self.tracker.stop()
                    self._clear_reading_state()
                    self.sm.transition(
                        State.SEARCH,
                        f"grid lost while reading: {tracking['reason']}",
                        frame_index
                    )

                else:
                    read_result = self._read_initial(frame, frame_index)

                    if read_result is None:
                        self.sm.transition(
                            State.LOCK,
                            "reading failed, wait for a better frame",
                            frame_index
                        )
                    else:
                        info["read_this_frame"] = True
                        info["occlusion"] = read_result["occlusion"]
                        self.sm.transition(
                            State.TRACK,
                            "letters read and words searched",
                            frame_index
                        )

        # ----------------------------------
        # TRACK
        # ----------------------------------

        elif state_at_start == State.TRACK:

            # Hold the last pose on a blurry frame (fast rotation or
            # hand shake) instead of losing the paper. Only for a few
            # frames: a covered camera must still go to LOST.
            if (
                motion["blurry"]
                and self.tracker.active
                and self._blur_held < self.blur_hold_frames
            ):
                self._blur_held += 1
                info["tracked"] = True
                info["held"] = True
                tracking = None
            else:
                self._blur_held = 0
                tracking = self.tracker.track(frame)
                info["tracking"] = tracking

            if tracking is not None and not tracking["success"]:

                self.stats["lost_events"] += 1
                # Keep the tracker data so LOST can recover the paper
                # on the next frame before going back to SEARCH.
                self.sm.transition(
                    State.LOST,
                    f"tracking failed: {tracking['reason']}",
                    frame_index
                )

            elif tracking is not None or info.get("held"):
                if tracking is not None:
                    info["tracked"] = True
                    info["reprojection_error"] = tracking["reprojection_error"]

                self.stats["tracked_frames"] += 1
                self._frames_since_read += 1

                # Read only a sharp and still frame, so a fast rotation
                # or a hand move does not feed noisy letters to the vote.
                if (
                    self._frames_since_read >= self.read_interval
                    and not motion["blurry"]
                    and motion["stable"]
                ):
                    outcome = self._tracking_read(frame, frame_index)
                    self._frames_since_read = 0

                    if outcome is not None:
                        info["read_this_frame"] = True
                        info["occlusion"] = outcome["occlusion"]

                        if outcome["swapped"]:
                            info["swapped"] = True
                            self.stats["swaps"] += 1
                            self.tracker.stop()
                            self._clear_reading_state()
                            self.sm.transition(
                                State.SEARCH,
                                "paper swapped by another paper",
                                frame_index
                            )

        # ----------------------------------
        # LOST
        # ----------------------------------

        elif state_at_start == State.LOST:

            # Try to get the paper back (rotation, blur, short drop)
            # before going back to a full SEARCH.
            recovered = None

            if self.tracker.prev_gray is not None:
                recovered = self.tracker.recover(frame)

            if recovered is not None and recovered["success"]:
                info["tracking"] = recovered
                info["tracked"] = True
                info["reprojection_error"] = recovered["reprojection_error"]
                self.stats["tracked_frames"] += 1

                # ORB recovery can place the warp a few pixels away from
                # the old one. Refresh the swap reference image with the
                # current warp (same paper, same letters) so this shift is
                # not seen as a new paper.
                warped = self.tracker.warp(frame)

                if warped is not None and self.committed_letters is not None:
                    rotated = np.rot90(warped, k=-self.rotation).copy()
                    self.swap_detector.set_reference(
                        self.committed_letters,
                        self._reader_input(rotated)
                    )

                self.sm.transition(
                    State.TRACK,
                    f"tracking recovered ({recovered.get('method')})",
                    frame_index
                )
            elif self.sm.frames_in_state >= self.sm.lost_hold_frames:
                self.tracker.stop()
                self._clear_reading_state()
                self.sm.transition(
                    State.SEARCH,
                    "paper lost, search again",
                    frame_index
                )

        self.sm.tick(frame_index)

        return self._build_result(frame, info, motion, t_start)

    # --------------------------------------
    # Build per frame result
    # --------------------------------------

    def _build_result(self, frame, info, motion, t_start):

        state = self.sm.state
        has_grid = state in (State.LOCK, State.READ, State.TRACK)

        corners = None
        H_to_warp = None

        if self.tracker.active and self.tracker.corners is not None:
            corners = self.tracker.corners.copy()
            H_to_warp = self.tracker.H_to_warp

        tracking_summary = None

        if info["tracking"] is not None:
            tracking = info["tracking"]
            tracking_summary = {
                "success": tracking["success"],
                "reason": tracking.get("reason"),
                "tracked_points": tracking.get("tracked_points", 0),
                "inlier_ratio": tracking.get("inlier_ratio"),
                "reprojection_error": tracking.get("reprojection_error")
            }

        return {
            "frame_index": self.frame_count - 1,
            "state": state.value,
            "has_grid": bool(has_grid and corners is not None),
            "corners": corners,
            "H_to_warp": H_to_warp,
            "detected_this_frame": info["detected"],
            "read_this_frame": info["read_this_frame"],
            "swapped": info["swapped"],
            "rotation": self.rotation,
            "rows": self.rows,
            "columns": self.columns,
            "read_rows": self.read_rows,
            "read_columns": self.read_columns,
            "letters": self.get_letters(),
            "found": self.get_found_summary(),
            "results": list(self.search_results),
            "occlusion_mask": (
                self.occluded_mask.copy()
                if self.occluded_mask is not None
                else None
            ),
            "occluded_mask_unrotated": (
                self.occluded_mask_unrotated.copy()
                if self.occluded_mask_unrotated is not None
                else None
            ),
            "occlusion": info["occlusion"] or self.last_occlusion,
            "motion": motion,
            "tracking": tracking_summary,
            "reprojection_error": info["reprojection_error"],
            "searches": self.stats["searches"],
            "full_detections": self.stats["full_detections"],
            "timings": {
                "total_ms": round((time.perf_counter() - t_start) * 1000, 2)
            }
        }

    # --------------------------------------
    # Statistics
    # --------------------------------------

    def get_stats(self):

        frames = self.stats["frames"]
        detections = self.stats["full_detections"]

        stats = dict(self.stats)
        stats["detection_ratio"] = round(
            detections / frames if frames > 0 else 0.0,
            4
        )
        stats["state_summary"] = self.sm.get_summary()

        return stats

    # --------------------------------------
    # Visualization (T4 debug view)
    # --------------------------------------

    def draw_overlay(self, frame, result, fps=None, debug=False):
        """
        Draw the T4 visual information on a copy of the frame:
        - state badge
        - tracked grid corners and border
        - covered (occluded) cells in red
        - debug panel with the recognized letters
        This is not the T5 AR overlay; it only shows tracking state.
        """

        output = frame.copy()

        state = State(result["state"])
        color = STATE_COLORS[state]

        H_from_warp = None

        if self.tracker.active and self.tracker.H_from_warp is not None:
            H_from_warp = self.tracker.H_from_warp

        # Covered cells
        mask = result.get("occluded_mask_unrotated")
        corners = result.get("corners")

        if mask is not None and H_from_warp is not None:

            rows, columns = mask.shape
            height = width = self.warp_size

            cell_height = height / rows
            cell_width = width / columns

            overlay = output.copy()

            for row in range(rows):
                for col in range(columns):

                    if not mask[row][col]:
                        continue

                    cell_polygon = np.array([
                        [col * cell_width, row * cell_height],
                        [(col + 1) * cell_width, row * cell_height],
                        [(col + 1) * cell_width, (row + 1) * cell_height],
                        [col * cell_width, (row + 1) * cell_height]
                    ], dtype=np.float32)

                    projected = cv2.perspectiveTransform(
                        cell_polygon.reshape(-1, 1, 2),
                        H_from_warp
                    ).reshape(-1, 2)

                    cv2.fillConvexPoly(
                        overlay,
                        projected.astype(np.int32),
                        (0, 0, 255)
                    )

            output = cv2.addWeighted(overlay, 0.30, output, 0.70, 0)

        # Grid border and corners
        if corners is not None:

            polygon = corners.astype(np.int32).reshape(-1, 1, 2)

            cv2.polylines(
                output,
                [polygon],
                True,
                color,
                3,
                cv2.LINE_AA
            )

            for point in corners:
                cv2.circle(
                    output,
                    (int(point[0]), int(point[1])),
                    7,
                    color,
                    -1,
                    cv2.LINE_AA
                )

        extra = []

        if fps is not None:
            extra.append(f"FPS {fps:.1f}")

        if result.get("tracking") is not None:
            extra.append(
                f"pts {result['tracking']['tracked_points']}"
            )

        if result.get("reprojection_error") is not None:
            extra.append(
                f"err {result['reprojection_error']:.2f}px"
            )

        output = self.sm.draw(
            output,
            extra_text=" | ".join(extra) if extra else None
        )

        if result.get("occlusion") is not None:
            occlusion = result["occlusion"]
            cv2.putText(
                output,
                f"occluded {occlusion['covered_count']}/{occlusion['total_cells']}"
                f" ({occlusion['covered_ratio'] * 100:.0f}%)",
                (12, output.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255) if occlusion["covered_count"] else (230, 230, 230),
                2,
                cv2.LINE_AA
            )

        # Debug panel with recognized letters
        if (
            debug
            and result.get("letters") is not None
            and result.get("H_to_warp") is not None
        ):

            warped = cv2.warpPerspective(
                frame,
                result["H_to_warp"],
                (self.warp_size, self.warp_size)
            )

            rotated = np.rot90(
                warped,
                k=-result["rotation"]
            ).copy()

            letters = result["letters"]
            rows = len(letters)
            columns = len(letters[0])

            panel_size = 320
            panel = cv2.resize(
                rotated,
                (panel_size, panel_size),
                interpolation=cv2.INTER_AREA
            )

            cell_w = panel_size / columns
            cell_h = panel_size / rows

            for row in range(rows):
                for col in range(columns):

                    letter = letters[row][col]

                    if not letter:
                        letter = "?"

                    cv2.putText(
                        panel,
                        letter,
                        (
                            int((col + 0.30) * cell_w),
                            int((row + 0.72) * cell_h)
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA
                    )

            height, width = output.shape[:2]
            y1 = height - panel_size - 10
            x1 = width - panel_size - 10

            if y1 >= 0 and x1 >= 0:
                output[y1:y1 + panel_size, x1:x1 + panel_size] = panel
                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x1 + panel_size, y1 + panel_size),
                    (0, 255, 255),
                    2
                )

        return output
