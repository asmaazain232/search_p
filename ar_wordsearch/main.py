"""
AR Word Search Solver - unified application (T1 + T2 + T3 + T4 + T5).

Run from the ar_wordsearch folder:

    python main.py --source 0 --words ../data/words/word.txt
    python main.py --source ../sample_videos/test_video.mp4 --words ../data/words/word.txt
    python main.py --source ../snapshot --words ../data/words/word.txt

Or as a package from the project root:

    python -m ar_wordsearch --source 0 --words data/words/word.txt

Keys:
    q : quit
    p : pause / resume
    r : reset the tracking pipeline
    d : toggle the debug panel (recognized letters)
    s : save a snapshot
"""

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from video_pipeline import UnifiedVideoSource
from letter_recognition.search_engine import load_words
from tracking.pipeline import TrackingPipeline
from ar_projection import ARCompositor


# ==========================================
# 1. Arguments
# ==========================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="AR Word Search Solver (T1-T5 integrated)"
    )

    parser.add_argument(
        "--source",
        default="0",
        help="camera index (0), video file, or folder of images"
    )
    parser.add_argument(
        "--words",
        default=str(BASE_DIR.parent / "data" / "words" / "word.txt"),
        help="text file with one word per line"
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="mirror the frames (for webcams)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="show the debug panel with recognized letters"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="run without a window (useful on a server)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="stop after this number of frames (0 = no limit)"
    )
    parser.add_argument(
        "--lock-frames",
        type=int,
        default=3,
        help="still frames needed before READ"
    )
    parser.add_argument(
        "--read-interval",
        type=int,
        default=3,
        help="frames between two tracking readings"
    )
    parser.add_argument(
        "--stats",
        default="",
        help="optional path to save pipeline statistics as JSON"
    )
    parser.add_argument(
        "--save-reads",
        nargs="?",
        const="auto",
        default="",
        help="save the warped grid image and its letters for checking"
    )

    return parser.parse_args()


# ==========================================
# 2. Main loop
# ==========================================

def main():

    args = parse_args()

    words = load_words(args.words)

    source_text = str(args.source)

    if source_text.isdigit():
        source_type = "camera"
        source_value = int(source_text)
    elif Path(source_text).is_dir():
        source_type = "images"
        source_value = source_text
    else:
        source_type = "video"
        source_value = source_text

    video_source = UnifiedVideoSource(source_type, source_value)

    if not video_source.open():
        raise SystemExit("Could not open video source!")

    if args.save_reads:
        if args.save_reads == "auto":
            save_reads_dir = BASE_DIR / "results" / "reads"
        else:
            save_reads_dir = Path(args.save_reads)
        print("Save read snapshots to:", save_reads_dir)
    else:
        save_reads_dir = None

    pipeline = TrackingPipeline(
        words,
        lock_frames=args.lock_frames,
        read_interval=args.read_interval,
        debug_reads_dir=save_reads_dir
    )

    # T5: draw the found words in the rectified grid, then project them
    # onto the camera frame using the pose estimated by the T4 tracker.
    ar_compositor = ARCompositor(alpha=0.78, show_status=True)

    window_name = "AR Word Search"
    snapshots_dir = BASE_DIR / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    debug = args.debug
    paused = False
    processed = 0

    frame_intervals = deque(maxlen=30)
    previous_time = None

    print("Source:", source_type, source_value)
    print("Words:", words)
    print("Keys: q = quit, p = pause, r = reset, d = debug, s = snapshot")

    try:

        while True:

            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    paused = False
                    previous_time = None
                    print("Resumed")
                if key == ord("r"):
                    pipeline.reset()
                    previous_time = None
                    print("Pipeline reset")
                continue

            ok, frame = video_source.read()

            if not ok or frame is None:
                print("End of source.")
                break

            if args.max_frames and processed >= args.max_frames:
                print("Max frames reached.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            start = time.perf_counter()

            result = pipeline.process_frame(frame)

            now = time.perf_counter()

            if previous_time is not None:
                interval = now - previous_time
                if interval > 0:
                    frame_intervals.append(1.0 / interval)

            previous_time = now

            fps = None

            if frame_intervals:
                ordered = sorted(frame_intervals)
                fps = ordered[len(ordered) // 2]

            display = pipeline.draw_overlay(
                frame,
                result,
                fps=fps,
                debug=debug
            )

            # T5 integration: result["results"] comes from T3 SearchEngine;
            # occlusion_mask comes from T4; H_from_warp comes from T4 PoseTracker.
            H_from_warp = (
                pipeline.tracker.H_from_warp
                if pipeline.tracker.active
                else None
            )
            display = ar_compositor.draw(
                display,
                result,
                H_from_warp=H_from_warp,
                fps=fps,
                warp_size=pipeline.warp_size
            )

            if result["state"] == "TRACK" and result["read_this_frame"]:
                found = result["found"]
                print(
                    f"frame {processed:4d} | {result['state']:5s} | "
                    f"found {len(found['exact'])} exact, "
                    f"{len(found['doubtful'])} doubtful | "
                    f"covered {result['occlusion']['covered_count'] if result['occlusion'] else 0}"
                    f" | {result['timings']['total_ms']:.1f} ms"
                )

            if not args.no_display:
                try:
                    cv2.imshow(window_name, display)
                except cv2.error:
                    args.no_display = True
                    print("Display is not available, running headless.")
                else:
                    delay = 0 if source_type == "images" else 1
                    key = cv2.waitKey(delay) & 0xFF

                    if key == ord("q"):
                        print("Quit")
                        break
                    elif key == ord("p"):
                        paused = True
                        print("Paused")
                    elif key == ord("r"):
                        pipeline.reset()
                        previous_time = None
                        print("Pipeline reset")
                    elif key == ord("d"):
                        debug = not debug
                        print("Debug:", debug)
                    elif key == ord("s"):
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        path = snapshots_dir / f"snapshot_{stamp}.jpg"
                        if cv2.imwrite(str(path), frame):
                            print("Snapshot saved:", path)

            processed += 1

            _ = start

    finally:

        video_source.release()

        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        stats = pipeline.get_stats()

        print("\n========== Pipeline Statistics ==========")

        print("Frames processed:", stats["frames"])
        print("Full detections:", stats["full_detections"])
        print("Detection ratio:", stats["detection_ratio"])
        print("Detection successes:", stats["detection_successes"])
        print("Reads:", stats["reads"])
        print("Searches:", stats["searches"])
        print("Tracked frames:", stats["tracked_frames"])
        print("Lost events:", stats["lost_events"])
        print("Paper swaps:", stats["swaps"])
        print("ORB recoveries:", pipeline.tracker.orb_recoveries)
        print("State transitions:")

        for item in stats["state_summary"]["history"]:
            print(
                f"  frame {item['frame']:4d}: "
                f"{item['from']} -> {item['to']} ({item['reason']})"
            )

        found = pipeline.get_found_summary()

        print("Found words:", found["exact"])
        print("Doubtful words:", found["doubtful"])
        print("Missing words:", found["missing"])

        if args.stats:
            output_path = Path(args.stats)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(stats, file, indent=2)
            print("Statistics saved:", output_path)


if __name__ == "__main__":
    main()
