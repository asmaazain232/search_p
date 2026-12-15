
# import time

# from video_pipeline import PerformanceMonitor


# monitor = PerformanceMonitor(fps_window=30)

# print("========== Performance Monitor Test ==========")

# # Test 1: Stage timing
# monitor.start_frame()

# monitor.start_stage("Preprocessing")

# time.sleep(0.02)

# elapsed = monitor.end_stage("Preprocessing")

# assert elapsed > 0
# assert "Preprocessing" in monitor.get_stage_times()

# print("Stage timing: PASSED")


# # Test 2: Total frame time
# total = monitor.finish_frame(update_fps=False)

# assert total > 0
# assert monitor.get_total_frame_time() > 0

# print("Total frame time: PASSED")


# # Test 3: FPS calculation
# monitor.reset_fps()

# for _ in range(10):

#     monitor.start_frame()

#     time.sleep(0.02)

#     monitor.finish_frame()

# fps = monitor.get_fps()

# assert fps > 0

# print("FPS calculation: PASSED")
# print("Median FPS:", round(fps, 2))


# # Test 4: FPS window
# assert len(monitor.fps_samples) <= 30

# print("FPS window: PASSED")


# # Test 5: Reset
# monitor.reset()

# assert monitor.get_fps() == 0
# assert monitor.get_total_frame_time() == 0
# assert len(monitor.fps_samples) == 0

# print("Reset: PASSED")

# print("\nAll performance monitor tests passed!")


import time

from video_pipeline import PerformanceMonitor


monitor = PerformanceMonitor(fps_window=30)

print("========== Performance Monitor Test ==========")


# ======================================
# Test 1: Stage Timing
# ======================================

monitor.start_frame()

monitor.start_stage("Preprocessing")

time.sleep(0.02)

elapsed = monitor.end_stage("Preprocessing")

assert elapsed > 0
assert "Preprocessing" in monitor.get_stage_times()

print("Stage timing: PASSED")


# ======================================
# Test 2: Processing Time
# ======================================

processing_time = monitor.finish_processing()

assert processing_time > 0
assert monitor.get_processing_time() > 0

print("Processing time: PASSED")


# ======================================
# Test 3: Pipeline Cycle Time
# ======================================

time.sleep(0.02)

pipeline_time = monitor.finish_frame(
    update_fps=False
)

assert pipeline_time > processing_time

print("Pipeline cycle time: PASSED")


# ======================================
# Test 4: FPS Calculation
# ======================================

monitor.reset_fps()

for _ in range(10):

    monitor.start_frame()

    monitor.start_stage("Processing")

    time.sleep(0.02)

    monitor.end_stage("Processing")

    monitor.finish_processing()

    # Simulate display time
    time.sleep(0.01)

    monitor.finish_frame()

fps = monitor.get_median_fps()

assert fps > 0

print("FPS calculation: PASSED")
print("Median FPS:", round(fps, 2))


# ======================================
# Test 5: FPS Window
# ======================================

assert len(monitor.fps_samples) <= 30

print("FPS window: PASSED")


# ======================================
# Test 6: Reset FPS
# ======================================

monitor.reset_fps()

assert monitor.get_fps() == 0
assert len(monitor.fps_samples) == 0

print("Reset FPS: PASSED")


# ======================================
# Test 7: Reset Everything
# ======================================

monitor.reset()

assert monitor.get_fps() == 0
assert monitor.get_processing_time() == 0
assert monitor.get_pipeline_time() == 0
assert len(monitor.fps_samples) == 0

print("Reset everything: PASSED")


print("\nAll Performance Monitor Tests Passed!")
