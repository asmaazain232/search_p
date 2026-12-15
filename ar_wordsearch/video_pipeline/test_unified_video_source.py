
# import cv2
# from video_pipeline import UnifiedVideoSource

# # Initialize video source
# video_source = UnifiedVideoSource(
#     source_type="video",
#     source="../sample_videos/test_video.mp4"
# )

# # Open video
# if not video_source.open():
#     raise RuntimeError("Could not open video!")

# print("Video opened successfully!")

# frame_count = 0

# try:
#     while True:

#         # Read frame
#         ret, frame = video_source.read()

#         # Check end of video
#         if not ret or frame is None:
#             print("End of video reached!")
#             break

#         frame_count += 1

#         # Display frame information
#         print(
#             f"Frame {frame_count}: "
#             f"Shape = {frame.shape}"
#         )

#         # Display video
#         cv2.imshow("Video Source Test", frame)

#         # Press q to exit
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             print("User stopped the video.")
#             break

# finally:
#     video_source.release()
#     cv2.destroyAllWindows()

# print("\n========== Test Results ==========")
# print("Total frames read:", frame_count)
# print("Video source released successfully!")



import cv2
from video_pipeline import UnifiedVideoSource

video_source = UnifiedVideoSource(
    source_type="images",
    source="../test_images"
)

if not video_source.open():
    raise RuntimeError("Could not open images folder!")

print("Images folder opened successfully!")

image_count = 0

try:
    while True:
        ret, frame = video_source.read()

        if not ret or frame is None:
            print("End of images folder reached!")
            break

        image_count += 1

        print(f"Image {image_count}: Shape = {frame.shape}")

            # Resize image for display only
        height, width = frame.shape[:2]

        max_width = 900
        max_height = 650

        scale = min(
            max_width / width,
            max_height / height,
            1.0
        )

        display_width = int(width * scale)
        display_height = int(height * scale)

        display_frame = cv2.resize(
            frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow("Images Source Test", display_frame)

        if cv2.waitKey(0) & 0xFF == ord("q"):
            print("User stopped the test.")
            break

finally:
    video_source.release()
    cv2.destroyAllWindows()

print("\n========== Test Results ==========")
print("Total images read:", image_count)
print("Image source released successfully!")