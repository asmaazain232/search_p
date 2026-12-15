
import cv2
from pathlib import Path
from datetime import datetime
import time
from collections import deque
import statistics
class UnifiedVideoSource:
    def __init__(self, source_type, source):
        self.source_type = source_type
        self.source = source
        self.capture = None
        self.image_paths = []
        self.image_index = 0
    # ----------------------------------
    # Open Source
    # ----------------------------------
    def open(self):
        if self.source_type in ["camera", "video"]:
            self.capture = cv2.VideoCapture(self.source)
            if not self.capture.isOpened():
                print("Error: Could not open source!")
                return False
        elif self.source_type == "images":
            folder = Path(self.source)
            if not folder.exists():
                print("Error: Images folder not found!")
                return False
            extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
            for extension in extensions:
                self.image_paths.extend(folder.glob(extension))
            self.image_paths = sorted(self.image_paths)
            if not self.image_paths:
                print("Error: No images found!")
                return False
            print("Number of images:", len(self.image_paths))
        else:
            print("Error: Unknown source type!")
            return False
        return True
    # ----------------------------------
    # Read Frame
    # ----------------------------------
    def read(self):
        if self.source_type in ["camera", "video"]:
            ret, frame = self.capture.read()
            return ret, frame
        elif self.source_type == "images":
            if self.image_index >= len(self.image_paths):
                return False, None
            image_path = self.image_paths[self.image_index]
            frame = cv2.imread(str(image_path))
            self.image_index += 1
            if frame is None:
                print("Could not read:", image_path)
                return False, None
            return True, frame
        return False, None
    # ----------------------------------
    # Release Source
    # ----------------------------------
    def release(self):
        if self.capture is not None:
            self.capture.release()