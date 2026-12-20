import cv2
import numpy as np


# ==========================================
# 1. Pose Smoother
# ==========================================

class PoseSmoother:
    """
    Smooth the four grid corners with an exponential moving average
    to remove small frame to frame jitter.
    """

    def __init__(self, alpha=0.75):

        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]!")

        self.alpha = alpha
        self.corners = None

    def update(self, corners):

        corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        if self.corners is None:
            self.corners = corners.copy()
        else:
            self.corners = (
                self.alpha * corners
                + (1.0 - self.alpha) * self.corners
            )

        return self.corners.copy()

    def reset(self):
        self.corners = None


# ==========================================
# 2. Pose Tracker
# ==========================================

class PoseTracker:
    """
    Track the grid corners in the video with Lucas-Kanade Optical Flow
    and RANSAC homography.

    Idea:
    1. On init (after T2 detection) find good features inside the grid
       in the current frame. Their positions in the warped (canonical)
       grid are stored.
    2. On every new frame:
       - run LK optical flow from the previous frame to the new frame
       - keep good points
       - estimate the homography (canonical -> frame) with RANSAC
       - compute the new grid corners and the reprojection error
       - stop tracking if too few points or the error is high
    3. If LK fails on fast motion, try ORB feature matching between
       the previous frame (inside the tracked grid) and the new frame.
    4. Refresh the feature points from time to time to keep tracking.

    The canonical grid is the same square (warp_size x warp_size) that
    T2 uses, so warped cells stay directly compatible with T3.
    """

    def __init__(
        self,
        warp_size=700,
        max_corners=200,
        quality_level=0.01,
        min_distance=8,
        lk_window=(21, 21),
        lk_max_level=3,
        ransac_reproj_threshold=3.0,
        min_tracked_points=15,
        max_reprojection_error=2.5,
        min_inlier_ratio=0.5,
        keypoint_refresh_frames=30,
        orb_fallback=True,
        orb_nfeatures=1000,
        orb_ratio=0.75,
        orb_min_matches=8,
        orb_min_inliers=8,
        smoother=None
    ):

        if warp_size < 100:
            raise ValueError("warp_size is too small!")

        if min_tracked_points < 4:
            raise ValueError("min_tracked_points must be at least 4!")

        self.warp_size = warp_size
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.lk_window = tuple(lk_window)
        self.lk_max_level = lk_max_level
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.min_tracked_points = min_tracked_points
        self.max_reprojection_error = max_reprojection_error
        self.min_inlier_ratio = min_inlier_ratio
        self.keypoint_refresh_frames = keypoint_refresh_frames

        self.orb_fallback = orb_fallback
        self.orb_ratio = orb_ratio
        self.orb_min_matches = orb_min_matches
        self.orb_min_inliers = orb_min_inliers

        if orb_fallback:
            self.orb = cv2.ORB_create(nfeatures=orb_nfeatures)
            self.orb_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            self.orb = None
            self.orb_matcher = None

        self.smoother = smoother if smoother is not None else PoseSmoother()

        size = warp_size - 1

        # Corners of the canonical (warped) square: TL, TR, BR, BL
        self.canonical_square = np.array([
            [0, 0],
            [size, 0],
            [size, size],
            [0, size]
        ], dtype=np.float32)

        self.lk_criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.01
        )

        self.active = False
        self.prev_gray = None
        self.prev_points = None
        self.canonical_points = None
        self.corners = None
        self.H_to_warp = None
        self.H_from_warp = None
        self.tracked_frames = 0
        self.total_tracked_frames = 0
        self.orb_recoveries = 0

    # --------------------------------------
    # Helpers
    # --------------------------------------

    @staticmethod
    def to_gray(image):

        if image is None or image.size == 0:
            raise ValueError("Input frame is empty or None!")

        if len(image.shape) == 2:
            return image.copy()

        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def compute_homography(self, corners):
        """Return H_to_warp (frame -> canonical) and H_from_warp."""

        corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        H_to_warp = cv2.getPerspectiveTransform(
            corners,
            self.canonical_square
        )

        H_from_warp = np.linalg.inv(H_to_warp)

        return H_to_warp, H_from_warp

    def _detect_features(self, gray, corners):

        mask = np.zeros(gray.shape, dtype=np.uint8)

        cv2.fillConvexPoly(
            mask,
            corners.astype(np.int32),
            255
        )

        # Stay a little inside the grid border
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.erode(mask, kernel)

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=7
        )

        return points

    @staticmethod
    def _project_canonical(H_canonical_to_frame, canonical_points):

        canonical = np.asarray(canonical_points, dtype=np.float32).reshape(-1, 2)

        homogeneous = cv2.convertPointsToHomogeneous(canonical).reshape(-1, 3)
        projected = (H_canonical_to_frame @ homogeneous.T).T
        projected = projected[:, :2] / projected[:, 2:3]

        return projected

    # --------------------------------------
    # Start tracking
    # --------------------------------------

    def init(self, frame, corners):

        gray = self.to_gray(frame)

        corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        H_to_warp, H_from_warp = self.compute_homography(corners)

        points = self._detect_features(gray, corners)

        if points is None or len(points) < self.min_tracked_points:
            self.active = False
            return {
                "success": False,
                "reason": "not_enough_features"
            }

        canonical = cv2.perspectiveTransform(
            points.astype(np.float32),
            H_to_warp
        )

        self.active = True
        self.prev_gray = gray
        self.prev_points = points.astype(np.float32)
        self.canonical_points = canonical.astype(np.float32)
        self.corners = corners.copy()
        self.H_to_warp = H_to_warp
        self.H_from_warp = H_from_warp
        self.tracked_frames = 0

        self.smoother.reset()
        self.smoother.update(corners)

        return {
            "success": True,
            "corners": corners.copy(),
            "H_to_warp": H_to_warp,
            "H_from_warp": H_from_warp,
            "tracked_points": int(len(points)),
            "reprojection_error": 0.0,
            "inlier_ratio": 1.0,
            "method": "init"
        }

    # --------------------------------------
    # Fail result
    # --------------------------------------

    def _fail(self, reason, tracked_points=0, reprojection_error=None):

        self.active = False

        return {
            "success": False,
            "reason": reason,
            "tracked_points": int(tracked_points),
            "reprojection_error": reprojection_error
        }

    # --------------------------------------
    # Validate corners
    # --------------------------------------

    @staticmethod
    def _corners_valid(corners, width, height, margin_ratio=0.15):

        polygon = corners.astype(np.float32)

        if not cv2.isContourConvex(polygon.reshape(-1, 1, 2)):
            return False

        area = abs(cv2.contourArea(polygon))

        if area < 100:
            return False

        margin_x = width * margin_ratio
        margin_y = height * margin_ratio

        if (
            corners[:, 0].min() < -margin_x
            or corners[:, 0].max() > width + margin_x
            or corners[:, 1].min() < -margin_y
            or corners[:, 1].max() > height + margin_y
        ):
            return False

        return True

    # --------------------------------------
    # Finish tracking: validate and update state
    # --------------------------------------

    def _finish_tracking(
        self,
        good_canonical,
        good_new,
        H_canonical_to_frame,
        inliers,
        gray,
        method
    ):

        good_canonical = np.asarray(good_canonical, dtype=np.float32).reshape(-1, 2)
        good_new = np.asarray(good_new, dtype=np.float32).reshape(-1, 2)

        tracked_points = int(len(good_new))

        if H_canonical_to_frame is None or inliers is None:
            return self._fail(
                "homography_failed",
                tracked_points=tracked_points
            )

        inliers = inliers.reshape(-1).astype(bool)
        inlier_count = int(inliers.sum())

        min_points = (
            self.orb_min_inliers
            if method == "orb"
            else self.min_tracked_points
        )

        if inlier_count < min_points:
            return self._fail(
                "too_few_inliers",
                tracked_points=inlier_count
            )

        projected = self._project_canonical(
            H_canonical_to_frame,
            good_canonical
        )

        errors = np.linalg.norm(projected - good_new, axis=1)
        inlier_error = float(errors[inliers].mean())
        inlier_ratio = float(inlier_count / tracked_points)

        if inlier_ratio < self.min_inlier_ratio:
            return self._fail(
                "low_inlier_ratio",
                tracked_points=inlier_count,
                reprojection_error=inlier_error
            )

        if inlier_error > self.max_reprojection_error:
            return self._fail(
                "high_reprojection_error",
                tracked_points=inlier_count,
                reprojection_error=inlier_error
            )

        # New corners: canonical square corners projected to the frame
        raw_corners = cv2.perspectiveTransform(
            self.canonical_square.reshape(-1, 1, 2),
            H_canonical_to_frame
        ).reshape(4, 2).astype(np.float32)

        height, width = gray.shape[:2]

        if not self._corners_valid(raw_corners, width, height):
            return self._fail(
                "invalid_corners",
                tracked_points=inlier_count,
                reprojection_error=inlier_error
            )

        smoothed = self.smoother.update(raw_corners)

        H_to_warp, H_from_warp = self.compute_homography(smoothed)

        # A failed LK attempt can set active to False before ORB recovers,
        # so make sure a successful track always keeps the tracker active.
        self.active = True
        self.prev_gray = gray
        self.corners = smoothed
        self.H_to_warp = H_to_warp
        self.H_from_warp = H_from_warp

        if method == "orb":
            # ORB points are sparse: rebuild LK points for the next frames
            self.orb_recoveries += 1
            self._refresh_features(gray, smoothed, H_to_warp)
        else:
            # Keep only inlier points for the next frame
            self.prev_points = good_new[inliers].reshape(-1, 1, 2).astype(np.float32)
            self.canonical_points = good_canonical[inliers].reshape(-1, 1, 2).astype(np.float32)

        self.tracked_frames += 1
        self.total_tracked_frames += 1

        # Refresh features from time to time (LK only)
        if (
            method == "lk"
            and self.tracked_frames % self.keypoint_refresh_frames == 0
        ):
            self._refresh_features(gray, smoothed, H_to_warp)

        return {
            "success": True,
            "reason": "tracked",
            "method": method,
            "corners": smoothed.copy(),
            "raw_corners": raw_corners,
            "H_to_warp": H_to_warp,
            "H_from_warp": H_from_warp,
            "tracked_points": int(inlier_count),
            "inlier_ratio": round(inlier_ratio, 4),
            "reprojection_error": round(inlier_error, 4)
        }

    # --------------------------------------
    # Lucas-Kanade tracking
    # --------------------------------------

    def _track_lk(self, gray):

        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_points,
            None,
            winSize=self.lk_window,
            maxLevel=self.lk_max_level,
            criteria=self.lk_criteria
        )

        if next_points is None or status is None:
            return None, "optical_flow_failed", 0

        status = status.reshape(-1)

        good_new = next_points[status == 1].reshape(-1, 2)
        good_canonical = self.canonical_points[status == 1].reshape(-1, 2)

        tracked_points = int(len(good_new))

        if tracked_points < self.min_tracked_points:
            return None, "too_few_points", tracked_points

        H_canonical_to_frame, inliers = cv2.findHomography(
            good_canonical.astype(np.float32),
            good_new.astype(np.float32),
            cv2.RANSAC,
            self.ransac_reproj_threshold
        )

        if H_canonical_to_frame is None or inliers is None:
            return None, "homography_failed", tracked_points

        return (
            (good_canonical, good_new, H_canonical_to_frame, inliers),
            None,
            tracked_points
        )

    # --------------------------------------
    # ORB fallback (fast motion)
    # --------------------------------------

    def _track_orb(self, gray):

        if not self.orb_fallback or self.orb is None:
            return None

        # Only features inside the tracked grid: the grid is one plane.
        # Features from the table or the wall move differently and give
        # a wrong homography.
        mask = np.zeros(self.prev_gray.shape, dtype=np.uint8)

        cv2.fillConvexPoly(
            mask,
            self.corners.astype(np.int32),
            255
        )

        keypoints_prev, descriptors_prev = self.orb.detectAndCompute(
            self.prev_gray,
            mask
        )

        keypoints_cur, descriptors_cur = self.orb.detectAndCompute(
            gray,
            None
        )

        if (
            descriptors_prev is None
            or descriptors_cur is None
            or len(keypoints_prev) < self.orb_min_matches
            or len(keypoints_cur) < self.orb_min_matches
        ):
            return None

        matches = self.orb_matcher.knnMatch(
            descriptors_prev,
            descriptors_cur,
            k=2
        )

        good = []

        for pair in matches:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < self.orb_ratio * second.distance:
                good.append(first)

        if len(good) < self.orb_min_matches:
            return None

        prev_points = np.float32([
            keypoints_prev[match.queryIdx].pt for match in good
        ]).reshape(-1, 1, 2)

        cur_points = np.float32([
            keypoints_cur[match.trainIdx].pt for match in good
        ]).reshape(-1, 2)

        canonical = cv2.perspectiveTransform(
            prev_points,
            self.H_to_warp
        ).reshape(-1, 2)

        H_canonical_to_frame, inliers = cv2.findHomography(
            canonical.astype(np.float32),
            cur_points.astype(np.float32),
            cv2.RANSAC,
            self.ransac_reproj_threshold
        )

        if H_canonical_to_frame is None or inliers is None:
            return None

        return canonical, cur_points, H_canonical_to_frame, inliers

    # --------------------------------------
    # Track a new frame
    # --------------------------------------

    def track(self, frame):

        if not self.active:
            return self._fail("not_active")

        result = self._track_frame(frame)

        if not result["success"]:
            self.active = False

        return result

    def recover(self, frame):
        """
        Try to follow the paper again after one or more failed frames.
        The last good frame (prev_gray) is kept, so LK or ORB can match
        it directly to the current frame even with rotation or blur.
        """

        if (
            self.prev_gray is None
            or self.prev_points is None
            or self.corners is None
            or self.H_to_warp is None
        ):
            return self._fail("not_active")

        was_active = self.active

        self.active = True

        result = self._track_frame(frame)

        if not result["success"]:
            self.active = was_active

        return result

    def _track_frame(self, frame):

        gray = self.to_gray(frame)

        last_failure = None

        # 1. Lucas-Kanade
        lk_result, lk_reason, lk_points = self._track_lk(gray)

        if lk_result is not None:
            good_canonical, good_new, H, inliers = lk_result
            result = self._finish_tracking(
                good_canonical,
                good_new,
                H,
                inliers,
                gray,
                "lk"
            )
            if result["success"]:
                return result
            last_failure = result

        # 2. ORB fallback for fast motion or bad LK homography
        orb_result = self._track_orb(gray)

        if orb_result is not None:
            good_canonical, good_new, H, inliers = orb_result
            result = self._finish_tracking(
                good_canonical,
                good_new,
                H,
                inliers,
                gray,
                "orb"
            )
            if result["success"]:
                return result
            last_failure = result

        # 3. Tracking lost
        if last_failure is not None:
            return last_failure

        return self._fail(
            lk_reason or "tracking_failed",
            tracked_points=lk_points
        )

    # --------------------------------------
    # Refresh feature points
    # --------------------------------------

    def _refresh_features(self, gray, corners, H_to_warp):

        points = self._detect_features(gray, corners)

        if points is None or len(points) < self.min_tracked_points:
            return False

        canonical = cv2.perspectiveTransform(
            points.astype(np.float32),
            H_to_warp
        )

        self.prev_points = points.astype(np.float32)
        self.canonical_points = canonical.astype(np.float32)

        return True

    # --------------------------------------
    # Warp frame with the tracked pose
    # --------------------------------------

    def warp(self, frame):

        if not self.active or self.H_to_warp is None:
            return None

        return cv2.warpPerspective(
            frame,
            self.H_to_warp,
            (self.warp_size, self.warp_size)
        )

    # --------------------------------------
    # Stop tracking
    # --------------------------------------

    def stop(self):

        self.active = False
        self.prev_gray = None
        self.prev_points = None
        self.canonical_points = None
        self.corners = None
        self.H_to_warp = None
        self.H_from_warp = None
        self.tracked_frames = 0
        self.smoother.reset()
