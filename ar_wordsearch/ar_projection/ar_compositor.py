"""Connect T3 search results and T4 pose/occlusion data to the T5 AR view."""

import numpy as np

from .overlay_renderer import OverlayRenderer
from .perspective_projector import PerspectiveProjector
from .status_bar import StatusBar


class ARCompositor:
    """Build the T5 word overlay and project it onto the live camera frame."""

    def __init__(self, alpha=0.78, show_status=True):
        self.renderer = OverlayRenderer(alpha=alpha)
        self.projector = PerspectiveProjector(alpha=alpha)
        self.status_bar = StatusBar()
        self.show_status = bool(show_status)

    def draw(self, frame, result, H_from_warp=None, fps=None, warp_size=700):
        output = frame.copy()
        result = result or {}
        state = result.get("state", "SEARCH")
        colors = {}

        # Search results are expressed in the oriented grid used by T3.
        # T4's PoseTracker uses the original, unrotated canonical grid.
        if (
            state == "TRACK"
            and result.get("has_grid")
            and result.get("results")
            and H_from_warp is not None
        ):
            rows = int(result.get("read_rows") or 0)
            columns = int(result.get("read_columns") or 0)
            if rows > 0 and columns > 0:
                overlay, alpha_mask, colors = self.renderer.render(
                    (warp_size, warp_size),
                    rows,
                    columns,
                    result["results"],
                    occlusion_mask=result.get("occlusion_mask")
                )

                # OrientationResolver rotates the rectified image by
                # np.rot90(image, k=-rotation). Undo that rotation on
                # both overlay and alpha before using T4's H_from_warp.
                rotation = int(result.get("rotation", 0)) % 4
                if rotation:
                    overlay = np.rot90(overlay, k=rotation).copy()
                    alpha_mask = np.rot90(alpha_mask, k=rotation).copy()

                output = self.projector.composite(
                    output, overlay, alpha_mask, H_from_warp
                )

        if self.show_status:
            summary = result.get("found") or {}
            # Before T3 has searched, do not label every requested word
            # as missing; there is not yet a result.
            if not result.get("results"):
                summary = {"exact": [], "doubtful": [], "missing": []}
            tracking = result.get("tracking") or {}
            error = result.get("reprojection_error")
            if error is None:
                error = tracking.get("reprojection_error")
            output = self.status_bar.draw(
                output,
                summary,
                word_colors=colors,
                state=state,
                fps=fps,
                reprojection_error=error
            )

        return output
