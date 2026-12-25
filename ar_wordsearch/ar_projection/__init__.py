"""T5: Augmented-reality projection components."""

from .ar_compositor import ARCompositor
from .overlay_renderer import OverlayRenderer
from .perspective_projector import PerspectiveProjector
from .status_bar import StatusBar

__all__ = ["ARCompositor", "OverlayRenderer", "PerspectiveProjector", "StatusBar"]
