"""Visual-only revision: change target priority, preserve segmentation and memory."""
import numpy as np

from perception import RGBPerception
from wrappers import WipeObservationWrapper


class VisiblePriorityPerception(RGBPerception):
    """RGB-only input; no simulator, force, progress or ground-truth argument."""
    def __init__(self, camera, selection):
        self.selection = selection
        super().__init__(camera)

    def update(self, rgb):
        result = super().update(rgb)
        # No added connected-component / minimum-area filter in this revision.
        visible = result.dirt
        use_visible = int(visible.sum()) >= self.selection['visible_min_pixels']
        candidates = visible if use_visible else result.memory
        result.target_valid = bool(candidates.any())
        result.target_source = 'visible' if use_visible else 'memory' if result.target_valid else 'none'
        result.target_pixel_xy = None
        result.features[1:] = 0
        if result.tool_valid and result.target_valid:
            yy, xx = np.nonzero(candidates)
            vectors = np.column_stack([xx, yy]) - result.tool_center_xy
            lengths = np.linalg.norm(vectors, axis=1)
            index = int(np.argmin(lengths))  # First row-major pixel wins ties.
            result.target_pixel_xy = [int(xx[index]), int(yy[index])]
            if lengths[index] > 1e-6:
                result.features[1:3] = vectors[index] / lengths[index]
            result.features[3] = lengths[index] / max(result.tool_scale_pixels, 1.)
        return result


class VisiblePriorityObservationWrapper(WipeObservationWrapper):
    def __init__(self, osc, config, camera, selection):
        super().__init__(osc, config, camera)
        self.vision = VisiblePriorityPerception(camera, selection)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info.update(vision_target_source=self.last_vision.target_source,
                    vision_target_pixel_xy=self.last_vision.target_pixel_xy)
        return obs, reward, terminated, truncated, info
