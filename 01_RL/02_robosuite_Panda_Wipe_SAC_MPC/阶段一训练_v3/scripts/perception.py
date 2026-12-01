"""RGB-only segmentation, conservative image memory and four visual features."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VisionResult:
    features: np.ndarray
    tool_valid: bool
    target_valid: bool
    tool_center_xy: np.ndarray
    tool_scale_pixels: float
    dirt: np.ndarray
    table: np.ndarray
    occluded: np.ndarray
    memory: np.ndarray
    known: np.ndarray
    cleared_pixels: int
    retained_occluded_pixels: int


class RGBPerception:
    """No simulator reference or task state is accepted by this class."""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.memory = None
        self.known = None
        self.clear_counts = None
        self.initial_pixels = 0

    def _roi(self, shape):
        h, w = shape
        mask = np.zeros((h, w), np.uint8)
        polygon = np.rint(np.array(self.config['roi_polygon_normalized_xy']) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(mask, [polygon], 1)
        return mask.astype(bool)

    def segment(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Expected uint8 RGB image HxWx3')
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        roi = self._roi(rgb.shape[:2])
        cfg = self.config['segmentation']
        dirt = cv2.inRange(hsv, np.array(cfg['dirt_hsv_lower']), np.array(cfg['dirt_hsv_upper'])).astype(bool) & roi
        table = (hsv[..., 1] <= cfg['table_max_saturation']) & (hsv[..., 2] >= cfg['table_min_value']) & roi
        dark = (hsv[..., 1] <= cfg['tool_max_saturation']) & (hsv[..., 2] <= cfg['tool_max_value']) & roi
        width = max(3,round(cfg['tool_horizontal_opening_width_at_256']*rgb.shape[0]/256))
        dark = cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,width),np.uint8))
        n, labels, stats, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
        minimum = cfg['tool_min_area_at_256'] * (rgb.shape[0] / 256) ** 2
        candidates = [i for i in range(1, n)
            if minimum <= stats[i, cv2.CC_STAT_AREA] <= cfg['tool_max_area_fraction'] * roi.sum()
            and stats[i, cv2.CC_STAT_WIDTH] / max(stats[i, cv2.CC_STAT_HEIGHT], 1) >= cfg['tool_min_aspect_ratio']
            and stats[i, cv2.CC_STAT_AREA] / max(stats[i, cv2.CC_STAT_WIDTH] * stats[i, cv2.CC_STAT_HEIGHT], 1) >= cfg['tool_min_rect_fill']]
        center, scale = np.zeros(2), 0.0
        valid=False
        if candidates:
            # Fixed frontal/overhead view: wiper is below wrist. Merge its two RGB-visible
            # side strips when the wrist covers the middle; never track a wrist shadow.
            selected = max(candidates, key=lambda i: centers[i,1])
            row_tolerance=cfg['tool_row_merge_pixels_at_256']*rgb.shape[0]/256
            merged=[i for i in candidates if abs(centers[i,1]-centers[selected,1])<=row_tolerance]
            left=min(stats[i,cv2.CC_STAT_LEFT] for i in merged)
            top=min(stats[i,cv2.CC_STAT_TOP] for i in merged)
            right=max(stats[i,cv2.CC_STAT_LEFT]+stats[i,cv2.CC_STAT_WIDTH]-1 for i in merged)
            bottom=max(stats[i,cv2.CC_STAT_TOP]+stats[i,cv2.CC_STAT_HEIGHT]-1 for i in merged)
            if right-left+1>=cfg['tool_min_merged_width_at_256']*rgb.shape[0]/256:
                center=np.array([(left+right)/2,(top+bottom)/2])
                scale=float(np.sqrt(sum(stats[i,cv2.CC_STAT_AREA] for i in merged)))
                valid=True
        unknown = roi & ~(dirt | table)
        dilation = round(self.config['memory']['occlusion_dilation_pixels_at_256'] * rgb.shape[0] / 256)
        if dilation:
            unknown = cv2.dilate(unknown.astype(np.uint8), np.ones((2 * dilation + 1, 2 * dilation + 1), np.uint8)).astype(bool) & roi
        # Border pixels around any occluder cannot safely count as a revealed table.
        table &= ~unknown
        unknown &= ~dirt
        return dirt, table, unknown, center, scale, valid

    def update(self, rgb):
        dirt, table, unknown, center, scale, valid = self.segment(rgb)
        if self.memory is None:
            self.memory = dirt.copy()
            self.known = dirt | table
            self.clear_counts = np.zeros(dirt.shape, dtype=np.uint16)
            self.initial_pixels = int(dirt.sum())
        previous = self.memory.copy()
        self.clear_counts[~table] = 0
        self.clear_counts[table] = np.minimum(self.clear_counts[table].astype(np.uint32) + 1, 65535)
        confirmed = table & (self.clear_counts >= self.config['memory']['clear_table_confirmations'])
        self.memory[confirmed] = False
        self.memory[dirt] = True
        self.clear_counts[dirt] = 0
        self.known |= dirt | table
        target_valid = bool(self.memory.any())
        features = np.zeros(4, np.float32)
        features[0] = np.clip(self.memory.sum() / max(self.initial_pixels, 1), 0, 1) if self.initial_pixels else 0
        if valid and target_valid:
            yy, xx = np.nonzero(self.memory)
            vectors = np.column_stack([xx, yy]) - center
            lengths = np.linalg.norm(vectors, axis=1)
            index = int(np.argmin(lengths))
            if lengths[index] > 1e-6:
                features[1:3] = vectors[index] / lengths[index]
            features[3] = lengths[index] / max(scale, 1.)
        return VisionResult(features, valid, target_valid, center, scale, dirt, table, unknown,
                            self.memory.copy(), self.known.copy(), int((previous & ~self.memory).sum()),
                            int((previous & unknown & self.memory).sum()))


def diagnostic_panel(rgb, result):
    """RGB, current classes, dirt memory and never-observed regions, left to right."""
    classes = np.zeros_like(rgb)
    classes[result.table] = [210, 210, 210]
    classes[result.dirt] = [180, 105, 20]
    classes[result.occluded] = [70, 100, 210]
    memory = rgb.copy()
    memory[result.memory] = [220, 50, 35]
    if result.tool_valid:
        cv2.circle(memory, tuple(np.rint(result.tool_center_xy).astype(int)), 3, (0, 255, 0), -1)
    known = np.zeros_like(rgb)
    known[result.known] = [170, 170, 170]
    known[result.memory] = [220, 50, 35]
    return np.concatenate([rgb, classes, memory, known], axis=1)
