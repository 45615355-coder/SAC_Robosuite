"""RGB roundoff bounds from a NVIDIA baseline self-repeat, not image similarity."""
import unittest

import numpy as np


def compare_rgb(reference, actual):
    """Accept at most one uint8 color channel differing by one per RGB frame."""
    if (reference.shape != (256, 256, 3) or actual.shape != reference.shape
            or reference.dtype != np.uint8 or actual.dtype != np.uint8):
        raise AssertionError('RGB shape/dtype must remain 256x256x3 uint8')
    delta = np.abs(reference.astype(np.int16) - actual.astype(np.int16))
    maximum = int(delta.max())
    channels = int(np.count_nonzero(delta))
    if maximum > 1 or channels > 1:
        raise AssertionError(f'RGB exceeds self-repeat bound: max={maximum}, changed_channels={channels}')
    return maximum, channels


class RGBComparisonTests(unittest.TestCase):
    def test_exact_and_one_channel_one_level_roundoff_are_accepted(self):
        frame = np.full((256, 256, 3), 128, np.uint8)
        self.assertEqual(compare_rgb(frame, frame.copy()), (0, 0))
        changed = frame.copy(); changed[10, 20, 0] += 1
        self.assertEqual(compare_rgb(frame, changed), (1, 1))
        self.assertEqual(compare_rgb(changed, frame), (1, 1))

    def test_larger_or_multiple_channel_changes_are_rejected(self):
        frame = np.full((256, 256, 3), 128, np.uint8)
        for mode in ['two_levels', 'two_channels', 'two_pixels', 'uint8_wraparound']:
            left, right = frame.copy(), frame.copy()
            if mode == 'two_levels': right[10, 20, 0] += 2
            elif mode == 'two_channels': right[10, 20, :2] += 1
            elif mode == 'two_pixels': right[10:12, 20, 0] += 1
            else: left[10, 20, 0] = 0; right[10, 20, 0] = 255
            with self.subTest(mode=mode), self.assertRaises(AssertionError):
                compare_rgb(left, right)

    def test_shape_and_dtype_changes_are_rejected(self):
        frame = np.full((256, 256, 3), 128, np.uint8)
        for changed in [frame.astype(np.float32), frame[:-1], frame[:, :, :1]]:
            with self.subTest(shape=changed.shape, dtype=changed.dtype), self.assertRaises(AssertionError):
                compare_rgb(frame, changed)


if __name__ == '__main__':
    unittest.main()
