"""RGB-only target fixtures; segmentation/memory and observation isolation checks."""
import copy
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from env_factory import read_config
from observations import assemble_observation
from perception import RGBPerception
from visual_priority import VisiblePriorityPerception


class VisibleTargetTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(ROOT/'configs/stage1_osc_v3_visprio.json')
        self.vision = VisiblePriorityPerception(self.config['_camera'], self.config['visual_target_selection'])
        self.legacy = RGBPerception(self.config['_camera'])
        self.rgb = np.zeros((48, 48, 3), np.uint8)

    def frame(self, visible=(), hidden=(), valid=True):
        dirt = np.zeros((48,48), bool)
        unknown = np.zeros_like(dirt)
        for x,y in visible: dirt[y,x] = True
        for x,y in hidden: unknown[y,x] = True
        return dirt, ~(dirt|unknown), unknown, np.array([10.,10.]), 4., valid

    def both(self, data):
        with patch.object(self.vision, 'segment', return_value=copy.deepcopy(data)):
            new = self.vision.update(self.rgb)
        with patch.object(self.legacy, 'segment', return_value=copy.deepcopy(data)):
            old = self.legacy.update(self.rgb)
        for key in ['memory','known','dirt','table','occluded']:
            np.testing.assert_array_equal(getattr(new,key),getattr(old,key))
        np.testing.assert_array_equal(self.vision.clear_counts,self.legacy.clear_counts)
        self.assertEqual(new.features[0],old.features[0])
        return new,old

    def test_visible_wins_even_if_occluded_memory_is_nearer(self):
        self.both(self.frame([(10,10),(30,10)]))
        new,old = self.both(self.frame([(30,10)],[(10,10)]))
        self.assertEqual(new.target_source,'visible')
        self.assertEqual(new.target_pixel_xy,[30,10])
        self.assertEqual(float(old.features[3]),0.)
        np.testing.assert_array_equal(new.features[1:],[1.,0.,5.])

    def test_all_occluded_falls_back_to_memory(self):
        self.both(self.frame([(12,10),(30,10)]))
        new,old = self.both(self.frame(hidden=[(12,10),(30,10)]))
        self.assertEqual(new.target_source,'memory')
        self.assertEqual(new.target_pixel_xy,[12,10])
        np.testing.assert_array_equal(new.features,old.features)

    def test_no_target_and_tool_invalid(self):
        new,_ = self.both(self.frame())
        self.assertFalse(new.target_valid)
        self.assertEqual(new.target_source,'none')
        np.testing.assert_array_equal(new.features,np.zeros(4))
        new,_ = self.both(self.frame([(30,10)],valid=False))
        self.assertTrue(new.target_valid)
        self.assertFalse(new.tool_valid)
        self.assertIsNone(new.target_pixel_xy)
        np.testing.assert_array_equal(new.features[1:],np.zeros(3))

    def test_nearest_tie_is_row_major_and_switch_is_immediate(self):
        new,_ = self.both(self.frame([(11,10),(9,10)]))
        self.assertEqual(new.target_pixel_xy,[9,10])
        new,_ = self.both(self.frame([(11,10)],[(9,10)]))
        self.assertEqual(new.target_pixel_xy,[11,10])
        self.assertEqual(new.target_source,'visible')

    def test_revealed_table_still_needs_two_confirmations_and_reset_clears(self):
        self.both(self.frame([(12,10)]))
        new,_ = self.both(self.frame())
        self.assertTrue(new.memory.any())
        new,_ = self.both(self.frame())
        self.assertFalse(new.memory.any())
        self.vision.reset()
        self.assertIsNone(self.vision.memory)

    def test_actual_rgb_pipeline_and_poisoned_truth_do_not_leak(self):
        image = np.full((256,256,3),220,np.uint8)
        image[110:126,100:124] = [100,65,25]
        image[145:151,150:177] = [45,45,45]
        result = self.vision.update(image)
        self.assertTrue(result.tool_valid and result.target_valid)
        self.assertEqual(result.target_source,'visible')
        x,y = result.target_pixel_xy
        self.assertTrue(result.dirt[y,x])
        class Audited(dict):
            def __getitem__(self,key):
                if key not in ['robot0_eef_pos','robot0_joint_pos']:raise AssertionError(key)
                return super().__getitem__(key)
        proprio = {'robot0_eef_pos':np.array([.15,0,.925]),'robot0_joint_pos':np.zeros(7)}
        poisoned = Audited(proprio,wiped_markers=object(),wipe_centroid=np.nan,proportion_wiped=np.nan)
        limits = np.tile([-3.,3.],(7,1))
        a = assemble_observation(proprio,np.zeros(3),[0,0,2],limits,result,self.config['_observation'])
        b = assemble_observation(poisoned,np.zeros(3),[0,0,2],limits,result,self.config['_observation'])
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(23,))
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(list(inspect.signature(self.vision.update).parameters),['rgb'])


if __name__=='__main__':unittest.main()
