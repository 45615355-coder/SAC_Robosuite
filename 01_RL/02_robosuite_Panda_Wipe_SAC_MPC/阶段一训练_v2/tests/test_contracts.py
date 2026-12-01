"""Behavioral contracts for RGB memory, input isolation, force scaling and episode semantics."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from env_factory import read_config
from native_adapter import classify_end
from observations import assemble_observation
from perception import RGBPerception


class PerceptionContracts(unittest.TestCase):
    def setUp(self):
        self.config = read_config()
        self.vision = RGBPerception(self.config['_camera'])
        self.image = np.full((256,256,3),220,np.uint8)
        self.image[110:126,100:124] = [100,65,25]

    def test_occluded_dirt_is_retained_and_revealed_table_clears(self):
        first = self.vision.update(self.image)
        original = first.memory.copy()
        self.assertGreater(original.sum(),0)
        occluded = self.image.copy();occluded[105:131,95:129] = [45,45,45]
        for _ in range(4): hidden = self.vision.update(occluded)
        np.testing.assert_array_equal(hidden.memory[original],np.ones(original.sum(),bool))
        self.assertGreater(hidden.retained_occluded_pixels,0)
        clean = np.full_like(self.image,220)
        one = self.vision.update(clean)
        self.assertTrue(one.memory.any())
        two = self.vision.update(clean)
        self.assertFalse(two.memory.any())
        self.assertFalse(two.target_valid)

    def test_reset_does_not_carry_dirt_to_next_episode(self):
        self.vision.update(self.image)
        self.vision.reset()
        result = self.vision.update(np.full_like(self.image,220))
        self.assertFalse(result.memory.any())
        self.assertEqual(self.vision.initial_pixels,0)
        self.assertFalse(result.target_valid)

    def test_tool_is_rgb_rectangle_and_missing_tool_has_invalid_flag(self):
        self.image[145:151,150:177] = [45,45,45]
        result = self.vision.update(self.image)
        self.assertTrue(result.tool_valid)
        np.testing.assert_allclose(result.tool_center_xy,[163,147.5],atol=1)
        missing = self.vision.update(np.full_like(self.image,220))
        self.assertFalse(missing.tool_valid)
        np.testing.assert_array_equal(missing.features[1:],0)

    def test_never_observed_pixels_remain_unknown(self):
        self.image[140:150,120:135] = [90,110,130]
        result = self.vision.update(self.image)
        self.assertFalse(result.known[145,125])
        self.assertFalse(result.memory[145,125])

    def test_narrow_tool_fragment_is_invalid_instead_of_a_false_center(self):
        self.image[145:148,150:162]=[45,45,45]
        result=self.vision.update(self.image)
        self.assertFalse(result.tool_valid)
        np.testing.assert_array_equal(result.features[1:],0)


class ObservationContracts(unittest.TestCase):
    def setUp(self):
        config = read_config()
        self.config = config['_observation']
        self.proprio = {'robot0_eef_pos':np.array([.15,0,.925]),'robot0_joint_pos':np.zeros(7)}
        self.limits = np.tile([-3.,3.],(7,1))
        vision = RGBPerception(config['_camera'])
        self.result = vision.update(np.full((256,256,3),220,np.uint8))

    def test_23d_force_over_60n_is_not_flattened_to_one(self):
        obs = assemble_observation(self.proprio,np.zeros(3),[0,0,90],self.limits,self.result,self.config)
        self.assertEqual(obs.shape,(23,))
        self.assertEqual(obs.dtype,np.float32)
        self.assertEqual(obs[15],1.5)
        self.assertEqual(obs[16],1.5)
        larger = assemble_observation(self.proprio,np.zeros(3),[0,0,200],self.limits,self.result,self.config)
        self.assertEqual(larger[15],2.5)

    def test_poisoned_task_truth_is_never_read(self):
        class AuditedDict(dict):
            def __getitem__(self,key):
                if key not in ('robot0_eef_pos','robot0_joint_pos'):raise AssertionError(f'Forbidden read: {key}')
                return super().__getitem__(key)
        base = assemble_observation(self.proprio,np.zeros(3),[0,0,2],self.limits,self.result,self.config)
        poisoned = AuditedDict(self.proprio, wipe_centroid=np.full(3,np.nan), proportion_wiped=np.nan,
                              **{'object-state':np.full(8,np.nan),'marker0_pos':np.full(3,np.nan)})
        checked = assemble_observation(poisoned,np.zeros(3),[0,0,2],self.limits,self.result,self.config)
        np.testing.assert_array_equal(base,checked)

    def test_schema_slices_cover_exactly_23_channels(self):
        ranges=[i for c in self.config['channels'] for i in range(*c['slice'])]
        self.assertEqual(ranges,list(range(23)))

    def test_distance_is_smooth_bounded_and_keeps_invalid_zero(self):
        values=[]
        for distance in [0.,.01,1.,3.,7.01,1000.]:
            self.result.features[3]=distance
            obs=assemble_observation(self.proprio,np.zeros(3),[0,0,0],self.limits,self.result,self.config)
            values.append(float(obs[20]))
            self.assertAlmostEqual(obs[20],np.tanh(distance/3.),places=6)
            self.assertTrue(0<=obs[20]<=1)
        self.assertTrue(all(a<=b for a,b in zip(values,values[1:])))
        self.assertGreater(values[1],0)


class EndContracts(unittest.TestCase):
    def test_natural_ends_and_timeouts(self):
        self.assertEqual(classify_end(False,False,False,False),(False,False,'running'))
        self.assertEqual(classify_end(False,False,False,True),(False,True,'horizon'))
        self.assertEqual(classify_end(True,False,False,False),(True,False,'success'))
        self.assertEqual(classify_end(False,True,False,False),(True,False,'collision'))
        self.assertEqual(classify_end(False,False,True,False),(True,False,'joint_limit'))
        self.assertEqual(classify_end(True,False,False,True),(True,False,'success'))


if __name__ == '__main__':unittest.main()
