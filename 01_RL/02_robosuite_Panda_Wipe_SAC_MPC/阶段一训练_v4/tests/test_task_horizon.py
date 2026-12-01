"""Native integration: initialization reserve, exactly two reset renders, 500 pure task steps."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import make_env,read_config,validate_config
from robosuite.utils.binding_utils import MjSim


class NativeTaskTests(unittest.TestCase):
    def test_native_horizon_must_cover_worst_case_initialization(self):
        config=read_config();config['env']['horizon']=600
        with self.assertRaisesRegex(ValueError,'initialization'):validate_config(config)

    def test_full_500_task_steps_after_initialization_and_only_two_renders(self):
        config=read_config();env=make_env(config)
        calls=[];original=MjSim.render
        def observed(sim,*args,**kwargs):
            calls.append(1);return original(sim,*args,**kwargs)
        try:
            with patch.object(MjSim,'render',observed):
                _,info=env.reset(seed=42)
            self.assertEqual(len(calls),2)
            self.assertEqual(info['initialization']['render_calls'],2)
            initial_steps=info['initialization']['native_steps_at_handoff']
            self.assertGreater(initial_steps,0)
            self.assertEqual(env.task_steps,0)
            self.assertLess(info['initialization']['ready_orientation_error_rad'],np.deg2rad(2))
            for step in range(1,501):
                obs,_,term,trunc,data=env.step(np.zeros(3))
                self.assertEqual(data['task_steps'],step)
                self.assertFalse(term)
                self.assertEqual(trunc,step==500)
                self.assertEqual(data['native_timestep'],initial_steps+step)
                self.assertTrue(np.isfinite(obs).all());self.assertLessEqual(obs[20],1)
            self.assertEqual(data['task_time_seconds'],25.)
            self.assertEqual(data['termination_reason'],'horizon')
            self.assertLess(data['native_timestep'],config['env']['horizon'])
        finally:env.close()


if __name__=='__main__':unittest.main()
