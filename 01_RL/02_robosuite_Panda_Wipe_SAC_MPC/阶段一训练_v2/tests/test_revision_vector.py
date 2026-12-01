"""Worker routing through SubprocVecEnv; no SAC model or learning."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from workflow import load_run_config,make_vector_env


class VectorRevisionTests(unittest.TestCase):
    def test_four_subprocess_workers_for_each_branch_reset_and_step_without_learning(self):
        measurements={}
        for branch in ['visprio','stallreward']:
            config=load_run_config(ROOT/f'configs/sac_stage1_v3_{branch}.json')
            vec=make_vector_env(config)
            try:
                obs=vec.reset()
                self.assertEqual(obs.shape,(4,23))
                obs,rewards,dones,infos=vec.step(np.zeros((4,3),np.float32))
                self.assertTrue(np.isfinite(obs).all() and np.isfinite(rewards).all())
                self.assertFalse(dones.any())
                self.assertEqual(vec.get_attr('reset_count'),[1]*4)
                for info in infos:
                    self.assertEqual(info['task_steps'],1)
                    if branch=='stallreward':
                        self.assertIn('reward_native',info)
                        self.assertEqual(info['reward_native'],info['reward_corrected'])
                    else:
                        self.assertIn('vision_target_source',info)
                        self.assertNotIn('reward_native',info)
                measurements[branch]={'n_envs':4,'observation_shape':list(obs.shape),
                                      'reset_count':vec.get_attr('reset_count'),
                                      'renderers':vec.get_attr('opengl_renderer'),
                                      'steps_per_worker':1,'sac_model_created':False}
            finally:vec.close()
        type(self).measurements=measurements


if __name__=='__main__':unittest.main()
