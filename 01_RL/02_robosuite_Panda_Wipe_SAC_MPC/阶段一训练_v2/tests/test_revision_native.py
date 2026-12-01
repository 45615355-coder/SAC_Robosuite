"""Non-training native contract checks with fixed actions, not policy evaluation."""
from pathlib import Path
import hashlib
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import make_env,read_config
from test_rgb_contract import compare_rgb


class NativeRevisionTests(unittest.TestCase):
    def test_fixed_actions_preserve_physics_native_reward_and_r1_observations_for_500_steps(self):
        configs=[read_config(),read_config(ROOT/'configs/stage1_osc_v3_visprio.json'),
                 read_config(ROOT/'configs/stage1_osc_v3_stallreward.json')]
        trajectories=[];ready=[];measurements={};component_errors=[]
        rgb_stats={}
        # One live EGL context at a time. Interleaving llvmpipe contexts in one
        # process corrupts RGB in the unmodified baseline as well; Subproc uses
        # separate processes. Do not change production rendering for this fixture.
        for cfg in configs:
            env=make_env(cfg)
            try:
                obs,info=env.reset(seed=42)
                ready.append(obs.copy())
                self.assertEqual(info['initialization']['render_calls'],2)
                self.assertEqual(env.task_steps,0)
                self.assertLess(info['initialization']['ready_orientation_error_rad'],np.deg2rad(2))
                self.assertEqual(env.render().shape,(256,256,3))
                self.assertIsNotNone(env.last_vision)
                revision=cfg.get('environment_revision','wipe_rgb_force_state_v2')
                measurements[revision]={'initialization_steps':info['initialization']['steps_total'],
                    'reset_render_calls':info['initialization']['render_calls'],
                    'ready_clearance_m':info['initialization']['ready_clearance_m'],
                    'ready_orientation_error_rad':info['initialization']['ready_orientation_error_rad']}
                # Include the ready frame as well as all 500 task frames.
                def row_snapshot(obs, reward):
                    return (obs.copy(), env.adapter.raw.sim.data.qpos.copy(), float(reward),
                            env.render().copy(),
                            {key: hashlib.sha256(getattr(env.last_vision,key).tobytes()).hexdigest()
                             for key in ['dirt','memory','known']},
                            env.adapter.raw.sim.data.qvel.copy())
                rows=[row_snapshot(obs,0.)]
                for step in range(1,501):
                    obs,reward,term,trunc,info=env.step(np.zeros(3,np.float32))
                    self.assertFalse(term)
                    self.assertEqual(trunc,step==500)
                    self.assertEqual(info['task_steps'],step)
                    self.assertTrue(np.isfinite(obs).all())
                    rows.append(row_snapshot(obs,info.get('reward_native',reward)))
                    if 'reward_native' in info:
                        self.assertEqual(type(env.vision).__name__,'RGBPerception')
                        self.assertLess(abs(info['reward_component_sum_error']),1e-12)
                        component_errors.append(abs(info['reward_component_sum_error']))
                measurements[revision].update(task_steps=500,terminated=term,truncated=trunc)
                trajectories.append(rows)
                if hasattr(env,'observer'):self.assertEqual(env.observer.calls,500)
            finally:
                raw=env.adapter.raw
                env.close()
                self.assertNotIn('reward',raw.__dict__)
        np.testing.assert_array_equal(ready[0],ready[2])
        for step,(base,vis,rew) in enumerate(zip(*trajectories)):
            np.testing.assert_array_equal(base[0],rew[0])
            np.testing.assert_array_equal(base[1],vis[1])
            np.testing.assert_array_equal(base[1],rew[1])
            for tag,other in [('visprio',vis),('stallreward',rew)]:
                with self.subTest(branch=tag,step=step):
                    self.assertEqual(base[2],other[2])
                    self.assertEqual(base[4],other[4])
                    np.testing.assert_array_equal(base[5],other[5])
                    maximum,channels=compare_rgb(base[3],other[3])
                    stats=rgb_stats.setdefault(tag,dict(checked_frames=0,different_frames=0,
                        max_channel_difference=0,max_changed_channels_per_frame=0))
                    stats['checked_frames']+=1
                    stats['different_frames']+=int(channels>0)
                    stats['max_channel_difference']=max(stats['max_channel_difference'],maximum)
                    stats['max_changed_channels_per_frame']=max(stats['max_changed_channels_per_frame'],channels)
        type(self).measurements={'by_revision':measurements,'r1_observation_max_abs_difference':0.,
                                 'physics_native_reward_perception_exact_equal':True,
                                 'rgb_exact_equal':all(row['different_frames']==0 for row in rgb_stats.values()),
                                 'rgb_comparison_rule':{'max_channel_difference':1,
                                     'max_changed_channels_per_frame':1,'shape':[256,256,3],'dtype':'uint8'},
                                 'rgb_by_revision':rgb_stats,
                                 'max_native_reward_component_sum_error':max(component_errors)}


if __name__=='__main__':unittest.main()
