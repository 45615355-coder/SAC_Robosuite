"""Fixed-action physics/observation parity, true 500-step timeout and Subproc IO."""
from pathlib import Path
import sys
import unittest

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import make_env,read_config
from workflow import load_run_config,make_vector_env
from metrics import EpisodeMetrics
from test_rgb_contract import compare_rgb


class PBRSNativeTests(unittest.TestCase):
    def test_V1_and_PBRS_fixed_500_actions_keep_all_23_observations_physics_and_masks(self):
        runs=[];measurements={}
        for tag in ['visprio','visprio_pbrs']:
            env=make_env(read_config(ROOT/f'configs/stage1_osc_v3_{tag}.json'))
            rows=[]
            try:
                obs,initial=env.reset(seed=42)
                stats=EpisodeMetrics(42,initial['initialization'])
                self.assertEqual(env.task_steps,0)
                for step in range(1,501):
                    obs,reward,t,tr,info=env.step(np.zeros(3,np.float32))
                    self.assertFalse(t);self.assertEqual(tr,step==500)
                    self.assertEqual(obs.shape,(23,));self.assertTrue(np.isfinite(obs).all())
                    rows.append((obs.copy(),env.adapter.raw.sim.data.qpos.copy(),env.adapter.raw.sim.data.qvel.copy(),
                                 info.get('reward_native',reward),env.render().copy(),
                                 [getattr(env.last_vision,k).copy() for k in ['dirt','memory','known']]))
                    stats.update(reward,info)
                    if step%100==0:print(f'[固定动作] {tag} {step}/500',flush=True)
                measurements[tag]={'initialization':initial['initialization'],'episode':stats.finish(),
                                   'render_calls':env.adapter.render_calls,'pure_task_steps':500,
                                   'terminated':t,'truncated':tr}
                self.assertEqual(env.adapter.render_calls,502)
                if tag=='visprio_pbrs':
                    self.assertEqual(env.observer.calls,500)
                    self.assertGreater(info['reward_pbrs_phi_after_effective'],0)
                    measurements[tag]['scale_audit']=env.audit
                    measurements[tag]['native_reward_calls']=env.observer.calls
            finally:
                raw=env.adapter.raw;env.close();self.assertNotIn('reward',raw.__dict__)
            runs.append(rows)
        rgb_different=0
        for a,b in zip(*runs):
            for i in [0,1,2]:np.testing.assert_array_equal(a[i],b[i])
            self.assertEqual(a[3],b[3])
            for x,y in zip(a[5],b[5]):np.testing.assert_array_equal(x,y)
            maximum,channels=compare_rgb(a[4],b[4]);rgb_different+=int(channels>0)
        measurements.update(physics_observations_masks_native_reward_exact=True,
                            rgb_tolerance={'max_channel_difference':1,'max_changed_channels_per_frame':1},
                            rgb_differing_frames=rgb_different,policy_inference=False)
        type(self).measurements=measurements


class PBRSVectorTests(unittest.TestCase):
    def test_four_workers_500_steps_timeout_bootstrap_and_auto_reset(self):
        cfg=load_run_config(ROOT/'configs/sac_stage1_v3_visprio_pbrs.json')
        vec=make_vector_env(cfg)
        buffer=ReplayBuffer(4,vec.observation_space,vec.action_space,device='cpu',n_envs=4,handle_timeout_termination=True)
        try:
            obs=vec.reset();resets=vec.get_attr('reset_count')
            self.assertEqual(obs.shape,(4,23));self.assertEqual(resets,[1]*4)
            for step in range(1,501):
                previous=obs.copy()
                obs,rewards,dones,infos=vec.step(np.zeros((4,3),np.float32))
                self.assertTrue(np.isfinite(obs).all() and np.isfinite(rewards).all())
                np.testing.assert_array_equal(dones,np.full(4,step==500))
                for info in infos:
                    self.assertEqual(info['task_steps'],step)
                    self.assertIn('vision_target_source',info)
                    self.assertIn('reward_distance_pbrs',info)
                    self.assertFalse(info['reward_pbrs_absorbing'])
                if step%100==0:print(f'[4-worker固定动作] {step}/500',flush=True)
            self.assertEqual(vec.get_attr('reset_count'),[2]*4)
            terminal=np.array([i['terminal_observation'] for i in infos])
            for info in infos:
                self.assertTrue(info['TimeLimit.truncated'])
                self.assertEqual(info['termination_reason'],'horizon')
                self.assertGreater(info['reward_pbrs_phi_after_effective'],0)
                self.assertLess(abs(info['episode_metrics']['pbrs_telescoping_error']),1e-12)
            buffer.add(previous,terminal,np.zeros((4,3),np.float32),rewards,dones,infos)
            self.assertTrue(buffer.timeouts[0].all())
            sample=buffer.sample(4)
            self.assertFalse(sample.dones.any())  # timeout transitions bootstrap, unlike natural terminal.
            type(self).measurements={'n_envs':4,'worker_seeds':[i['episode_metrics']['seed'] for i in infos],
                'task_steps_per_worker':500,'timeout_mask':[bool(i['TimeLimit.truncated']) for i in infos],
                'reset_counts_after_500':vec.get_attr('reset_count'),'terminal_observation_shape':list(terminal.shape),
                'replay_timeout_bootstrap_verified':True,'network_updates':0,'renderers':vec.get_attr('opengl_renderer')}
        finally:vec.close()


if __name__=='__main__':unittest.main()
