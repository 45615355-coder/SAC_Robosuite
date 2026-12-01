"""Fixed inputs, real CPU MuJoCo parity and 4-worker timeout bootstrap; no policy."""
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


class NoContactNativeTests(unittest.TestCase):
    def test_V1_and_v4_fixed_500_actions_identical_physics_23obs_masks(self):
        runs=[];measurements={}
        for name in ['stage1_osc_v3_visprio.json','stage1_osc_v4_visprio_pbrs_nocontact.json']:
            env=make_env(read_config(ROOT/'configs'/name));rows=[]
            try:
                obs,initial=env.reset(seed=42)
                ready=(obs.copy(),env.adapter.raw.sim.data.qpos.copy(),env.adapter.raw.sim.data.qvel.copy())
                stats=EpisodeMetrics(42,initial['initialization'])
                for step in range(1,501):
                    obs,r,t,tr,info=env.step(np.zeros(3,np.float32));stats.update(r,info)
                    self.assertFalse(t);self.assertEqual(tr,step==500)
                    rows.append((obs.copy(),env.adapter.raw.sim.data.qpos.copy(),env.adapter.raw.sim.data.qvel.copy(),
                        info.get('reward_native',r),env.render().copy(),
                        [getattr(env.last_vision,key).copy() for key in ['dirt','memory','known']]))
                    if step%100==0:print('[v4固定动作]',name,step,flush=True)
                self.assertEqual(env.adapter.render_calls,502)
                measurements[name]={'episode':stats.finish(),'native_reward_calls':getattr(getattr(env,'observer',None),'calls',500),
                    'render_calls':env.adapter.render_calls,'initialization':initial['initialization']}
                if 'nocontact' in name:
                    self.assertEqual(env.observer.calls,500)
                    self.assertGreater(info['reward_pbrs_phi_after_effective'],0)
            finally:env.close()
            runs.append((ready,rows))
        for a,b in zip(runs[0][0],runs[1][0]):np.testing.assert_array_equal(a,b)
        rgb_differences=0
        for a,b in zip(runs[0][1],runs[1][1]):
            for j in [0,1,2]:np.testing.assert_array_equal(a[j],b[j])
            self.assertEqual(a[3],b[3])
            for x,y in zip(a[5],b[5]):np.testing.assert_array_equal(x,y)
            _,changed=compare_rgb(a[4],b[4]);rgb_differences+=int(changed>0)
        type(self).measurements={'cases':measurements,'task_steps':500,'physics_23obs_masks_native_reward_exact':True,
            'rgb_differing_frames':rgb_differences,'rgb_tolerance':{'max_channel_difference':1,'max_changed_channels_per_frame':1},'policy_inference':False}


class NoContactVectorTests(unittest.TestCase):
    def test_four_workers_500_pure_steps_retain_phi_and_bootstrap(self):
        cfg=load_run_config(ROOT/'configs/sac_stage1_v4_visprio_pbrs_nocontact_500k.json')
        vec=make_vector_env(cfg)
        buffer=ReplayBuffer(4,vec.observation_space,vec.action_space,device='cpu',n_envs=4,handle_timeout_termination=True)
        try:
            obs=vec.reset();self.assertEqual(vec.get_attr('reset_count'),[1]*4)
            for step in range(1,501):
                previous=obs.copy();obs,rewards,dones,infos=vec.step(np.zeros((4,3),np.float32))
                self.assertTrue(np.isfinite(obs).all() and np.isfinite(rewards).all())
                np.testing.assert_array_equal(dones,np.full(4,step==500))
                for info in infos:
                    self.assertEqual(info['task_steps'],step)
                    self.assertFalse(info['reward_pbrs_absorbing'])
                    self.assertEqual(info['reward_components_corrected']['contact'],0.)
                    self.assertEqual(info['reward_components_corrected']['press'],0.)
                    self.assertIn('reward_contact_removed',info)
                if step%100==0:print('[v4 4-worker]',step,flush=True)
            terminal=np.array([info['terminal_observation'] for info in infos])
            for info in infos:
                self.assertTrue(info['TimeLimit.truncated']);self.assertEqual(info['termination_reason'],'horizon')
                self.assertGreater(info['reward_pbrs_phi_after_effective'],0)
                self.assertIn('total_contact_reward_removed',info['episode_metrics'])
                self.assertLess(abs(info['episode_metrics']['pbrs_telescoping_error']),1e-12)
            buffer.add(previous,terminal,np.zeros((4,3),np.float32),rewards,dones,infos)
            self.assertTrue(buffer.timeouts[0].all());self.assertFalse(buffer.sample(4).dones.any())
            self.assertEqual(vec.get_attr('reset_count'),[2]*4)
            type(self).measurements={'workers':4,'task_steps_per_worker':500,'worker_seeds':[i['episode_metrics']['seed'] for i in infos],
                'reset_counts':[2]*4,'timeout_bootstrap_verified':True,'renderers':vec.get_attr('opengl_renderer'),'network_updates':0}
        finally:vec.close()

if __name__=='__main__':unittest.main()
