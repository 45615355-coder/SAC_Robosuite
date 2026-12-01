"""PBRS mathematics, real upstream reward fixtures, bindings and log contracts."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import PBRS_REVISION,make_env,read_config,validate_config
from pbrs_reward import PBRSRewardWrapper,potential_delta,proximity_potential,scale_audit
from metrics import EpisodeMetrics,summarize
from workflow import load_run_config,load_bound_model,save_bound_model,validate_training_config,write_json,write_evaluation
from test_stall_reward import FixtureEnv


class PBRSFixture(FixtureEnv):
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        self.osc=SimpleNamespace(config={'task_horizon':500})
        self.adapter.raw.distance=.1
        self.adapter.raw._get_wipe_information=lambda:(0.,None,np.array([self.adapter.raw.distance,0.,0.]))
        self.next_distance=None
        return obs,info

    def step(self,action):
        if self.next_distance is not None:self.adapter.raw.distance=self.next_distance
        return super().step(action)


class PotentialMathTests(unittest.TestCase):
    def test_static_away_and_complete_cycles_nonpositive_both_return_conventions(self):
        gamma,k=.99,.04023749061125219
        for phi in np.linspace(0,1,101):
            self.assertLessEqual(potential_delta(phi,phi,gamma,k),0.)
            for lower in np.linspace(0,phi,9):
                if lower<phi:self.assertLess(potential_delta(phi,lower,gamma,k),0.)
                a=potential_delta(phi,lower,gamma,k);b=potential_delta(lower,phi,gamma,k)
                self.assertLessEqual(a+b,1e-16)
                self.assertLessEqual(a+gamma*b,1e-16)
        rng=np.random.default_rng(712)
        for _ in range(100):
            phis=rng.uniform(0,1,100).tolist();phis.append(phis[0])
            f=[potential_delta(a,b,gamma,k) for a,b in zip(phis,phis[1:])]
            self.assertLessEqual(sum(f),1e-15)
            self.assertLessEqual(sum(gamma**i*r for i,r in enumerate(f)),1e-15)

    def test_discounted_telescoping_random_states_and_no_clipping(self):
        rng=np.random.default_rng(901);gamma,k=.99,.04
        for length in [1,2,50,500]:
            phis=rng.uniform(0,1,length+1)
            for terminated in [False,True]:
                rewards=[potential_delta(a,b,gamma,k,terminated=terminated and i==length-1)
                         for i,(a,b) in enumerate(zip(phis,phis[1:]))]
                expected=k*(gamma**length*(0 if terminated else phis[-1])-phis[0])
                self.assertAlmostEqual(sum(gamma**i*r for i,r in enumerate(rewards)),expected,places=14)
                self.assertGreaterEqual(min(rewards),-k-1e-15)
                self.assertLessEqual(max(rewards),gamma*k+1e-15)


class PBRSFixtureTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read_config(ROOT/'configs/stage1_osc_v3_visprio_pbrs.json')
        self.inner=PBRSFixture();self.env=PBRSRewardWrapper(self.inner,self.cfg['pbrs_reward'])
        self.env.reset()

    def tearDown(self):self.env.close()

    def step(self):
        before=self.env.observer.calls
        obs,r,t,tr,info=self.env.step(np.zeros(3))
        self.assertEqual(self.env.observer.calls,before+1)
        self.assertIs(obs,self.inner.observation)
        self.assertAlmostEqual(math.fsum(info['reward_components_corrected'].values()),r,places=12)
        self.assertAlmostEqual(info['reward_native']-info['reward_distance_native']+info['reward_distance_pbrs'],r,places=12)
        for key in info['reward_components_native']:
            if key!='reach':self.assertEqual(info['reward_components_native'][key],info['reward_components_corrected'][key],key)
        self.assertNotIn('reward_stall_active',info)
        return obs,r,t,tr,info

    def test_scale_guard_and_centroid_jump_smaller_than_one_marker(self):
        raw=self.env.adapter.raw;a=self.env.audit
        self.assertAlmostEqual(a['k']/a['one_marker_reward'],.025)
        self.assertAlmostEqual(a['k']/a['completion_reward'],1.25/25.5)
        self.assertLess(a['collision_limit_penalty'],a['safe_500_step_shaping_lower_bound'])
        raw.distance=0.;self.inner.next_distance=100.
        raw.next_new=[SimpleNamespace(visual_geoms=['dirt'])]
        _,r,t,tr,info=self.step()
        self.assertAlmostEqual(info['reward_distance_pbrs'],-a['k'])
        self.assertGreaterEqual(r,a['one_marker_reward']-a['k']-1e-12)
        raw.distance=100.;self.inner.next_distance=0.;raw.next_new=[]
        _,r,t,tr,info=self.step()
        self.assertAlmostEqual(info['reward_distance_pbrs'],.99*a['k'])
        with self.assertRaises(ValueError):scale_audit(raw,{**self.cfg['pbrs_reward'],'coefficient':1.},500)

    def test_contact_press_preserved_and_stationary_total_may_remain_positive(self):
        raw=self.env.adapter.raw;raw.force=8.;raw.ncon=3
        _,r,_,_,info=self.step()
        self.assertLess(info['reward_distance_pbrs'],0)
        self.assertGreater(info['reward_components_corrected']['contact'],0)
        self.assertGreater(info['reward_components_corrected']['press'],0)
        self.assertGreater(r,0)  # The claim is about the distance term, not all stall income.

    def test_all_natural_terminal_types_absorb_and_keep_native_parts(self):
        for mode in ['success','collision','limit']:
            self.env.reset();raw=self.env.adapter.raw
            if mode=='success':
                raw.wiped_markers=[object() for _ in range(99)]
                raw.next_new=[SimpleNamespace(visual_geoms=['last'])]
            else:setattr(raw,mode,True)
            _,r,terminated,truncated,info=self.step()
            self.assertTrue(terminated);self.assertFalse(truncated)
            self.assertTrue(info['reward_pbrs_absorbing'])
            self.assertEqual(info['reward_pbrs_phi_after_effective'],0)
            self.assertAlmostEqual(info['reward_distance_pbrs'],-info['reward_pbrs_k']*info['reward_pbrs_phi_before'])
            if mode=='success':
                self.assertGreater(info['reward_components_corrected']['complete'],0)
                self.assertGreater(r,0)
            else:self.assertLess(r,info['reward_components_native']['collision_limit'])

    def test_overforce_acceleration_penalties_preserved(self):
        raw=self.env.adapter.raw;raw.force=70;raw.ncon=3;raw.ee_accel_penalty=.1
        raw.robots[0].recent_ee_acc['right'].current[:]=2
        _,r,_,_,info=self.step()
        self.assertLess(r,0)
        for key in ['excess_force','acceleration']:
            self.assertLess(info['reward_components_native'][key],0)
            self.assertEqual(info['reward_components_native'][key],info['reward_components_corrected'][key])

    def test_500_step_truncation_retains_phi_and_metrics_double_track(self):
        stats=EpisodeMetrics(42)
        for i in range(1,501):
            _,r,t,tr,info=self.step();stats.update(r,info)
            self.assertFalse(t);self.assertEqual(tr,i==500)
        self.assertGreater(info['reward_pbrs_phi_after_effective'],0)
        self.assertEqual(info['reward_pbrs_phi_after_effective'],info['reward_pbrs_phi_after_state'])
        episode=stats.finish();summary=summarize([episode])
        self.assertLess(abs(episode['pbrs_telescoping_error']),1e-12)
        self.assertAlmostEqual(episode['total_reward_native']-episode['total_distance_reward_native']+episode['total_distance_reward_pbrs'],episode['total_reward_corrected'])
        self.assertEqual(summary['mean_total_reward_native'],episode['total_reward_native'])
        self.assertEqual(self.env.observer.calls,500)
        with tempfile.TemporaryDirectory() as d:
            write_evaluation(d,{'summary':summary,'episodes':[episode]})
            self.assertIn('total_distance_reward_pbrs',(Path(d)/'episodes.csv').read_text().splitlines()[0])

    def test_no_history_gate_and_truth_changes_do_not_touch_23d_input(self):
        with patch('pbrs_reward.proximity_potential',side_effect=[.1,.9]):
            a,ra,*_=self.step()
        with patch('pbrs_reward.proximity_potential',side_effect=[.9,.1]):
            b,rb,*_=self.step()
        self.assertIs(a,b);self.assertNotEqual(ra,rb)
        raw=self.env.adapter.raw;raw.distance=.1
        _,a,_,_,_=self.step();self.inner.task_steps=200
        _,b,_,_,_=self.step();self.assertEqual(a,b)
        for key in ['adapter','osc','vision','last_vision','initial_vision','last_position','config']:
            self.assertIs(getattr(self.env,key),getattr(self.inner,key))
        np.testing.assert_array_equal(self.env.render(),self.inner.render())

    def test_unsafe_early_exit_lower_than_safe_stall_raw_and_discounted_returns(self):
        outcomes=[]
        for force,ncon in [(0.,0),(8.,3)]:
            for unsafe_at in [1,50,499]:
                totals={}
                for mode in ['safe','collision','limit']:
                    self.env.reset();raw=self.env.adapter.raw;raw.distance=0.;raw.force=force;raw.ncon=ncon
                    rewards=[]
                    for i in range(1,501):
                        if mode!='safe' and i==unsafe_at:setattr(raw,mode,True)
                        _,r,t,tr,_=self.step();rewards.append(r)
                        if t or tr:break
                    totals[mode]=(sum(rewards),sum(.99**i*r for i,r in enumerate(rewards)))
                for mode in ['collision','limit']:
                    self.assertLess(totals[mode][0],totals['safe'][0])
                    self.assertLess(totals[mode][1],totals['safe'][1])
                outcomes.append(dict(force=force,unsafe_at=unsafe_at,returns=totals))
        type(self).measurements={'safe_stall_early_exit_cases':outcomes,'scale_audit':self.env.audit}

    def test_reward_source_hash_mismatch_refused(self):
        self.env.close();self.env=PBRSRewardWrapper(PBRSFixture(),{**self.cfg['pbrs_reward'],'native_reward_source_sha256':'0'*64})
        with self.assertRaisesRegex(ValueError,'source differs'):self.env.reset()


class PBRSBindingTests(unittest.TestCase):
    def test_config_only_environment_reward_differs_from_V1(self):
        a=load_run_config(ROOT/'configs/sac_stage1_v3_visprio.json')
        b=load_run_config(ROOT/'configs/sac_stage1_v3_visprio_pbrs.json')
        self.assertEqual(a['training'],b['training']);self.assertEqual(a['evaluation'],b['evaluation'])
        env=copy.deepcopy(b['environment']);env.pop('pbrs_reward');env['environment_revision']=a['environment']['environment_revision']
        self.assertEqual(a['environment'],env)
        b['training']['sac']['gamma']=.98
        with self.assertRaisesRegex(ValueError,'gamma'):validate_training_config(b)

    def test_old_and_new_revision_bindings_reject_every_cross_pair(self):
        class ShapeEnv(gym.Env):
            observation_space=gym.spaces.Box(-np.inf,np.inf,(23,),np.float32)
            action_space=gym.spaces.Box(-1,1,(3,),np.float32)
        torch.set_num_threads(1)
        configs=[load_run_config(ROOT/'configs'/name) for name in ['sac_stage1.json','sac_stage1_v3_visprio.json','sac_stage1_v3_stallreward.json','sac_stage1_v3_visprio_pbrs.json']]
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for i,cfg in enumerate(configs):
                model=SAC('MlpPolicy',ShapeEnv(),device='cpu',buffer_size=1,seed=731,gamma=.99)
                p=Path(d)/f'{i}.zip';save_bound_model(model,p,cfg);paths.append(p)
            for i,p in enumerate(paths):
                loaded,cfg=load_bound_model(p,device='cpu');self.assertTrue(cfg['binding_verified']);self.assertEqual(loaded._n_updates,0)
                for j,other in enumerate(configs):
                    if i==j:continue
                    f=Path(d)/'override.json';write_json(f,other)
                    with self.assertRaisesRegex(ValueError,'mismatch'):load_bound_model(p,f,device='cpu')
            wrong=copy.deepcopy(configs[-1]);wrong['environment']['pbrs_reward']['coefficient']=.5
            with self.assertRaises(ValueError):validate_config(wrong['environment'])
            wrong=copy.deepcopy(configs[1]);wrong['environment']['pbrs_reward']=configs[-1]['environment']['pbrs_reward']
            with self.assertRaises(ValueError):validate_config(wrong['environment'])


if __name__=='__main__':unittest.main()
