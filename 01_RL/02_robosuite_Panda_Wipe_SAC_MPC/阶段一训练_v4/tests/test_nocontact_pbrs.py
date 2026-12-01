"""v4 reward intervention, inherited upstream reward, isolation and log contracts."""
import copy
import hashlib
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
from env_factory import read_config,validate_config,make_env,NO_CONTACT_REVISION
from nocontact_pbrs_reward import NoContactPBRSRewardWrapper
from pbrs_reward import PBRSRewardWrapper
from metrics import EpisodeMetrics,summarize
from workflow import load_run_config,validate_training_config,load_bound_model,save_bound_model,write_json,write_evaluation,apply_overrides,add_training_arguments
from test_pbrs import PBRSFixture

ENV='stage1_osc_v4_visprio_pbrs_nocontact.json'
CFG='sac_stage1_v4_visprio_pbrs_nocontact_500k.json'


class NoContactRewardTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read_config(ROOT/'configs'/ENV)
        self.inner=PBRSFixture();self.env=NoContactPBRSRewardWrapper(self.inner,self.cfg['pbrs_reward'])
        self.env.reset()
    def tearDown(self):self.env.close()
    def step(self):
        before=self.env.observer.calls
        obs,r,t,tr,info=self.env.step(np.zeros(3))
        self.assertIs(obs,self.inner.observation)
        self.assertEqual(self.env.observer.calls,before+1)
        self.assertAlmostEqual(r,info['reward_native']-info['reward_distance_native']-info['reward_contact_removed']-info['reward_press_removed']+info['reward_distance_pbrs'],places=12)
        self.assertAlmostEqual(r,math.fsum(info['reward_components_corrected'].values()),places=12)
        for key in info['reward_components_native']:
            if key not in ['reach','contact','press']:
                self.assertEqual(info['reward_components_native'][key],info['reward_components_corrected'][key])
        self.assertEqual(info['reward_components_corrected']['contact'],0.)
        self.assertEqual(info['reward_components_corrected']['press'],0.)
        self.assertNotIn('reward_stall_active',info)
        self.assertEqual(info['cumulative_return'],info['cumulative_return_corrected'])
        return obs,r,t,tr,info

    def test_zero_progress_0N_and_8N_every_step_and_cumulative_nonpositive(self):
        measurements=[]
        for distance in [0.,.1,100.]:
            for force,ncon in [(0.,0),(8.,3)]:
                self.env.reset();raw=self.env.adapter.raw;raw.distance=distance;raw.force=force;raw.ncon=ncon
                values=[];native=[];removed=[]
                for i in range(1,501):
                    _,r,t,tr,info=self.step();values.append(r);native.append(info['reward_native']);removed.append(info['reward_contact_press_removed'])
                    self.assertLessEqual(r,0.);self.assertLessEqual(sum(values),0.)
                    self.assertFalse(t);self.assertEqual(tr,i==500)
                measurements.append(dict(distance_m=distance,phi=info['reward_pbrs_phi_before'],force_N=force,
                    task_steps=500,single_min=min(values),single_max=max(values),corrected_undiscounted=sum(values),
                    corrected_discounted=sum(.99**i*r for i,r in enumerate(values)),native_undiscounted=sum(native),
                    contact_press_removed=sum(removed)))
        type(self).stall_measurements=measurements

    def test_safe_stall_beats_collision_and_limit_at_1_50_499_raw_and_discounted(self):
        cases=[]
        for force,ncon in [(0.,0),(8.,3)]:
            for distance in [0.,.1]:
                for unsafe_at in [1,50,499]:
                    totals={}
                    for mode in ['safe','collision','limit']:
                        self.env.reset();raw=self.env.adapter.raw;raw.distance=distance;raw.force=force;raw.ncon=ncon
                        rewards=[]
                        for i in range(1,501):
                            if mode!='safe' and i==unsafe_at:setattr(raw,mode,True)
                            _,r,t,tr,info=self.step();rewards.append(r)
                            if t or tr:break
                        totals[mode]=dict(steps=len(rewards),undiscounted=sum(rewards),discounted=sum(.99**i*r for i,r in enumerate(rewards)))
                        self.assertEqual(info['reward_pbrs_absorbing'],mode!='safe')
                    for mode in ['collision','limit']:
                        for metric in ['undiscounted','discounted']:
                            self.assertGreater(totals['safe'][metric],totals[mode][metric])
                    cases.append(dict(force_N=force,distance_m=distance,unsafe_at=unsafe_at,returns=totals))
        self.assertGreater(self.env.audit['safe_500_step_shaping_lower_bound'],self.env.audit['collision_limit_penalty'])
        type(self).safety_measurements=cases
        type(self).scale_measurements=dict(self.env.audit)

    def test_natural_terminals_absorb_and_timeout_retains_bootstrap_potential(self):
        for mode in ['success','collision','limit','timeout']:
            self.env.reset();raw=self.env.adapter.raw;raw.force=8.;raw.ncon=3
            if mode=='success':
                raw.wiped_markers=[object() for _ in range(99)];raw.next_new=[SimpleNamespace(visual_geoms=['last'])]
            elif mode=='timeout':self.inner.task_steps=499
            else:setattr(raw,mode,True)
            _,r,t,tr,info=self.step()
            self.assertEqual(t,mode!='timeout');self.assertEqual(tr,mode=='timeout')
            self.assertEqual(info['reward_pbrs_absorbing'],t)
            if t:self.assertEqual(info['reward_pbrs_phi_after_effective'],0.)
            else:self.assertGreater(info['reward_pbrs_phi_after_effective'],0.)
            if mode=='success':self.assertGreater(r,0.)
            if mode in ['collision','limit']:self.assertLess(r,0.)

    def test_wipe_progress_centroid_jump_and_force_acceleration_penalties_preserved(self):
        raw=self.env.adapter.raw;raw.distance=0.;self.inner.next_distance=100.
        raw.next_new=[SimpleNamespace(visual_geoms=['new'])];raw.force=8.;raw.ncon=3
        _,r,_,_,info=self.step();self.assertGreaterEqual(r,self.env.audit['one_marker_reward']-self.env.audit['k']-1e-12)
        raw.next_new=[];raw.force=70.;raw.ee_accel_penalty=.1
        raw.robots[0].recent_ee_acc['right'].current[:]=2
        _,r,_,_,info=self.step()
        self.assertLess(info['reward_components_corrected']['excess_force'],0)
        self.assertLess(info['reward_components_corrected']['acceleration'],0)
        self.assertEqual(info['reward_components_corrected']['press'],0)

    def test_no_truth_or_history_leak_and_all_collection_attributes_forward(self):
        for phi in [[.1,.9],[.9,.1]]:
            with patch('pbrs_reward.proximity_potential',side_effect=phi):obs,*_=self.step()
            self.assertIs(obs,self.inner.observation);self.assertEqual(obs.shape,(23,))
        for key in ['adapter','osc','vision','last_vision','initial_vision','last_position','config']:
            self.assertIs(getattr(self.env,key),getattr(self.inner,key))
        np.testing.assert_array_equal(self.env.render(),self.inner.render())
        self.env.reset();raw=self.env.adapter.raw;raw.force=8.;raw.ncon=3
        _,a,*_=self.step();self.inner.task_steps=200;_,b,*_=self.step()
        self.assertEqual(a,b)

    def test_dual_track_json_csv_summary_and_reset_sums(self):
        stats=EpisodeMetrics(42);self.env.adapter.raw.force=8.;self.env.adapter.raw.ncon=3
        for _ in range(500):
            _,r,_,_,info=self.step();stats.update(r,info)
        ep=stats.finish();summary=summarize([ep])
        self.assertAlmostEqual(ep['total_contact_reward_removed'],info['cumulative_contact_removed'])
        self.assertAlmostEqual(ep['total_press_reward_removed'],info['cumulative_press_removed'])
        self.assertAlmostEqual(ep['total_reward_native']-ep['total_distance_reward_native']-ep['total_contact_press_reward_removed']+ep['total_distance_reward_pbrs'],ep['total_reward_corrected'])
        self.assertLess(abs(ep['pbrs_telescoping_error']),1e-12)
        self.assertEqual(summary['mean_total_contact_reward_removed'],ep['total_contact_reward_removed'])
        with tempfile.TemporaryDirectory() as tmp:
            write_evaluation(tmp,{'episodes':[ep],'summary':summary})
            columns=(Path(tmp)/'episodes.csv').read_text().splitlines()[0]
            self.assertIn('total_contact_reward_removed',columns);self.assertIn('total_press_reward_removed',columns)
        self.env.reset();self.assertEqual(self.env.contact_removed_return,0.);self.assertEqual(self.env.press_removed_return,0.)


class NoContactBindingTests(unittest.TestCase):
    def test_single_factor_config_and_inherited_code_byte_invariance(self):
        v3=load_run_config(ROOT/'configs/sac_stage1_v3_visprio_pbrs_500k.json');v4=load_run_config(ROOT/'configs'/CFG)
        self.assertEqual(v3['training'],v4['training']);self.assertEqual(v3['evaluation'],v4['evaluation'])
        env=copy.deepcopy(v4['environment']);env.pop('contact_reward_removal');env['environment_revision']=v3['environment']['environment_revision']
        self.assertEqual(env,v3['environment'])
        for name in ['perception.py','visual_priority.py','observations.py','wrappers.py','native_adapter.py','reward_components.py','pbrs_reward.py','legacy_env_factory.py']:
            historical=ROOT.parent/'阶段一训练_v3/scripts'/name
            if historical.is_file():self.assertEqual((ROOT/'scripts'/name).read_bytes(),historical.read_bytes(),name)
        self.assertEqual(v4['training']['sac']['buffer_size'],500000)

    def test_mixed_revision_settings_and_gamma_changes_rejected(self):
        cfg=load_run_config(ROOT/'configs'/CFG)
        for tag in ['stage1_osc.json','stage1_osc_v3_visprio.json','stage1_osc_v3_stallreward.json','stage1_osc_v3_visprio_pbrs.json']:
            wrong=read_config(ROOT/'configs'/tag);wrong['contact_reward_removal']=cfg['environment']['contact_reward_removal']
            with self.assertRaises(ValueError):validate_config(wrong)
        for change in ['missing','retention','gamma','schema','mixed_R1']:
            wrong=copy.deepcopy(cfg)
            if change=='missing':wrong['environment'].pop('contact_reward_removal')
            elif change=='retention':wrong['environment']['contact_reward_removal']['retention']=.1
            elif change=='gamma':wrong['training']['sac']['gamma']=.98
            elif change=='schema':wrong['environment']['_observation']['schema']='wipe_rgb_force_state_v2'
            else:wrong['environment']['stall_reward']={}
            with self.assertRaises(ValueError):validate_training_config(wrong)

    def test_all_five_versions_roundtrip_and_20_bidirectional_cross_pairs_rejected(self):
        class ShapeEnv(gym.Env):
            observation_space=gym.spaces.Box(-np.inf,np.inf,(23,),np.float32)
            action_space=gym.spaces.Box(-1,1,(3,),np.float32)
        names=['sac_stage1.json','sac_stage1_v3_visprio.json','sac_stage1_v3_stallreward.json','sac_stage1_v3_visprio_pbrs.json',CFG]
        configs=[load_run_config(ROOT/'configs'/n) for n in names];torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for i,cfg in enumerate(configs):
                model=SAC('MlpPolicy',ShapeEnv(),device='cpu',buffer_size=1,seed=731,gamma=.99)
                path=Path(tmp)/f'{i}.zip';save_bound_model(model,path,cfg);paths.append(path)
            refused=0
            for i,path in enumerate(paths):
                model,cfg=load_bound_model(path);self.assertTrue(cfg['binding_verified']);self.assertEqual(model._n_updates,0)
                for j,wrong in enumerate(configs):
                    if i==j:continue
                    other=Path(tmp)/'override.json';write_json(other,wrong)
                    with self.assertRaisesRegex(ValueError,'mismatch'):load_bound_model(path,other)
                    refused+=1
            self.assertEqual(refused,20)
            # Tamper with embedded SAC gamma while keeping sidecar hashes correct.
            model,cfg=load_bound_model(paths[-1]);model.gamma=.98;save_bound_model(model,paths[-1],configs[-1])
            with self.assertRaisesRegex(ValueError,'Embedded SAC gamma'):load_bound_model(paths[-1])
        type(self).binding_measurements={'versions':5,'same_revision_roundtrips':5,'cross_revision_refusals':20}

    def test_cli_seed100_and_optional_200k_keep_fixed_development_seeds(self):
        import argparse
        parser=argparse.ArgumentParser();add_training_arguments(parser)
        base=load_run_config(ROOT/'configs'/CFG)
        for arguments in [[],['--seed','100'],['--buffer-size','200000','--seed','42']]:
            result=apply_overrides(base,parser.parse_args(arguments))
            self.assertEqual(result['environment']['seed'],result['training']['seed'])
            self.assertEqual(result['evaluation']['seeds'],list(range(10042,10047)))
            self.assertEqual(result['training']['n_envs'],4)
            self.assertEqual(result['training']['vec_env'],'subproc')
            self.assertEqual(result['training']['sac']['gamma'],.99)

if __name__=='__main__':unittest.main()
