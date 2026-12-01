"""Version isolation, source/config invariance and real SAC save/load without learn."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'阶段一训练_v1'
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import LEGACY_REVISION,VISUAL_REVISION,REWARD_REVISION,environment_revision,read_config,validate_config
from workflow import digest,load_bound_model,load_run_config,save_bound_model,write_json


def reference_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


class RevisionTests(unittest.TestCase):
    def test_default_configs_and_legacy_modules_are_byte_identical(self):
        frozen=json.loads((ROOT/'tests/fixtures/legacy_v2_contract.json').read_text())
        for name,expected in frozen['sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),expected,name)
        self.assertEqual(environment_revision(read_config()),LEGACY_REVISION)
        self.assertNotIn('environment_revision',read_config())

    def test_branch_sac_matches_archived_200k_and_only_expected_environment_differences(self):
        archive_path=OLD/'results/autodl_20261125/review_pack/config_200k.json'
        frozen=json.loads((ROOT/'tests/fixtures/legacy_v2_contract.json').read_text())
        # Small frozen baseline parameters are also checked for portable server tests.
        expected={'learning_rate':3e-4,'buffer_size':200000,'learning_starts':10000,'batch_size':256,
                  'tau':.005,'gamma':.99,'train_freq':1,'gradient_steps':-1,'ent_coef':'auto',
                  'policy_kwargs':{'net_arch':[256,256]}}
        base=read_config()
        for tag,revision in [('visprio',VISUAL_REVISION),('stallreward',REWARD_REVISION)]:
            cfg=load_run_config(ROOT/f'configs/sac_stage1_v3_{tag}.json')
            self.assertEqual(cfg['training']['sac'],expected)
            self.assertEqual((cfg['training']['n_envs'],cfg['training']['device'],cfg['training']['vec_env']),(4,'cuda','subproc'))
            self.assertEqual(cfg['evaluation']['seeds'],list(range(10042,10047)))
            self.assertEqual(cfg['training'],frozen['archived_training'])
            self.assertEqual(cfg['evaluation'],frozen['archived_evaluation'])
            if archive_path.exists():
                archive=json.loads(archive_path.read_text())
                self.assertEqual(cfg['training'],archive['training'])
                self.assertEqual(cfg['evaluation'],archive['evaluation'])
            env=copy.deepcopy(cfg['environment'])
            self.assertEqual(env.pop('environment_revision'),revision)
            if tag=='visprio':
                env.pop('visual_target_selection')
                env['observation_config']=base['observation_config']
                obs=env['_observation'];old=base['_observation']
                self.assertEqual(obs['dimension'],23)
                obs['schema']=old['schema']
                for i in [6,7]:obs['channels'][i]['source']=old['channels'][i]['source']
            else:env.pop('stall_reward')
            self.assertEqual(env,base)

    def test_unknown_mismatched_and_mixed_revisions_fail_closed(self):
        cases=[]
        cfg=read_config();cfg['environment_revision']='unknown';cases.append(cfg)
        cfg=read_config();cfg['environment_revision']=VISUAL_REVISION;cases.append(cfg)
        cfg=read_config(ROOT/'configs/stage1_osc_v3_visprio.json');cfg['stall_reward']={};cases.append(cfg)
        cfg=read_config(ROOT/'configs/stage1_osc_v3_stallreward.json');cfg['visual_target_selection']={};cases.append(cfg)
        cfg=read_config();cfg['stall_reward']={};cases.append(cfg)
        cfg=read_config(ROOT/'configs/stage1_osc_v3_stallreward.json');cfg['stall_reward']['no_progress_steps']=0;cases.append(cfg)
        for cfg in cases:
            with self.subTest(revision=cfg.get('environment_revision')):
                with self.assertRaises(ValueError):validate_config(cfg)

    def test_legacy_fixed_rgb_and_observation_regression_against_v1(self):
        from perception import RGBPerception
        from observations import assemble_observation
        reference_root=OLD if (OLD/'scripts/perception.py').is_file() else ROOT
        old_vision=reference_module('reference_perception',reference_root/'scripts/perception.py')
        old_obs=reference_module('reference_observations',reference_root/'scripts/observations.py')
        golden=json.loads((ROOT/'tests/fixtures/legacy_v2_contract.json').read_text())['frames']
        cfg=read_config();a=RGBPerception(cfg['_camera']);b=old_vision.RGBPerception(cfg['_camera'])
        rng=np.random.default_rng(136)
        first=np.full((256,256,3),220,np.uint8)
        first[110:126,100:124]=[100,65,25];first[145:151,150:177]=[45,45,45]
        hidden=first.copy();hidden[105:132,95:130]=45
        frames=[first,hidden,hidden,np.full_like(first,220),np.full_like(first,220),rng.integers(0,256,(256,256,3),dtype=np.uint8)]
        proprio={'robot0_eef_pos':np.array([.15,0,.925]),'robot0_joint_pos':np.zeros(7)}
        limits=np.tile([-3.,3.],(7,1))
        for rgb,expected in zip(frames,golden):
            x,y=a.update(rgb),b.update(rgb)
            for key in vars(x):
                np.testing.assert_array_equal(getattr(x,key),getattr(y,key))
            v1=old_obs.assemble_observation(proprio,[.01,0,0],[0,0,8],limits,y,cfg['_observation'])
            v2=assemble_observation(proprio,[.01,0,0],[0,0,8],limits,x,cfg['_observation'])
            np.testing.assert_array_equal(v1,v2)
            np.testing.assert_array_equal(v2,np.asarray(expected['observation'],np.float32))
            self.assertEqual(hashlib.sha256(x.memory.tobytes()).hexdigest(),expected['memory_sha256'])
            self.assertEqual(hashlib.sha256(x.known.tobytes()).hexdigest(),expected['known_sha256'])


class BindingRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        class ShapeEnv(gym.Env):
            observation_space=gym.spaces.Box(-np.inf,np.inf,(23,),np.float32)
            action_space=gym.spaces.Box(-1,1,(3,),np.float32)
        # Construct and serialize a policy; never call learn() or fill any replay.
        cls.model=SAC('MlpPolicy',ShapeEnv(),device='cpu',buffer_size=1,seed=321,
                      policy_kwargs={'net_arch':[256,256]})

    def test_each_revision_roundtrip_and_every_cross_revision_pair_rejected(self):
        configs=[load_run_config(),load_run_config(ROOT/'configs/sac_stage1_v3_visprio.json'),
                 load_run_config(ROOT/'configs/sac_stage1_v3_stallreward.json')]
        with tempfile.TemporaryDirectory() as tmp:
            for i,cfg in enumerate(configs):
                path=Path(tmp)/f'model_{i}.zip'
                save_bound_model(self.model,path,cfg)
                loaded,snapshot=load_bound_model(path)
                self.assertEqual(digest(snapshot['environment']),digest(cfg['environment']))
                self.assertEqual(loaded.num_timesteps,0)
                obs=np.linspace(-.5,.5,23,dtype=np.float32)
                np.testing.assert_array_equal(loaded.predict(obs,deterministic=True)[0],self.model.predict(obs,deterministic=True)[0])
                for j,wrong in enumerate(configs):
                    if i==j:continue
                    other=Path(tmp)/f'wrong_{i}_{j}.json';write_json(other,wrong)
                    with self.assertRaisesRegex(ValueError,'mismatch'):
                        load_bound_model(path,other)
                if i==2:
                    changed=copy.deepcopy(cfg);changed['environment']['stall_reward']['no_progress_steps']=51
                    other=Path(tmp)/'threshold.json';write_json(other,changed)
                    with self.assertRaisesRegex(ValueError,'Configuration mismatch'):load_bound_model(path,other)

    def test_new_revision_requires_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'unbound.zip';self.model.save(path)
            cfg=ROOT/'configs/sac_stage1_v3_stallreward.json'
            with self.assertRaisesRegex(ValueError,'bound sidecar'):load_bound_model(path,cfg)

    def test_real_archived_best_models_load_without_training_or_rebinding(self):
        paths=sorted((OLD/'results/autodl_20261125/wipe-two-runs-20261125').glob('*/train/models/best_model.zip'))
        if not paths:self.skipTest('Local-only archived weights are not distributed')
        obs=np.linspace(-.5,.5,23,dtype=np.float32)
        for path in paths:
            original=SAC.load(path,device='cpu')
            loaded,cfg=load_bound_model(path)
            self.assertTrue(cfg['binding_verified'])
            self.assertEqual(loaded._n_updates,original._n_updates)
            np.testing.assert_array_equal(loaded.predict(obs,deterministic=True)[0],original.predict(obs,deterministic=True)[0])
            for tag in ['visprio','stallreward']:
                with self.assertRaisesRegex(ValueError,'mismatch'):
                    load_bound_model(path,ROOT/f'configs/sac_stage1_v3_{tag}.json')


if __name__=='__main__':unittest.main()
