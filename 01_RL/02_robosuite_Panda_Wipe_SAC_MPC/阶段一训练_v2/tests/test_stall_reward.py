"""Offline fixtures execute the installed native reward on a minimal fake world."""
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np
from robosuite.environments.manipulation.wipe import Wipe

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import read_config
from metrics import EpisodeMetrics,summarize
from native_adapter import classify_end
from reward_components import COMPONENTS
from reward_wrappers import StallRewardWrapper,correct_stall_reward
from workflow import write_evaluation


class FakeRaw:
    reward=Wipe.reward  # Execute actual upstream code; no duplicated reward formula.

    def __init__(self):
        self.force=0.;self.ncon=0;self.collision=False;self.limit=False
        self.reward_calls=0;self.next_new=[];self.wiped_markers=[]
        self.num_markers=100;self.reward_shaping=True
        self.unit_wiped_reward=50.;self.wipe_contact_reward=.01
        self.arm_limit_collision_penalty=-10.;self.task_complete_reward=25.5
        self.distance_multiplier=5.;self.distance_th_multiplier=5.
        self.pressure_threshold=.5;self.pressure_threshold_max=60.
        self.excess_force_penalty_mul=.05;self.ee_accel_penalty=0.
        self.reward_scale=1.;self.reward_normalization_factor=900/(100*50+900*(.01+25.5))
        self.f_excess=0;self.collisions=0;self.print_results=False
        robot=SimpleNamespace(arms=['right'],robot_model=object(),
            recent_ee_forcetorques={'right':SimpleNamespace(current=np.zeros(6))},
            recent_ee_acc={'right':SimpleNamespace(current=np.zeros(3))},
            gripper={'right':SimpleNamespace(important_geoms={'corners':[]})},
            check_q_limits=lambda:self.limit)
        self.robots=[robot]
        self.sim=SimpleNamespace(data=SimpleNamespace(ncon=0),
            model=SimpleNamespace(geom_name2id=lambda name:0,geom_rgba=np.ones((1,4))))

    @property
    def _has_gripper_contact(self):return self.ncon>0

    def check_contact(self,*args):return self.collision

    def _get_active_markers(self,*args):
        self.reward_calls+=1
        return self.next_new

    def _get_wipe_information(self):return 0.,None,np.array([.1,0,0])


class FixtureEnv(gym.Env):
    observation_space=gym.spaces.Box(-np.inf,np.inf,(23,),np.float32)
    action_space=gym.spaces.Box(-1,1,(3,),np.float32)

    def reset(self,**kwargs):
        self.adapter=SimpleNamespace(raw=FakeRaw())
        self.osc=object();self.vision=object();self.initial_vision=object();self.last_vision=object()
        self.config=object();self.last_position=np.zeros(3);self.task_steps=0
        self.observation=np.linspace(0,1,23,dtype=np.float32)
        return self.observation,{'initialization':{'seed':42}}

    def step(self,action):
        raw=self.adapter.raw
        raw.sim.data.ncon=raw.ncon
        raw.robots[0].recent_ee_forcetorques['right'].current[0]=raw.force
        reward=raw.reward(action)
        self.task_steps+=1
        term,trunc,reason=classify_end(len(raw.wiped_markers)==raw.num_markers,raw.collision,raw.limit,self.task_steps==500)
        info={'is_success':reason=='success','truth_wiped_ratio':len(raw.wiped_markers)/raw.num_markers,
              'vision_remaining_ratio':.5,'task_time_seconds':self.task_steps/20,'task_steps':self.task_steps,
              'termination_reason':reason,'action_change_norm':0.,'orientation_error_rad':0.,
              'translation_tracking_error_m':0.,'vision_tool_valid':True,'stagnant_steps':self.task_steps,
              'executed_delta_m':[0,0,0],'force_contact_debiased':raw.force>1,
              'force_control_sample_hz':20,'force_physics_sample_hz':500,
              'force_control_norm_raw_N':raw.force,'force_control_norm_debiased_N':raw.force,
              'force_physics_peak_raw_N':raw.force,'force_physics_peak_debiased_N':raw.force}
        return self.observation,reward,term,trunc,info

    def render(self):return np.full((8,8,3),120,np.uint8)


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.config=read_config(ROOT/'configs/stage1_osc_v3_stallreward.json')['stall_reward']
        self.inner=FixtureEnv()
        self.env=StallRewardWrapper(self.inner,self.config)
        self.env.reset()

    def tearDown(self):self.env.close()

    def step(self):
        obs,reward,term,trunc,info=self.env.step(np.zeros(3))
        self.assertIs(obs,self.inner.observation)
        self.assertAlmostEqual(sum(info['reward_components_native'].values()),info['reward_native'],places=12)
        self.assertAlmostEqual(sum(info['reward_components_corrected'].values()),reward,places=12)
        self.assertAlmostEqual(info['reward_native']-reward,info['reward_static_removed'],places=12)
        self.assertLessEqual(reward,info['reward_native']+1e-12)
        return reward,term,trunc,info

    def test_no_contact_stall_boundary_49_50_and_progress_reset(self):
        for i in range(1,51):
            reward,term,trunc,info=self.step()
            self.assertFalse(term or trunc)
            self.assertEqual(info['reward_stall_active'],i>=50)
            if i<50:self.assertEqual(reward,info['reward_native'])
            else:self.assertAlmostEqual(reward,0.,places=12)
        self.env.adapter.raw.next_new=[SimpleNamespace(visual_geoms=['dirt'])]
        reward,_,_,info=self.step()
        self.assertEqual(info['reward_no_progress_steps'],0)
        self.assertEqual(reward,info['reward_native'])
        self.assertGreater(info['reward_components_native']['wipe'],0)
        self.assertEqual(self.env.observer.calls,51)

    def test_contact_stall_suppresses_reach_contact_and_press(self):
        raw=self.env.adapter.raw;raw.force=8.;raw.ncon=3
        for _ in range(50):reward,_,_,info=self.step()
        for key in ['reach','contact','press']:
            self.assertGreater(info['reward_components_native'][key],0.)
            self.assertEqual(info['reward_components_corrected'][key],0.)
        self.assertAlmostEqual(reward,0.,places=12)

    def test_completion_and_new_wipe_reward_preserved(self):
        for _ in range(60):self.step()
        raw=self.env.adapter.raw
        raw.wiped_markers=[object() for _ in range(99)]
        raw.next_new=[SimpleNamespace(visual_geoms=['last'])]
        reward,term,trunc,info=self.step()
        self.assertTrue(term);self.assertFalse(trunc)
        self.assertEqual(info['termination_reason'],'success')
        self.assertEqual(reward,info['reward_native'])
        self.assertGreater(info['reward_components_corrected']['wipe'],0)
        self.assertGreater(info['reward_components_corrected']['complete'],0)

    def test_collision_and_limit_keep_native_negative_and_terminal(self):
        for mode in ['collision','limit']:
            self.env.reset()
            for _ in range(55):self.step()
            setattr(self.env.adapter.raw,mode,True)
            reward,term,trunc,info=self.step()
            self.assertTrue(term);self.assertFalse(trunc)
            self.assertEqual(info['termination_reason'],'collision' if mode=='collision' else 'joint_limit')
            self.assertLess(reward,0)
            self.assertEqual(reward,info['reward_native'])
            self.assertEqual(info['reward_static_removed'],0)

    def test_overforce_and_acceleration_negative_components_preserved(self):
        raw=self.env.adapter.raw
        raw.force=70.;raw.ncon=3;raw.ee_accel_penalty=.1
        raw.robots[0].recent_ee_acc['right'].current[:]=2.
        for _ in range(50):reward,_,_,info=self.step()
        for key in ['excess_force','acceleration']:
            self.assertLess(info['reward_components_native'][key],0.)
            self.assertEqual(info['reward_components_native'][key],info['reward_components_corrected'][key])
        self.assertLess(reward,0)

    def test_full_500_steps_no_stall_terminal_metrics_and_forwarded_interfaces(self):
        stats=EpisodeMetrics(42)
        for i in range(1,501):
            reward,term,trunc,info=self.step();stats.update(reward,info)
            self.assertFalse(term)
            self.assertEqual(trunc,i==500)
        episode=stats.finish();summary=summarize([episode])
        self.assertEqual(episode['stall_reward_active_steps'],451)
        self.assertAlmostEqual(episode['total_reward_native']-episode['total_reward_corrected'],episode['total_static_reward_removed'])
        self.assertEqual(summary['mean_total_reward_native'],episode['total_reward_native'])
        with tempfile.TemporaryDirectory() as tmp:
            write_evaluation(tmp,{'summary':summary,'episodes':[episode]})
            self.assertIn('total_reward_native',(Path(tmp)/'episodes.csv').read_text().splitlines()[0])
        self.assertEqual(self.env.observer.calls,500)
        self.assertEqual(self.env.adapter.raw.reward_calls,500)
        for key in ['adapter','osc','vision','initial_vision','last_vision','config','last_position']:
            self.assertIs(getattr(self.env,key),getattr(self.inner,key))
        self.assertEqual(self.env.task_steps,500)
        np.testing.assert_array_equal(self.env.render(),self.inner.render())

    def test_safe_stall_does_not_pay_to_crash_early_discounted_or_undiscounted(self):
        native_parts=dict.fromkeys(COMPONENTS,0.);native_parts['reach']=.12
        safe=[correct_stall_reward(.12,native_parts,i,self.config)[0] for i in range(1,501)]
        crash=-10*self.env.adapter.raw.reward_normalization_factor
        for gamma in [1.,.99]:
            safe_return=math.fsum((gamma**i)*r for i,r in enumerate(safe))
            for step in [1,25,49,50,100,499]:
                early=safe[:step-1]+[crash]
                self.assertGreater(safe_return,math.fsum((gamma**i)*r for i,r in enumerate(early)))

    def test_reset_close_restore_original_reward_and_do_not_stack_observers(self):
        raw=self.env.adapter.raw;observer=self.env.observer
        self.env.reset()
        self.assertNotIn('reward',raw.__dict__)
        self.assertIsNot(self.env.observer,observer)
        current=self.env.adapter.raw
        self.env.close()
        self.assertNotIn('reward',current.__dict__)

    def test_natural_terminal_on_step_500_still_has_priority_over_timeout(self):
        for _ in range(499):self.step()
        self.env.adapter.raw.limit=True
        reward,term,trunc,info=self.step()
        self.assertTrue(term);self.assertFalse(trunc)
        self.assertEqual(info['termination_reason'],'joint_limit')
        self.assertEqual(reward,info['reward_native'])

    def test_component_contract_rejects_a_changed_instance_reward(self):
        from reward_components import NativeRewardObserver
        raw=FakeRaw();raw.reward=lambda action:123.
        observer=NativeRewardObserver(raw,self.config)
        try:
            with self.assertRaisesRegex(RuntimeError,'conservation'):raw.reward(None)
        finally:observer.close()


if __name__=='__main__':unittest.main()
