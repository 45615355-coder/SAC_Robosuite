import copy
from contextlib import redirect_stdout
import io
import json
import logging
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from env_factory import read_config
from metrics import EpisodeMetrics,summarize
from tensorboard_events import ScalarEventWriter,crc32c,masked_crc
from workflow import load_run_config,load_bound_model,make_worker,save_bound_model,write_json
from workflow import configure_console
from train import TrainingCallback


class ConsoleTests(unittest.TestCase):
    def test_repeated_info_is_suppressed_and_warnings_remain_visible(self):
        from robosuite.utils.log_utils import ROBOSUITE_DEFAULT_LOGGER
        previous=ROBOSUITE_DEFAULT_LOGGER.level
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                configure_console()
                self.assertFalse(ROBOSUITE_DEFAULT_LOGGER.isEnabledFor(logging.INFO))
                self.assertTrue(ROBOSUITE_DEFAULT_LOGGER.isEnabledFor(logging.WARNING))
                warnings.warn_explicit("WARN: Box low's precision lowered by casting to float32, current low.dtype=float64",
                    UserWarning,'box.py',1,module='gymnasium.spaces.box')
                warnings.warn_explicit("\x1b[33mWARN: Box high's precision lowered by casting to float32, current high.dtype=float64\x1b[0m",
                    UserWarning,'box.py',2,module='gymnasium.spaces.box')
                warnings.warn('Diagnostic warning',UserWarning)
                self.assertEqual([str(w.message) for w in caught],['Diagnostic warning'])
        finally:ROBOSUITE_DEFAULT_LOGGER.setLevel(previous)

    def test_console_interval_preserves_structured_log_frequency(self):
        with tempfile.TemporaryDirectory() as temp:
            callback=TrainingCallback(load_run_config(),Path(temp))
            callback.model=SimpleNamespace(num_timesteps=0,_total_timesteps=1000000,_n_updates=0,logger=Mock())
            callback.locals={'infos':[]}
            output=io.StringIO()
            with redirect_stdout(output):
                callback._on_training_start()
                for step in range(4,10001,4):
                    callback.num_timesteps=step
                    callback._on_step()
            progress=[line for line in output.getvalue().splitlines() if line.startswith('[训练/')]
            self.assertEqual(len(progress),2)
            self.assertIn('5000/1000000',progress[0])
            self.assertIn('10000/1000000',progress[1])
            self.assertEqual(callback.model.logger.dump.call_count,100)


class EventFileTests(unittest.TestCase):
    def test_standard_crc_and_scalar_wire_fields(self):
        self.assertEqual(crc32c(b'123456789'),0xe3069283)
        with tempfile.TemporaryDirectory() as temp:
            writer=ScalarEventWriter(temp)
            writer.write({'train/loss':.25,'excluded':2},{'excluded':('tensorboard',)},step=7)
            path=writer.path;writer.close();blob=path.read_bytes();records=[];offset=0
            while offset<len(blob):
                length=struct.unpack_from('<Q',blob,offset)[0]
                self.assertEqual(struct.unpack_from('<I',blob,offset+8)[0],masked_crc(blob[offset:offset+8]))
                event=blob[offset+12:offset+12+length]
                self.assertEqual(struct.unpack_from('<I',blob,offset+12+length)[0],masked_crc(event))
                records.append(event);offset+=16+length
            self.assertEqual(offset,len(blob));self.assertEqual(len(records),2)
            self.assertIn(b'\x1a\x0dbrain.Event:2',records[0])
            self.assertIn(b'\x10\x07',records[1]);self.assertIn(b'\x0a\x0atrain/loss\x15'+struct.pack('<f',.25),records[1])
            self.assertNotIn(b'excluded',records[1])


class BindingTests(unittest.TestCase):
    def test_wrong_config_and_changed_model_rejected_before_loading(self):
        class FakePolicy:
            def parameters(self):return [torch.tensor([1.])]
        class FakeModel:
            policy=FakePolicy();num_timesteps=10;_n_updates=5
            def save(self,path):Path(path).write_bytes(b'owned test fixture')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.zip';config=load_run_config();save_bound_model(FakeModel(),path,config)
            wrong=copy.deepcopy(config);wrong['environment']['action']['translation_scale_m'][0]=.03
            snapshot=Path(temp)/'wrong.json';write_json(snapshot,wrong)
            with self.assertRaisesRegex(ValueError,'Configuration mismatch'):load_bound_model(path,snapshot)
            path.write_bytes(b'changed owned test fixture')
            with self.assertRaisesRegex(ValueError,'does not match'):load_bound_model(path)

    def test_dummy_worker_preserves_requested_network_threads(self):
        class MinimalEnv(gym.Env):
            observation_space=gym.spaces.Box(-1,1,(23,),np.float32)
            action_space=gym.spaces.Box(-1,1,(3,),np.float32)
        previous=torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with patch('env_factory.make_env',return_value=MinimalEnv()):
                env=make_worker(read_config(),42,worker=False)
            self.assertEqual(torch.get_num_threads(),2);env.close()
        finally:torch.set_num_threads(previous)


class MetricTests(unittest.TestCase):
    def test_raw_debiased_and_control_substep_peaks_remain_distinct(self):
        stats=EpisodeMetrics(seed=3)
        for i,force in enumerate([0.,40.,80.]):
            row={'is_success':False,'truth_wiped_ratio':.3,'vision_remaining_ratio':.8,
                'task_time_seconds':(i+1)/20,'termination_reason':'horizon' if i==2 else 'running',
                'action_change_norm':.2,'orientation_error_rad':.01,'translation_tracking_error_m':.001,
                'vision_tool_valid':True,'stagnant_steps':i,'executed_delta_m':[0,0,0],
                'force_contact_debiased':force>1,'force_control_sample_hz':20,'force_physics_sample_hz':500,
                'force_control_norm_raw_N':force+.3,'force_control_norm_debiased_N':force,
                'force_physics_peak_raw_N':force+5.3,'force_physics_peak_debiased_N':force+5.}
            stats.update(1,row)
        episode=stats.finish();summary=summarize([episode])
        self.assertEqual(episode['peak_force_control_debiased_N'],80)
        self.assertEqual(episode['peak_force_physics_debiased_N'],85)
        self.assertEqual(episode['mean_contact_force_debiased_N'],60)
        self.assertAlmostEqual(summary['force_over_30N_fraction_debiased'],2/3)
        self.assertAlmostEqual(summary['force_over_60N_fraction_debiased'],1/3)
        self.assertEqual(summary['end_reasons'],{'horizon':1})
        self.assertEqual(sum(summary['pressure_histogram_counts_debiased']),2)


if __name__=='__main__':unittest.main()
