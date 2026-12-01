"""Offline contract tests. No policies, environments or training are instantiated."""
import copy,json,math,tempfile,unittest
from pathlib import Path
from common import *
from run_cloud_screen import require_cuda,check_gl_strings
from make_synthetic_fixture import episode,fixture
from analyze_screen import analyze
class ScreenTests(unittest.TestCase):
 def test_wilson_independent_scipy_oracle(self):
  from scipy.stats import binomtest
  for k in [0,1,7,10,12,15]:
   expected=binomtest(k,15).proportion_ci(confidence_level=.95,method='wilson');actual=wilson(k,15)
   self.assertAlmostEqual(actual[0],expected.low,places=12);self.assertAlmostEqual(actual[1],expected.high,places=12)
 def test_wilson_edges_and_invalid_counts(self):
  self.assertAlmostEqual(wilson(0)[0],0);self.assertAlmostEqual(wilson(15)[1],1)
  for k,n in [(-1,15),(16,15),(1,0),(True,15)]:
   with self.assertRaises(ValueError):wilson(k,n)
 def test_all_blind_seeds_rejected(self):
  for s in range(40001,40021):
   with self.assertRaisesRegex(ValueError,'Forbidden'):validate_seeds([s]+list(SEEDS[1:]))
 def test_only_exact_seed_set_order_and_count(self):
  self.assertEqual(validate_seeds(list(SEEDS)),SEEDS)
  for s in [list(SEEDS)*3,list(SEEDS)[::-1],list(SEEDS[:-1]),[30001]*15]:
   with self.assertRaises(ValueError):validate_seeds(s)
 def test_safe95_joint_predicate_boundaries(self):
  e=episode(30001,.95);self.assertTrue(safe95(e));e['peak_force_control_debiased_N']=60.;self.assertTrue(safe95(e))
  for field,value in [('final_true_wiped_ratio',.94999),('peak_force_control_debiased_N',60.00001),('force_over_60N_fraction_debiased',.002),('end_reason','collision'),('end_reason','joint_limit')]:
   bad=episode(30001,.95);bad[field]=value;self.assertFalse(safe95(bad))
 def test_success_does_not_hide_simultaneous_safety_event(self):
  for key in ['collision_seen','joint_limit_seen']:
   e=episode(30001,1);e['screen_safety'][key]=True;self.assertTrue(e['success']);self.assertFalse(safe95(e))
 def test_missing_safety_is_rejected(self):
  e=episode(30001,.95);e.pop('screen_safety')
  with self.assertRaises(KeyError):safe95(e)
 def test_sample_sd_and_press_denominator(self):
  es=[episode(s,1.) for s in SEEDS];es[0]=episode(SEEDS[0],.5);s=point_stats(es)
  self.assertAlmostEqual(s['wipe_sd_sample'],.5/math.sqrt(15));self.assertAlmostEqual(s['stationary_press_fraction'],45/(14*200+500))
 def test_strict100_is_native_and_consistent(self):
  es=[episode(s,.99) for s in SEEDS];s=point_stats(es);self.assertEqual(s['sr100_hits'],0);self.assertEqual(s['sr95_hits'],15)
  es[0]['success']=True
  with self.assertRaises(ValueError):point_stats(es)
 def test_pooled45_refused(self):
  with self.assertRaises(ValueError):point_stats([episode(s) for s in SEEDS]*3)
  s=point_stats([episode(s) for s in SEEDS]);s['n']=45
  with self.assertRaises(ValueError):group_gate([s,s,s])
 def test_group_gate_success_mean_not_just_minimum(self):
  points=[point_stats([episode(s,1. if i<k else .97) for i,s in enumerate(SEEDS)]) for k in [10,11,11]]
  self.assertTrue(group_gate(points)['passed']);self.assertFalse(group_gate([points[0]]*3)['passed'])
 def test_every_declared_gate(self):
  base=point_stats([episode(s) for s in SEEDS]);self.assertTrue(group_gate([base]*3)['passed'])
  mutations=[('wipe_mean',.919),('sr100_hits',9),('sr95_hits',11),('collision_episodes',1),('joint_limit_episodes',2),('over60_control_episodes',1)]
  for k,v in mutations:
   points=[copy.deepcopy(base) for _ in range(3)];points[0][k]=v;self.assertFalse(group_gate(points)['passed'],k)
  low=copy.deepcopy(base);low['wipe_mean']=.92;self.assertFalse(group_gate([base,base,low])['checks']['wipe_range_le5pp'])
 def test_500hz_diagnostic_not_extra_gate_and_one_limit_allowed(self):
  es=[episode(s) for s in SEEDS];es[0]['screen_safety']['joint_limit_seen']=True;es[0]['peak_force_physics_debiased_N']=80
  s=point_stats(es);self.assertEqual(s['sr95_hits'],14);self.assertTrue(group_gate([s]*3)['passed'])
 def test_cuda_absence_fails_before_allocation(self):
  class FakeTorch:
   class cuda:
    @staticmethod
    def is_available():return False
  with self.assertRaisesRegex(RuntimeError,'CUDA unavailable'):require_cuda(FakeTorch)
 def test_gl_vendor_and_renderer_both_required(self):
  self.assertTrue(check_gl_strings({'GL_VENDOR':'NVIDIA Corporation','GL_RENDERER':'NVIDIA GeForce RTX4090'}))
  for vendor,renderer in [('Mesa','llvmpipe'),('NVIDIA','llvmpipe'),('Mesa','NVIDIA fake'),('NVIDIA','softpipe NVIDIA')]:
   with self.assertRaises(RuntimeError):check_gl_strings({'GL_VENDOR':vendor,'GL_RENDERER':renderer})
 def test_real_six_metadata_without_loading_policy(self):
  m=load_manifest();self.assertEqual(len(m['models']),6)
  self.assertEqual({e['gradient_updates'] for e in m['models']},{939996,964996,990000})
 def test_periodic1m_not_substituted_for_final(self):
  e=copy.deepcopy(load_manifest()['models'][-1]);e['gradient_updates']=989996
  with self.assertRaises(ValueError):verify_entry(e)
 def test_synthetic_end_to_end_gates_failures_and_no_overwrite(self):
  with tempfile.TemporaryDirectory(dir=HERE/'selfcheck') as tmp:
   root=Path(tmp);fixture(root/'fake')
   with self.assertRaisesRegex(ValueError,'Synthetic'):analyze([root/'fake'],root/'refused')
   result=analyze([root/'fake'],root/'analysis',allow_synthetic=True)
   self.assertTrue(result['groups']['seed100']['passed']);self.assertFalse(result['groups']['seed42']['passed']);self.assertEqual(len(result['points']),6)
   self.assertIn('SYNTHETIC',(root/'analysis/summary.md').read_text());self.assertFalse(result['groups']['seed100']['pooled_binomial_CI_computed'])
   with self.assertRaises(FileExistsError):analyze([root/'fake'],root/'analysis',True)
 def test_reject_report_model_or_protocol_mismatch(self):
  with tempfile.TemporaryDirectory(dir=HERE/'selfcheck') as tmp:
   root=Path(tmp);fixture(root/'fake');f=next((root/'fake').rglob('evaluation.json'));d=json.loads(f.read_text());d['screen_metadata']['protocol_sha256']='incorrect';write_json(f,d)
   with self.assertRaisesRegex(ValueError,'protocol'):analyze([root/'fake'],root/'out',True)
if __name__=='__main__':
 (HERE/'selfcheck').mkdir(exist_ok=True);unittest.main(verbosity=2)
