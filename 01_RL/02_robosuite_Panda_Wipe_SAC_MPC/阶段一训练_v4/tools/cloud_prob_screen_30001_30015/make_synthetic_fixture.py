"""Clearly labelled artificial90-episode fixtures, without policy/environment imports."""
import argparse
from common import *
def episode(seed,wipe=1.):
 return {'seed':seed,'success':wipe==1.,'final_true_wiped_ratio':wipe,'tool_valid_fraction':.99,'max_stagnant_steps':20 if wipe==1 else 150,'stationary_press_steps':3,'task_steps':200 if wipe==1 else 500,
  'peak_force_control_debiased_N':15.,'peak_force_physics_debiased_N':18.,'force_over_60N_fraction_debiased':0.,'end_reason':'success' if wipe==1 else 'horizon',
  'screen_safety':{'collision_seen':False,'joint_limit_seen':False,'collision_control_steps':0,'joint_limit_control_steps':0}}
def fixture(output):
 output.mkdir(parents=True,exist_ok=False)
 for e in json.loads((HERE/'models_manifest.json').read_text())['models']:
  i=[p[0] for p in POINTS].index(e['point']);strict=[10,11,11][i] if e['group']=='seed100' else [9,10,11][i]
  episodes=[episode(s,1. if j<strict else .97 if e['group']=='seed100' else .94) for j,s in enumerate(SEEDS)]
  meta={k:e[k] for k in ['group','point','timesteps','gradient_updates','model_sha256','config_sha256']};meta.update(model_id=e['id'],protocol_sha256=check_protocol(),runtime_code_digest=digest(json.loads((HERE/'runtime_code_manifest.json').read_text())),synthetic=True)
  write_json(output/e['id']/'evaluation.json',{'deterministic':True,'binding_verified':True,'screen_metadata':meta,'episodes':episodes})
 return output
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();fixture(a.output);print('SYNTHETIC ONLY:90 invented episodes,0 policy calls')
