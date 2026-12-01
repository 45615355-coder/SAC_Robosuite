"""Frozen screen protocol and portable artifact verification. Standard library only."""
from pathlib import Path
import hashlib,json,math,statistics,zipfile
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
SEEDS=tuple(range(30001,30016))
REVISION='wipe_stage1_v4_visprio_pbrs_nocontact_r1'
POINTS=(('950k','checkpoint_000950000.zip',950000,939996),('975k','checkpoint_000975000.zip',975000,964996),('final','final_model.zip',1000000,990000))
PROTOCOL={'version':1,'seeds':list(SEEDS),'n_per_checkpoint':15,'deterministic':True,'device':'cuda:0','renderer':'NVIDIA EGL',
 'scenario_status':'30001-30015 previously used for diagnosis; exploratory screen, not untouched final blind test',
 'gates':{'wipe_mean_min':.92,'wipe_mean_range_max':.05,'strict_success_count_min':10,'strict_success_rate_three_point_mean_min':.70,'safe95_count_min':12,'collision_episodes_max':0,'over60_control_fraction_max':0.,'joint_limit_episodes_max':1},
 'safe95':'true_wipe>=0.95 AND no collision AND no joint limit AND control_debiased_over60_fraction==0 AND control_debiased_peak<=60',
 'wilson_z':1.959963984540054,'sd':'sample ddof=1','press_fraction':'sum(stationary_press_steps)/sum(task_steps)',
 'physics_peak60':'diagnostic only; not an extra admission gate','independence':'Each point N=15; same seeds reused across checkpoints, never pooled as N=45',
 'admission':'Screen gates only determine eligibility to request phase D; never automatically run blind tests.'}
def write_json(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def validate_seeds(seeds):
 values=tuple(seeds)
 if any(40001<=int(s)<=40020 for s in values):raise ValueError('Forbidden blind-test seed40001-40020')
 if any(type(s) is not int for s in values) or values!=SEEDS:raise ValueError('Seeds are fixed, ordered, exactly30001-30015')
 return values
def check_protocol():
 d=json.loads((HERE/'screen_protocol.json').read_text())
 if d!=PROTOCOL:raise ValueError('Frozen protocol mismatch')
 validate_seeds(d['seeds']);return digest(d)
def contained(root,relative):
 p=(root/relative).resolve()
 if not p.is_relative_to(root.resolve()):raise ValueError('Artifact path escapes project')
 return p
def verify_entry(e,root=PROJECT):
 group=e['group'];point=next((p for p in POINTS if p[0]==e['point']),None)
 if group not in ['seed100','seed42'] or not point or e['id']!=group+'_'+point[0]:raise ValueError('Unknown model slot')
 if (e['timesteps'],e['gradient_updates'])!=point[2:]:raise ValueError('Step/update mismatch')
 path=contained(root,e['model_relative_path']);side=contained(root,e['config_relative_path'])
 if path.name!=point[1] or side!=Path(str(path)+'.config.json'):raise ValueError('ZIP/sidecar filename mismatch')
 if path.stat().st_size!=e['model_bytes'] or sha(path)!=e['model_sha256'] or sha(side)!=e['config_sha256']:raise ValueError('Model/config SHA256 mismatch')
 config=json.loads(side.read_text());b=config['binding'];env=config['environment']
 with zipfile.ZipFile(path) as z:embedded=json.loads(z.read('data'))
 expected={'model_sha256':e['model_sha256'],'environment_digest':digest(env),'timesteps':point[2],'gradient_updates':point[3],'environment_revision':REVISION,'observation_schema':'wipe_rgb_force_state_v3_visprio'}
 if b!=expected:raise ValueError('Sidecar binding mismatch')
 if (embedded['num_timesteps'],embedded['_n_updates'])!=point[2:]:raise ValueError('Embedded step/update mismatch')
 for key,value in [('wipe_environment_digest',b['environment_digest']),('wipe_environment_revision',REVISION),('wipe_observation_schema',b['observation_schema']),('gamma',.99)]:
  if embedded.get(key)!=value:raise ValueError('Embedded binding mismatch: '+key)
 if config['training']['seed']!=int(group[4:]) or config['training']['sac']['buffer_size']!=500000:raise ValueError('Not the selected500k training group')
 if env['task_horizon']!=500 or env['env']['control_freq']!=20:raise ValueError('Task contract mismatch')
 return path,side,config

def load_manifest(root=PROJECT):
 check_protocol();m=json.loads((HERE/'models_manifest.json').read_text())
 expected={g+'_'+p[0] for g in ['seed100','seed42'] for p in POINTS}
 if len(m['models'])!=6 or {e['id'] for e in m['models']}!=expected:raise ValueError('Exactly6 unique model slots required')
 for e in m['models']:verify_entry(e,root)
 return m

def verify_code(root=PROJECT):
 d=json.loads((HERE/'runtime_code_manifest.json').read_text())
 for rel,h in d.items():
  if sha(contained(root,rel))!=h:raise ValueError('Frozen v4 runtime source/config mismatch: '+rel)
 return digest(d)

def wilson(hits,n=15):
 if type(hits) is not int or type(n) is not int or n<=0 or not 0<=hits<=n:raise ValueError('Invalid binomial counts')
 z=PROTOCOL['wilson_z'];p=hits/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return max(0.,center-half),min(1.,center+half)

def safety(e):
 d=e['screen_safety']
 # Additional passive checks avoid treating simultaneous success/collision as safe.
 collision=bool(d['collision_seen']) or e['end_reason']=='collision'
 limit=bool(d['joint_limit_seen']) or e['end_reason']=='joint_limit'
 over=float(e['force_over_60N_fraction_debiased'])>0 or float(e['peak_force_control_debiased_N'])>60
 return collision,limit,over

def safe95(e):
 c,l,o=safety(e);return e['final_true_wiped_ratio']>=.95 and not(c or l or o)

def point_stats(episodes):
 validate_seeds([e['seed'] for e in episodes])
 for e in episodes:
  for k in ['final_true_wiped_ratio','tool_valid_fraction','force_over_60N_fraction_debiased']:
   v=e[k]
   if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid fraction: '+k)
  for k in ['peak_force_control_debiased_N','peak_force_physics_debiased_N','max_stagnant_steps','stationary_press_steps','task_steps']:
   if not isinstance(e[k],(int,float)) or not math.isfinite(e[k]) or e[k]<0:raise ValueError('Invalid metric: '+k)
  if e['task_steps']<=0 or e['stationary_press_steps']>e['task_steps']:raise ValueError('Invalid episode length/press count')
  if type(e['success']) is not bool or e['success']!=(e['final_true_wiped_ratio']==1):raise ValueError('Strict native success/100% ratio inconsistent')
  for k in ['collision_seen','joint_limit_seen']:
   if type(e['screen_safety'][k]) is not bool:raise ValueError('Missing trustworthy passive safety flags')
 wipe=[e['final_true_wiped_ratio'] for e in episodes];strict=sum(e['success'] for e in episodes);engineering=sum(safe95(e) for e in episodes)
 s={'n':15,'wipe_mean':statistics.mean(wipe),'wipe_sd_sample':statistics.stdev(wipe),'wipe_median':statistics.median(wipe),'wipe_min':min(wipe),
 'sr100_hits':strict,'sr100_rate':strict/15,'sr95_hits':engineering,'sr95_rate':engineering/15,
 'stagnation_mean':statistics.mean(e['max_stagnant_steps'] for e in episodes),'long_stall_episodes':sum(e['max_stagnant_steps']>=100 for e in episodes),
 'stationary_press_fraction':sum(e['stationary_press_steps'] for e in episodes)/sum(e['task_steps'] for e in episodes),
 'stationary_press_episode_fraction_mean':statistics.mean(e['stationary_press_steps']/e['task_steps'] for e in episodes),
 'tool_valid_mean':statistics.mean(e['tool_valid_fraction'] for e in episodes),'tool_valid_min':min(e['tool_valid_fraction'] for e in episodes),
 'force20_peak_N':max(e['peak_force_control_debiased_N'] for e in episodes),'force500_peak_N':max(e['peak_force_physics_debiased_N'] for e in episodes),
 'collision_episodes':sum(safety(e)[0] for e in episodes),'joint_limit_episodes':sum(safety(e)[1] for e in episodes),
 'over60_control_episodes':sum(safety(e)[2] for e in episodes),
 'over60_control_step_fraction':sum(e['force_over_60N_fraction_debiased']*e['task_steps'] for e in episodes)/sum(e['task_steps'] for e in episodes)}
 for key,hits in [('sr100',strict),('sr95',engineering)]:s[key+'_ci_low'],s[key+'_ci_high']=wilson(hits)
 return s

def group_gate(points):
 if len(points)!=3 or any(p['n']!=15 for p in points):raise ValueError('Exactly3 checkpoints, each N=15, required; never pooled N=45')
 g=PROTOCOL['gates'];means=[p['wipe_mean'] for p in points];strict=[p['sr100_rate'] for p in points]
 checks={'each_wipe_mean_ge92':all(v>=g['wipe_mean_min']-1e-12 for v in means),'wipe_range_le5pp':max(means)-min(means)<=g['wipe_mean_range_max']+1e-12,
 'each_sr100_ge10of15':all(p['sr100_hits']>=g['strict_success_count_min'] for p in points),'mean_sr100_ge70':statistics.mean(strict)>=g['strict_success_rate_three_point_mean_min']-1e-12,
 'each_sr95_ge12of15':all(p['sr95_hits']>=g['safe95_count_min'] for p in points),
 'each_zero_collision':all(p['collision_episodes']==0 for p in points),'each_zero_control_over60':all(p['over60_control_episodes']==0 for p in points),
 'each_joint_limit_le1':all(p['joint_limit_episodes']<=1 for p in points)}
 return {'passed':all(checks.values()),'checks':checks,'wipe_three_point_mean':statistics.mean(means),'wipe_three_point_range':max(means)-min(means),'sr100_three_point_mean':statistics.mean(strict),'pooled_binomial_CI_computed':False}
