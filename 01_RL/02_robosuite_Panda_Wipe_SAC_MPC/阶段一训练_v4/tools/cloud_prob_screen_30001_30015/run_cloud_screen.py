"""CUDA/NVIDIA-EGL-only screen; no training and no alternative seed set."""
import argparse,csv,json,os,sys,time,traceback
from pathlib import Path
from unittest.mock import patch
from common import *

def require_cuda(torch_module=None):
 if torch_module is None:import torch as torch_module
 if not torch_module.cuda.is_available():raise RuntimeError('CUDA unavailable: refusing policy evaluation before model/environment creation')
 device='cuda:0';value=torch_module.ones(1,device=device).sum().item()
 if value!=1:raise RuntimeError('CUDA allocation/execution check failed')
 return {'device':device,'name':torch_module.cuda.get_device_name(0),'torch_version':str(torch_module.__version__)}

def check_gl_strings(values):
 vendor=values.get('GL_VENDOR','');renderer=values.get('GL_RENDERER','');text=(vendor+' '+renderer).lower()
 if 'nvidia' not in vendor.lower() or 'nvidia' not in renderer.lower() or any(s in text for s in ['llvmpipe','softpipe','swiftshader','swrast']):raise RuntimeError('Real NVIDIA EGL required; refusing renderer: '+str(values))
 return values

def gl_strings():
 from OpenGL import GL
 return check_gl_strings({k:(GL.glGetString(getattr(GL,k)) or b'').decode() for k in ['GL_VENDOR','GL_RENDERER','GL_VERSION']})

def require_nvidia_egl():
 if os.environ.get('MUJOCO_GL')!='egl' or os.environ.get('PYOPENGL_PLATFORM')!='egl':raise RuntimeError('EGL backend not selected')
 import mujoco
 model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 2"/><geom type="sphere" size="0.1"/></worldbody></mujoco>')
 data=mujoco.MjData(model);mujoco.mj_forward(model,data)
 renderer=mujoco.Renderer(model,height=32,width=32)
 try:renderer.update_scene(data);renderer.render();return gl_strings()
 finally:renderer.close()

def extend_csv(folder,episodes):
 path=folder/'episodes.csv'
 with path.open(newline='') as f:old=list(csv.DictReader(f));fields=list(old[0])
 extra=['max_stagnant_steps','stationary_press_steps','stationary_press_fraction','tool_valid_fraction','screen_collision_seen','screen_joint_limit_seen']
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields+extra);w.writeheader()
  for row,e in zip(old,episodes):w.writerow({**row,**{k:e[k] for k in extra[:2]+['tool_valid_fraction']},'stationary_press_fraction':e['stationary_press_steps']/e['task_steps'],'screen_collision_seen':e['screen_safety']['collision_seen'],'screen_joint_limit_seen':e['screen_safety']['joint_limit_seen']})

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--group',choices=['seed100','seed42','all'],required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--project-root',type=Path,default=PROJECT);p.add_argument('--require-cuda',action='store_true',required=True);p.add_argument('--require-nvidia-egl',action='store_true',required=True)
 p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS),help='Only the exact fixed list30001-30015 is accepted')
 p.add_argument('--dry-run',action='store_true',help='Verify files and produce plan only; no CUDA/EGL check, model loading, rendering or episodes')
 args=p.parse_args(argv);validate_seeds(args.seeds);root=args.project_root.resolve();output=args.output.resolve()
 if output.exists():raise FileExistsError('Refusing existing output directory: '+str(output))
 for sub in ['scripts','configs','results/autodl_20261201']:
  if output.is_relative_to((root/sub).resolve()):raise ValueError('Output may not be inside frozen source/config/archive')
 manifest=load_manifest(root);code_hash=verify_code(root);protocol_hash=check_protocol()
 entries=[e for e in manifest['models'] if args.group=='all' or e['group']==args.group]
 plan={'group':args.group,'models':[e['id'] for e in entries],'seeds':list(SEEDS),'episodes_planned':15*len(entries),'protocol_sha256':protocol_hash,'runtime_code_digest':code_hash,'manifest_sha256':sha(HERE/'models_manifest.json'),'dry_run':args.dry_run}
 if args.dry_run:
  output.mkdir(parents=True,exist_ok=False);write_json(output/'dry_run_plan.json',{**plan,'hardware_checks':'NOT RUN','model_loading':False,'policy_episodes_executed':0});print(json.dumps(plan,ensure_ascii=False));return
 # Both fail-closed checks happen before importing workflow or loading policies.
 hardware={'cuda':require_cuda()}
 os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
 hardware['egl_preflight']=require_nvidia_egl()
 sys.path.insert(0,str(root/'scripts'))
 from stable_baselines3 import SAC
 from workflow import load_bound_model,run_evaluation,write_evaluation,versions
 output.mkdir(parents=True,exist_ok=False);write_json(output/'run_manifest.json',{**plan,'hardware':hardware,'versions':versions(),'synthetic':False})
 started=time.perf_counter();done=[]
 try:
  with patch.object(SAC,'learn',side_effect=RuntimeError('Training forbidden')),patch.object(SAC,'train',side_effect=RuntimeError('Training forbidden')):
   for entry in entries:
    path,_,_=verify_entry(entry,root);folder=output/entry['id'];folder.mkdir(exist_ok=False)
    model,config=load_bound_model(path,device='cuda:0')
    if model.device.type!='cuda' or model.num_timesteps!=entry['timesteps'] or model._n_updates!=entry['gradient_updates']:raise RuntimeError('Loaded model device/update metadata mismatch')
    before=model._n_updates;safety_rows={}
    def hook(env,seed,step,info,ended):
     validate_seeds(list(SEEDS))
     if seed not in SEEDS:raise RuntimeError('Unexpected episode seed')
     if step==0:
      env.adapter.raw.sim._render_context_offscreen.gl_ctx.make_current()
      safety_rows[seed]={'collision_seen':False,'joint_limit_seen':False,'collision_control_steps':0,'joint_limit_control_steps':0,'gl':gl_strings()}
     d=safety_rows[seed];raw=env.adapter.raw
     collision=bool(raw.check_contact(raw.robots[0].robot_model));limit=bool(raw.robots[0].check_q_limits())
     d['collision_seen']|=collision;d['joint_limit_seen']|=limit
     if step:d['collision_control_steps']+=int(collision);d['joint_limit_control_steps']+=int(limit)
    report=run_evaluation(model,config['environment'],SEEDS,frame_hook=hook,save_traces=False)
    validate_seeds([e['seed'] for e in report['episodes']])
    for e in report['episodes']:e['screen_safety']=safety_rows[e['seed']]
    assert model._n_updates==before
    report.update(deterministic=True,binding_verified=config['binding_verified'],versions=versions(),
      screen_metadata={'model_id':entry['id'],'group':entry['group'],'point':entry['point'],'timesteps':entry['timesteps'],'gradient_updates':entry['gradient_updates'],
       'model_sha256':entry['model_sha256'],'config_sha256':entry['config_sha256'],'protocol_sha256':protocol_hash,'runtime_code_digest':code_hash,'device':'cuda:0','hardware':hardware,'synthetic':False})
    # Original evaluation and metric semantics are retained; only passive diagnostics are added.
    point=point_stats(report['episodes']);write_json(folder/'config.json',config);write_evaluation(folder,report);extend_csv(folder,report['episodes']);write_json(folder/'screen_summary.json',point)
    done.append(entry['id']);write_json(output/'progress.json',{'completed':done,'elapsed_seconds':time.perf_counter()-started});print('MODEL_COMPLETE',entry['id'],flush=True)
  write_json(output/'completed.json',{'models':done,'episodes':15*len(done),'elapsed_seconds':time.perf_counter()-started,'protocol_sha256':protocol_hash})
 except Exception:
  write_json(output/'FAILED.json',{'completed_models':done,'error':traceback.format_exc()});raise

if __name__=='__main__':
 try:main()
 except Exception as exc:print('SCREEN_REFUSED_OR_FAILED:',str(exc),file=sys.stderr);sys.exit(2)
