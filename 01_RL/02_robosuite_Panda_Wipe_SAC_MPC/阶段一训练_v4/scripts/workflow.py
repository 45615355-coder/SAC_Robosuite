"""Configuration binding, vector sampling, shared evaluation and run artifacts."""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import time
import warnings

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT/'configs/sac_stage1.json'


def json_default(value):
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=json_default)+'\n')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=json_default,allow_nan=False).encode()).hexdigest()


def configure_backend(name):
    selected=name or os.environ.get('MUJOCO_GL','egl')
    if selected not in ['egl','osmesa','glfw']:raise ValueError('Unsupported render backend')
    os.environ['MUJOCO_GL']=selected
    configure_console()
    return selected


def configure_console():
    from robosuite.utils.log_utils import ROBOSUITE_DEFAULT_LOGGER

    ROBOSUITE_DEFAULT_LOGGER.setLevel(logging.WARNING)
    warnings.filterwarnings(
        'ignore', category=UserWarning, module=r'gymnasium\.spaces\.box',
        message=r".*WARN: Box (low|high)'s precision lowered by casting to float32.*")


def print_evaluation_summary(summary):
    contact = summary['mean_contact_force_debiased_N']
    contact_text = '无接触样本' if contact is None else f'{contact:.2f} N'
    print(f'[评估汇总] 成功率={summary["success_rate"]:.1%} '
          f'最终擦拭率={summary["mean_final_true_wiped_ratio"]:.1%} '
          f'回报={summary["mean_total_reward"]:.3f} 接触均力={contact_text}', flush=True)


def versions():
    result={}
    for package in ['robosuite','mujoco','stable-baselines3','gymnasium','numpy','opencv-python','torch']:
        result[package]=importlib.metadata.version(package)
    result.update(physics_backend='CPU MuJoCo',render_backend=os.environ.get('MUJOCO_GL'),
        cuda_available=torch.cuda.is_available(),cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return result


def resolve_device(device):
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA requested but this PyTorch environment has no available CUDA device')
    return device


def load_run_config(path=None):
    from env_factory import read_config,validate_config
    path=Path(path or DEFAULT_TRAIN_CONFIG).resolve()
    config=json.loads(path.read_text())
    if 'environment' not in config:
        config['environment']=read_config(path.parent/config['environment_config'])
    validate_config(config['environment'])
    if config.get('format_version')!=2:raise ValueError('Unsupported training snapshot format')
    _validate_pbrs_discount(config)
    return config


def _validate_pbrs_discount(config):
    from env_factory import PBRS_REVISION,NO_CONTACT_REVISION,environment_revision
    if environment_revision(config['environment']) in [PBRS_REVISION,NO_CONTACT_REVISION]:
        if config['training']['sac']['gamma'] != config['environment']['pbrs_reward']['gamma']:
            raise ValueError('PBRS gamma must equal SAC gamma, including loaded snapshots and overrides')


def add_training_arguments(parser):
    parser.add_argument('--config',type=Path,default=None)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--device',choices=['cpu','cuda','cuda:0','auto'])
    parser.add_argument('--n-envs',type=int)
    parser.add_argument('--vec-env',choices=['dummy','subproc'])
    parser.add_argument('--resolution',type=int,choices=[128,256])
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'])
    parser.add_argument('--torch-threads',type=int)
    parser.add_argument('--learning-rate',type=float)
    parser.add_argument('--buffer-size',type=int)
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--learning-starts',type=int)
    parser.add_argument('--gamma',type=float)
    parser.add_argument('--tau',type=float)
    parser.add_argument('--ent-coef')
    parser.add_argument('--net-arch',type=int,nargs='+')
    parser.add_argument('--train-freq',type=int)
    parser.add_argument('--gradient-steps',type=int)
    parser.add_argument('--eval-frequency',type=int)
    parser.add_argument('--eval-seeds',type=int,nargs='+')
    parser.add_argument('--checkpoint-frequency',type=int)
    parser.add_argument('--set',action='append',default=[],metavar='PATH=JSON')
    parser.add_argument('--output',type=Path)


def apply_overrides(config,args):
    config=copy.deepcopy(config)
    config.pop('binding',None);config.pop('binding_verified',None)
    training=config['training'];sac=training['sac']
    for key in ['seed','device','n_envs','vec_env','torch_threads','checkpoint_frequency']:
        if getattr(args,key,None) is not None:training[key]=getattr(args,key)
    if args.steps is not None:training['total_timesteps']=args.steps
    for key in ['learning_rate','buffer_size','batch_size','learning_starts','gamma','tau','train_freq','gradient_steps']:
        if getattr(args,key,None) is not None:sac[key]=getattr(args,key)
    if args.ent_coef is not None:
        sac['ent_coef']=args.ent_coef if args.ent_coef.startswith('auto') else float(args.ent_coef)
    if args.net_arch is not None:sac['policy_kwargs']['net_arch']=args.net_arch
    if args.eval_frequency is not None:config['evaluation']['frequency']=args.eval_frequency
    if args.eval_seeds is not None:config['evaluation']['seeds']=args.eval_seeds
    if args.resolution:
        config['environment']['_camera']['width']=config['environment']['_camera']['height']=args.resolution
    for item in args.set:
        path,sep,text=item.partition('=')
        if not sep:raise ValueError('--set requires dotted.path=JSON')
        target=config;parts=path.split('.')
        for part in parts[:-1]:target=target[part]
        if parts[-1] not in target:raise ValueError(f'Unknown config field: {path}')
        target[parts[-1]]=json.loads(text)
    config['environment']['seed']=training['seed']
    validate_training_config(config)
    return config


def validate_training_config(config):
    from env_factory import validate_config
    validate_config(config['environment'])
    _validate_pbrs_discount(config)
    t=config['training'];s=t['sac']
    if t['n_envs']<1 or t['total_timesteps']<1 or t['torch_threads']<1:raise ValueError('Counts must be positive')
    if s['train_freq']<1 or s['gradient_steps']==0 or s['gradient_steps'] < -1:raise ValueError('Invalid update cadence')
    if t['total_timesteps'] % (t['n_envs']*s['train_freq']):raise ValueError('Steps must be divisible by n_envs * train_freq')
    if s['buffer_size']<t['n_envs'] or s['learning_starts']<0:raise ValueError('Invalid replay/warmup configuration')
    if config['evaluation']['frequency']<1 or t['checkpoint_frequency']<1:raise ValueError('Save/evaluation frequencies must be positive')
    if not config['evaluation']['seeds']:raise ValueError('Validation seed set cannot be empty')


def new_run_directory(output=None,prefix='train'):
    path=Path(output) if output else PROJECT_ROOT/'results'/f'{prefix}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    path.mkdir(parents=True,exist_ok=False)
    return path


def make_worker(environment,seed,monitor_path=None,worker=False):
    configure_console()
    from env_factory import make_env
    from metrics import EpisodeStatisticsWrapper
    from stable_baselines3.common.monitor import Monitor
    if worker:torch.set_num_threads(1)
    config=copy.deepcopy(environment);config['seed']=seed
    env=EpisodeStatisticsWrapper(make_env(config))
    return Monitor(env,filename=str(monitor_path) if monitor_path else None,
        info_keywords=('is_success','truth_wiped_ratio','task_time_seconds'))


def make_vector_env(config,directory=None):
    from functools import partial
    from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
    t=config['training']
    factories=[partial(make_worker,config['environment'],t['seed']+i,
        Path(directory)/f'train_{i}' if directory else None,worker=t['vec_env']=='subproc') for i in range(t['n_envs'])]
    return DummyVecEnv(factories) if t['vec_env']=='dummy' else SubprocVecEnv(factories,start_method='spawn')


def finite_parameters(model):
    return all(bool(torch.isfinite(p).all()) for p in model.policy.parameters())


def save_bound_model(model,path,config):
    from env_factory import LEGACY_REVISION,environment_revision,validate_config
    validate_config(config['environment'])
    _validate_pbrs_discount(config)
    revision=environment_revision(config['environment'])
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not finite_parameters(model):raise ValueError('Refusing to save nonfinite model parameters')
    model.wipe_environment_digest=digest(config['environment'])
    model.wipe_observation_schema=config['environment']['_observation']['schema']
    if revision!=LEGACY_REVISION:model.wipe_environment_revision=revision
    model.save(path)
    snapshot=copy.deepcopy(config)
    snapshot['binding']={'environment_digest':model.wipe_environment_digest,
        'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'timesteps':model.num_timesteps,
        'gradient_updates':model._n_updates}
    if revision!=LEGACY_REVISION:
        snapshot['binding'].update(environment_revision=revision,observation_schema=model.wipe_observation_schema)
    write_json(path.with_suffix('.zip.config.json'),snapshot)


def load_bound_model(path,config_path=None,device='cpu'):
    from env_factory import LEGACY_REVISION,environment_revision
    from stable_baselines3 import SAC
    path=Path(path).resolve()
    bound_path=path.with_suffix('.zip.config.json')
    selected=Path(config_path) if config_path else bound_path
    if not selected.is_file():raise ValueError('Model configuration missing: provide --config SNAPSHOT.json')
    config=load_run_config(selected)
    revision=environment_revision(config['environment'])
    if bound_path.is_file():
        bound=json.loads(bound_path.read_text())
        binding=bound['binding']
        if environment_revision(bound['environment'])!=revision:
            raise ValueError('Configuration mismatch: environment_revision differs from the bound model')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=binding['model_sha256']:raise ValueError('Model file does not match its bound snapshot')
        if digest(config['environment'])!=binding['environment_digest']:raise ValueError('Configuration mismatch: environment/camera/observation/action settings differ')
        if revision!=LEGACY_REVISION:
            if binding.get('environment_revision')!=revision or binding.get('observation_schema')!=config['environment']['_observation']['schema']:
                raise ValueError('New revision binding is missing or incompatible')
    elif revision!=LEGACY_REVISION:
        raise ValueError('New environment revisions require a model with its bound sidecar')
    torch.set_num_threads(config['training'].get('torch_threads',1))
    model=SAC.load(path,device=resolve_device(device))
    actual=getattr(model,'wipe_environment_digest',None)
    if actual is not None and actual!=digest(config['environment']):raise ValueError('Embedded model/environment digest mismatch')
    schema=getattr(model,'wipe_observation_schema',None)
    if schema is not None and schema!=config['environment']['_observation']['schema']:
        raise ValueError('Embedded observation schema mismatch')
    if revision!=LEGACY_REVISION:
        if actual is None or getattr(model,'wipe_environment_revision',None)!=revision:
            raise ValueError('Embedded environment_revision binding mismatch')
    if model.observation_space.shape!=(23,) or model.action_space.shape!=(3,):raise ValueError('Model input/output dimensions are incompatible')
    from env_factory import PBRS_REVISION,NO_CONTACT_REVISION
    if revision in [PBRS_REVISION,NO_CONTACT_REVISION] and model.gamma!=config['environment']['pbrs_reward']['gamma']:
        raise ValueError('Embedded SAC gamma differs from PBRS discount')
    if not finite_parameters(model):raise ValueError('Loaded model has nonfinite parameters')
    config['binding_verified']=actual is not None
    return model,config


def run_evaluation(model,environment,seeds,frame_hook=None,save_traces=False):
    from env_factory import make_env
    from metrics import EpisodeMetrics,summarize
    seeds=list(seeds)
    print(f'[评估开始] 共 {len(seeds)} 轮，每轮最多 {environment["task_horizon"]} 个任务步', flush=True)
    env=make_env(copy.deepcopy(environment));episodes=[];traces=[]
    try:
        for index, seed in enumerate(seeds, 1):
            started=time.perf_counter()
            obs,initial=env.reset(seed=int(seed))
            stats=EpisodeMetrics(int(seed),initial['initialization'])
            if frame_hook:frame_hook(env,int(seed),0,initial,False)
            trace=[]
            while True:
                action,_=model.predict(obs,deterministic=True)
                obs,reward,term,trunc,info=env.step(action)
                stats.update(reward,info)
                if save_traces:trace.append({'reward':reward,**info})
                if frame_hook:frame_hook(env,int(seed),len(stats.rows),info,term or trunc)
                if term or trunc:break
            episode=stats.finish();episode.update(terminated=term,truncated=trunc)
            episodes.append(episode)
            print(f'[评估] {index}/{len(seeds)} seed={seed} '
                  f'任务步={episode["task_steps"]} 擦拭率={episode["final_true_wiped_ratio"]:.1%} '
                  f'回报={episode["total_reward"]:.3f} 结束={episode["end_reason"]} '
                  f'耗时={time.perf_counter()-started:.1f}秒', flush=True)
            if save_traces:traces.append({'seed':int(seed),'steps':trace})
    finally:env.close()
    return {'summary':summarize(episodes),'episodes':episodes,'traces':traces}


def write_evaluation(directory,report):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    write_json(directory/'evaluation.json',report)
    keys=['seed','success','final_true_wiped_ratio','visual_remaining_ratio','task_steps','task_seconds',
        'end_reason','total_reward','mean_action_change','peak_force_control_raw_N','peak_force_control_debiased_N',
        'peak_force_physics_raw_N','peak_force_physics_debiased_N','mean_contact_force_debiased_N',
        'force_over_30N_fraction_debiased','force_over_60N_fraction_debiased']
    if report['episodes'] and all('total_static_reward_removed' in episode for episode in report['episodes']):
        keys+=['total_reward_native','total_reward_corrected','total_static_reward_removed','stall_reward_active_steps']
    if report['episodes'] and all('total_distance_reward_pbrs' in e for e in report['episodes']):
        keys+=['total_reward_native','total_reward_corrected','total_distance_reward_native',
               'total_distance_reward_pbrs','discounted_distance_reward_pbrs',
               'pbrs_phi_initial','pbrs_phi_final_state','pbrs_phi_final_effective','pbrs_gamma','pbrs_k',
               'pbrs_absorbing_steps','pbrs_telescoping_error','max_reward_component_sum_error',
               'max_corrected_reward_component_sum_error']
    if report['episodes'] and all('total_contact_reward_removed' in e for e in report['episodes']):
        keys+=['total_contact_reward_removed','total_press_reward_removed','total_contact_press_reward_removed']
    with (directory/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for episode in report['episodes']:writer.writerow({k:episode[k] for k in keys})
