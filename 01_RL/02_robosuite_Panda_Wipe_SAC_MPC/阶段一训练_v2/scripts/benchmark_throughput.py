"""Short CPU-MuJoCo sampling/SAC throughput matrix. Never runs a million-step job."""
import argparse
import copy
import itertools
import json
import time

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

from workflow import (configure_backend,finite_parameters,load_run_config,make_vector_env,
    new_run_directory,resolve_device,versions,write_json)


def align(value,quantum):
    return max(quantum,((value+quantum-1)//quantum)*quantum)


def run_case(config,args,directory):
    t=config['training'];n=t['n_envs'];s=t['sac']
    torch.set_num_threads(t['torch_threads'])
    vec=make_vector_env(config)
    try:
        started=time.perf_counter();obs=vec.reset();reset_seconds=time.perf_counter()-started
        reset_per_worker=vec.get_attr('last_reset_ms')
        model=SAC('MlpPolicy',vec,seed=t['seed'],device=t['device'],verbose=0,**s)
        model.set_logger(configure(str(directory/'logs'),[]))
        sample_steps=align(args.sample_steps,n)
        valid=[];started=time.perf_counter()
        for _ in range(sample_steps//n):
            action,_=model.predict(obs,deterministic=False)
            obs,_,_,infos=vec.step(action)
            valid.extend(i['vision_tool_valid'] for i in infos)
        sampling_seconds=time.perf_counter()-started
        warmup=align(args.warmup_steps,n*s['train_freq'])
        model.learning_starts=warmup
        model.learn(total_timesteps=warmup,reset_num_timesteps=True)
        updates_before=model._n_updates;steps_before=model.num_timesteps
        resets_before=vec.get_attr('reset_count')
        transitions=align(args.steps,n*s['train_freq'])
        started=time.perf_counter()
        model.learn(total_timesteps=transitions,reset_num_timesteps=False)
        elapsed=time.perf_counter()-started
        updates=model._n_updates-updates_before
        actual=model.num_timesteps-steps_before
        auto_resets=sum(vec.get_attr('reset_count'))-sum(resets_before)
        # Short windows with no complete episode need an explicit reset allowance.
        reset_allowance=reset_seconds/(n*config['environment']['task_horizon']) if auto_resets==0 else 0.
        seconds_per_transition=elapsed/actual+reset_allowance
        eval_calls=(1000000+config['evaluation']['frequency']-1)//config['evaluation']['frequency']
        eval_steps_upper=eval_calls*len(config['evaluation']['seeds'])*config['environment']['task_horizon']
        # Validation uses one environment; vector sampling FPS is divided by n as a labeled proxy.
        eval_single_env_fps=(sample_steps/sampling_seconds)/n
        estimate_train=1000000*seconds_per_transition
        estimate_eval=eval_steps_upper/eval_single_env_fps
        renderers=vec.get_attr('opengl_renderer')
        result={'status':'ok','resolution':config['environment']['_camera']['width'],'n_envs':n,
            'vec_env':t['vec_env'],'device':str(model.device),'render_backend':args.render_backend,
            'reset_wall_ms':reset_seconds*1000,'reset_worker_ms':reset_per_worker,
            'sampling_transitions':sample_steps,'sampling_seconds':sampling_seconds,
            'sampling_fps':sample_steps/sampling_seconds,'sampling_tool_valid_fraction':float(np.mean(valid)),
            'training_transitions':actual,'gradient_updates':updates,'training_seconds':elapsed,
            'warmup_transitions':warmup,'updates_per_transition':updates/actual,
            'comprehensive_fps':actual/elapsed,'timed_auto_resets':auto_resets,
            'reset_allowance_seconds_per_transition':reset_allowance,
            'estimated_1m_training_hours_excluding_eval_and_saves':estimate_train/3600,
            'estimated_validation_hours_proxy':estimate_eval/3600,
            'estimated_1m_hours_with_validation_proxy':(estimate_train+estimate_eval)/3600,
            'opengl_renderer':renderers[0] if len(set(renderers))==1 else renderers,
            'worker_opengl_renderers':renderers,'parameters_finite':finite_parameters(model),
            'estimate_assumptions':['Stationary short-window throughput; no checkpoint/disk cost.',
                'If no timed episode reset occurred, add measured vector reset wall time amortized over 500 task steps per worker.',
                'Validation proxy assumes every validation episode reaches task_horizon and single-env FPS equals vector sampling FPS / n_envs.',
                'Short or failing episodes can change reset frequency and total duration; throughput is not perception or learning validation.']}
        if updates==0 or not result['parameters_finite']:raise RuntimeError('Benchmark did not perform finite SAC updates')
        return result
    finally:vec.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=None)
    parser.add_argument('--resolutions',type=int,nargs='+',choices=[128,256],default=[256])
    parser.add_argument('--n-envs',type=int,nargs='+',default=[1])
    parser.add_argument('--vec-env',nargs='+',choices=['dummy','subproc'],default=['dummy'])
    parser.add_argument('--devices',nargs='+',choices=['cpu','cuda'],default=['cpu'])
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'],default='egl')
    parser.add_argument('--steps',type=int,default=256)
    parser.add_argument('--sample-steps',type=int,default=128)
    parser.add_argument('--warmup-steps',type=int,default=64)
    parser.add_argument('--torch-threads',type=int,default=1)
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    if min(args.steps,args.sample_steps,args.warmup_steps,args.torch_threads,*args.n_envs)<1:parser.error('Counts must be positive')
    configure_backend(args.render_backend)
    base=load_run_config(args.config);directory=new_run_directory(args.output,'benchmark')
    report={'versions':versions(),'scope':'short sampling and SAC-update benchmark; CPU MuJoCo physics','cases':[]}
    for index,(resolution,n,vec_kind,device) in enumerate(itertools.product(args.resolutions,args.n_envs,args.vec_env,args.devices)):
        config=copy.deepcopy(base);config['environment']['_camera']['width']=config['environment']['_camera']['height']=resolution
        config['training'].update(n_envs=n,vec_env=vec_kind,device=device,torch_threads=args.torch_threads)
        config['training']['sac']['learning_starts']=align(args.warmup_steps,n*config['training']['sac']['train_freq'])
        config['benchmark_window']={'requested_sample_steps':args.sample_steps,'requested_training_steps':args.steps,
            'requested_warmup_steps':args.warmup_steps,'purpose':'short throughput measurement, not learning evaluation'}
        case_dir=directory/f'case_{index:03d}';case_dir.mkdir();write_json(case_dir/'config.json',config)
        try:
            config['training']['device']=resolve_device(device)
            result=run_case(config,args,case_dir)
        except ValueError as exc:
            result={'status':'skipped' if device=='cuda' and not torch.cuda.is_available() else 'error',
                'resolution':resolution,'n_envs':n,'vec_env':vec_kind,'device':device,'reason':str(exc)}
        except Exception as exc:
            result={'status':'error','resolution':resolution,'n_envs':n,'vec_env':vec_kind,'device':device,'reason':repr(exc)}
        report['cases'].append(result);write_json(directory/'benchmark.json',report)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    print('BENCHMARK_DIRECTORY',directory,flush=True)
    if not any(c['status']=='ok' for c in report['cases']):raise SystemExit(1)


if __name__=='__main__':main()
