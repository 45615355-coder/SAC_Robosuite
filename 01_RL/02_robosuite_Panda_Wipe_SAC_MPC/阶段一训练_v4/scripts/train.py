"""Stage-one SB3 SAC training. CPU MuJoCo physics; explicit manual entry point."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from tensorboard_events import ScalarEventWriter
from workflow import (add_training_arguments,apply_overrides,configure_backend,digest,finite_parameters,
    json_default,load_bound_model,load_run_config,make_vector_env,new_run_directory,resolve_device,
    run_evaluation,save_bound_model,versions,write_evaluation,write_json)
from workflow import print_evaluation_summary


class TrainingCallback(BaseCallback):
    def __init__(self,config,directory):
        super().__init__()
        self.config,self.directory=config,directory
        self.next_eval=config['evaluation']['frequency']
        self.next_checkpoint=config['training']['checkpoint_frequency']
        self.next_log=100
        self.next_print=5000
        self.best=None
        self.evaluation_seconds=self.save_seconds=0.
        self.evaluations=[]

    def _on_training_start(self):
        current=self.model.num_timesteps
        self.next_eval=(current//self.config['evaluation']['frequency']+1)*self.config['evaluation']['frequency']
        self.next_checkpoint=(current//self.config['training']['checkpoint_frequency']+1)*self.config['training']['checkpoint_frequency']
        self.next_log=current+100
        self.next_print=(current//5000+1)*5000
        remaining=max(0,self.config['training']['sac']['learning_starts']-current)
        print(f'[训练开始] 当前累计步={current} 目标累计步={self.model._total_timesteps} '
              f'距离网络学习还需={remaining}条经验',flush=True)

    def evaluate(self):
        started=time.perf_counter()
        print(f'[策略评估] 累计交互步={self.model.num_timesteps} 网络更新={self.model._n_updates}',flush=True)
        report=run_evaluation(self.model,self.config['environment'],self.config['evaluation']['seeds'])
        report.update(timesteps=self.model.num_timesteps,gradient_updates=self.model._n_updates)
        name=f'step_{self.model.num_timesteps:09d}_updates_{self.model._n_updates:09d}'
        write_evaluation(self.directory/'evaluations'/name,report)
        self.evaluations.append({'timesteps':self.model.num_timesteps,**report['summary']})
        summary=report['summary']
        score=(summary['success_rate'],summary['mean_final_true_wiped_ratio'],summary['mean_total_reward'])
        if self.best is None or score>self.best:
            self.best=score
            save_bound_model(self.model,self.directory/'models/best_model.zip',self.config)
            write_json(self.directory/'best_evaluation.json',report)
            print('[保存最佳模型]',self.directory/'models/best_model.zip',flush=True)
        for key,value in summary.items():
            if isinstance(value,(int,float)) and value is not None:self.logger.record('eval/'+key,value)
        self.evaluation_seconds+=time.perf_counter()-started
        print_evaluation_summary(summary)

    def _on_step(self):
        for info in self.locals.get('infos',[]):
            if 'episode_metrics' in info:
                episode=info['episode_metrics']
                with (self.directory/'logs/episodes.jsonl').open('a') as f:
                    f.write(json.dumps(episode,default=json_default,allow_nan=False)+'\n')
                for key,value in episode.items():
                    if isinstance(value,(int,float)):self.logger.record_mean('task/'+key,value)
        if self.num_timesteps>=self.next_eval and self.num_timesteps<self.model._total_timesteps:
            self.evaluate()
            self.next_eval+=self.config['evaluation']['frequency']
        if self.num_timesteps>=self.next_checkpoint:
            started=time.perf_counter()
            save_bound_model(self.model,self.directory/f'models/checkpoint_{self.num_timesteps:09d}.zip',self.config)
            self.save_seconds+=time.perf_counter()-started
            self.next_checkpoint+=self.config['training']['checkpoint_frequency']
            print(f'[保存检查点] 累计交互步={self.num_timesteps}',flush=True)
        if self.num_timesteps>=self.next_log:
            self.logger.record('time/total_timesteps',self.num_timesteps)
            self.logger.record('time/gradient_updates',self.model._n_updates)
            self.logger.dump(self.num_timesteps)
            self.next_log+=100
        if self.num_timesteps>=self.next_print:
            phase='收集经验' if self.num_timesteps<=self.config['training']['sac']['learning_starts'] else '策略学习'
            print(f'[训练/{phase}] 累计交互步={self.num_timesteps}/{self.model._total_timesteps} '
                  f'网络更新={self.model._n_updates}',flush=True)
            self.next_print=(self.num_timesteps//5000+1)*5000
        return True

    def _on_training_end(self):
        self.evaluate()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    configure_backend(args.render_backend)
    if args.resume and args.config:parser.error('Resume uses the bound snapshot; do not pass --config')
    if args.resume:
        if args.resume.name!='final_model.zip':parser.error('Resume requires final_model.zip and matching replay metadata')
        _,base=load_bound_model(args.resume,device=args.device or 'cpu')
    else:base=load_run_config(args.config or Path(__file__).resolve().parents[1]/'configs/sac_stage1_v4_visprio_pbrs_nocontact_500k.json')
    config=apply_overrides(base,args)
    config['training']['device']=resolve_device(config['training']['device'])
    config['versions']=versions()
    config['best_selection']=['success_rate','mean_final_true_wiped_ratio','mean_total_reward']
    config['step_units']={'total_timesteps':'all environments summed pure task transitions',
        'train_freq':'vector steps','gradient_steps': '-1 means one update per newly collected transition',
        'initialization':'not added to replay or total_timesteps'}
    from env_factory import LEGACY_REVISION,environment_revision
    revision=environment_revision(config['environment'])
    prefix='train' if revision==LEGACY_REVISION else 'train_'+revision
    directory=new_run_directory(args.output,prefix)
    (directory/'logs').mkdir();(directory/'models').mkdir()
    write_json(directory/'config.json',config)
    print(f'[初始化] 采样环境={config["training"]["n_envs"]} '
          f'网络设备={config["training"]["device"]} 每回合最多={config["environment"]["task_horizon"]}任务步',flush=True)
    print('[运行目录]',directory,flush=True)
    torch.set_num_threads(config['training']['torch_threads'])
    vec=make_vector_env(config,directory/'logs')
    try:
        if args.resume:
            model,bound=load_bound_model(args.resume,device=config['training']['device'])
            if digest(bound['environment'])!=digest(config['environment']):raise ValueError('Cannot change environment semantics while resuming')
            replay=args.resume.parent/'replay_buffer.pkl';meta=json.loads((args.resume.parent/'replay_metadata.json').read_text())
            if meta['model_sha256']!=hashlib.sha256(args.resume.read_bytes()).hexdigest():raise ValueError('Replay/model mismatch')
            if meta['replay_sha256']!=hashlib.sha256(replay.read_bytes()).hexdigest():raise ValueError('Replay file mismatch')
            if any(config['training']['sac'][k]!=bound['training']['sac'][k] for k in config['training']['sac']):
                raise ValueError('Resume preserves SAC hyperparameters; create a fresh experiment to change them')
            model.set_env(vec);model.load_replay_buffer(replay)
        else:
            model=SAC('MlpPolicy',vec,seed=config['training']['seed'],device=config['training']['device'],
                verbose=0,**config['training']['sac'])
        model.wipe_environment_digest=digest(config['environment'])
        logger=configure(str(directory/'logs'),['csv'])
        logger.output_formats.append(ScalarEventWriter(directory/'logs/tensorboard'))
        model.set_logger(logger)
        before=[p.detach().clone() for p in model.actor.parameters()]
        prior_steps,prior_updates=model.num_timesteps,model._n_updates
        callback=TrainingCallback(config,directory)
        started=time.perf_counter();interrupted=False
        try:
            model.learn(total_timesteps=config['training']['total_timesteps'],callback=callback,
                reset_num_timesteps=args.resume is None,log_interval=1)
        except KeyboardInterrupt:
            interrupted=True
            print('[中断] 保存当前模型和经验池。',flush=True)
        save_bound_model(model,directory/'models/final_model.zip',config)
        if config['training']['save_replay_buffer']:
            replay=directory/'models/replay_buffer.pkl';model.save_replay_buffer(replay)
            write_json(directory/'models/replay_metadata.json',{
                'model_sha256':hashlib.sha256((directory/'models/final_model.zip').read_bytes()).hexdigest(),
                'replay_sha256':hashlib.sha256(replay.read_bytes()).hexdigest(),
                'timesteps':model.num_timesteps,'gradient_updates':model._n_updates})
        elapsed=time.perf_counter()-started
        summary={'interrupted':interrupted,'total_timesteps':model.num_timesteps,
            'transitions_this_run':model.num_timesteps-prior_steps,'gradient_updates_this_run':model._n_updates-prior_updates,
            'device':str(model.device),'n_envs':config['training']['n_envs'],'physics':'CPU MuJoCo',
            'actor_parameters_changed':any(not torch.equal(a,b) for a,b in zip(before,model.actor.parameters())),
            'parameters_finite':finite_parameters(model),'seconds_including_evaluation_and_final_save':elapsed,
            'seconds_evaluation':callback.evaluation_seconds,'seconds_periodic_save':callback.save_seconds,
            'training_transitions_per_wall_second':(model.num_timesteps-prior_steps)/elapsed,
            'replay_transitions':model.replay_buffer.size()*model.replay_buffer.n_envs,
            'replay_timeouts':int(model.replay_buffer.timeouts[:model.replay_buffer.size()].sum()),
            'tensorboard_format':'standard scalar Event/TFRecord; no TensorBoard package required to write',
            'evaluations':callback.evaluations}
        logger.record('time/total_timesteps',model.num_timesteps);logger.dump(model.num_timesteps);logger.close()
        write_json(directory/'training_summary.json',summary)
        print('RUN_DIRECTORY',directory,flush=True)
        print(f'[训练结束] 累计交互步={model.num_timesteps} 本次更新={model._n_updates-prior_updates} '
              f'参数有限={summary["parameters_finite"]} 耗时={elapsed:.1f}秒',flush=True)
        print('[最终模型]',directory/'models/final_model.zip',flush=True)
        print('[训练摘要]',directory/'training_summary.json',flush=True)
    finally:vec.close()


if __name__=='__main__':main()
