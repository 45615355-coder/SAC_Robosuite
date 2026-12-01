"""Deterministic model evaluation with snapshot binding and shared task metrics."""
import argparse
from pathlib import Path

from workflow import (configure_backend,load_bound_model,new_run_directory,run_evaluation,
                      versions,write_evaluation,write_json,print_evaluation_summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--device',choices=['cpu','cuda','cuda:0','auto'],default='cpu')
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'])
    parser.add_argument('--save-traces',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();configure_backend(args.render_backend)
    model,config=load_bound_model(args.model,args.config,args.device)
    seeds=args.seeds or config['evaluation']['seeds']
    report=run_evaluation(model,config['environment'],seeds,save_traces=args.save_traces)
    report.update(versions=versions(),binding_verified=config['binding_verified'],deterministic=True)
    directory=new_run_directory(args.output,'evaluate')
    write_json(directory/'config.json',config);write_evaluation(directory,report)
    print_evaluation_summary(report['summary'])
    print('[详细评估]',directory/'evaluation.json',flush=True)
    print('EVALUATION_DIRECTORY',directory,flush=True)


if __name__=='__main__':main()
