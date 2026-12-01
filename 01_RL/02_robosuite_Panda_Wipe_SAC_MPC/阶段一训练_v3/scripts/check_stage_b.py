"""Run version/branch contracts; SAC learn/train are explicitly blocked throughout."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True

from workflow import PROJECT_ROOT,configure_backend,new_run_directory,write_json


def flatten(suite):
    for item in suite:
        if isinstance(item,unittest.TestSuite):yield from flatten(item)
        else:yield item


class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,value):
        for stream in self.streams:stream.write(value)
    def flush(self):
        for stream in self.streams:stream.flush()


def check_protection(path):
    if not path.is_file():return {'available':False,'note':'Local original-run manifest absent; portable legacy hashes still tested'}
    data=json.loads(path.read_text())
    old=PROJECT_ROOT.parent/'阶段一训练_v1'
    changed=[]
    current={str(f.relative_to(old)):{'size':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns}
             for f in old.rglob('*') if f.is_file()}
    if current!=data['v1_files']:
        changed.extend(k for k in set(current)|set(data['v1_files']) if current.get(k)!=data['v1_files'].get(k))
    for name,expected in data['v1_sha256'].items():
        file=old/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:changed.append(name)
    return {'available':True,'files_metadata_checked':len(data['v1_files']),
            'files_sha256_checked':len(data['v1_sha256']),'changed':sorted(set(changed))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-native',action='store_true',help='Only offline fixtures, no MuJoCo stepping/rendering')
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'],default='egl')
    parser.add_argument('--output',type=Path,help='New output directory; refuses overwrite')
    args=parser.parse_args()
    configure_backend(args.render_backend)
    directory=new_run_directory(args.output,'stage_b_checks')
    sys.path.insert(0,str(PROJECT_ROOT/'tests'))
    suite=unittest.defaultTestLoader.discover(str(PROJECT_ROOT/'tests'))
    selected=[]
    for test in flatten(suite):
        if args.skip_native and test.__class__.__module__ in ['test_task_horizon','test_revision_native','test_revision_vector']:continue
        selected.append(test)
    before=check_protection(PROJECT_ROOT/'results/stage_b_checks/protected_before.json')
    from stable_baselines3 import SAC
    started=time.perf_counter()
    with (directory/'tests.log').open('w') as log:
        with patch.object(SAC,'learn',side_effect=AssertionError('Training is forbidden during stage B')) as learn:
            with patch.object(SAC,'train',side_effect=AssertionError('Gradient updates are forbidden during stage B')) as train:
                result=unittest.TextTestRunner(stream=Tee(sys.stdout,log),verbosity=2).run(unittest.TestSuite(selected))
    after=check_protection(PROJECT_ROOT/'results/stage_b_checks/protected_before.json')
    measurements={test.__class__.__name__:test.__class__.measurements for test in selected if hasattr(test.__class__,'measurements')}
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'offline fixtures'+('' if args.skip_native else ' and fixed-action native environment contracts'),
            'training_started':False,'policy_performance_evaluation_started':False,
            'sac_learn_calls':learn.call_count,'sac_train_calls':train.call_count,
            'tests_run':result.testsRun,'skipped':[{'test':test.id(),'reason':why} for test,why in result.skipped],
            'failures':[test.id() for test,_ in result.failures],
            'errors':[test.id() for test,_ in result.errors],
            'seconds_wall':time.perf_counter()-started,
            'protection_before':before,'protection_after':after,
            'measurements':measurements,
            'test_ids':[test.id() for test in selected]}
    report['passed']=result.wasSuccessful() and not after.get('changed') and not before.get('changed')
    write_json(directory/'report.json',report)
    print('CHECK_DIRECTORY',directory,flush=True)
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':main()
