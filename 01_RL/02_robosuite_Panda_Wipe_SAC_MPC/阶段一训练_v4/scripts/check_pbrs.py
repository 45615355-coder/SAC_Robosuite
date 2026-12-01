"""Stage-one v3 pre-training self-check: never learn, train or evaluate a policy."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
import cv2
cv2.setNumThreads(1)
from workflow import PROJECT_ROOT,configure_backend,new_run_directory,write_json,versions
from check_stage_b import flatten,Tee


def old_round_manifest():
    root=PROJECT_ROOT.parent;entries={}
    for version in ['阶段一训练_v1','阶段一训练_v2']:
        for f in sorted((root/version).rglob('*')):
            key=str(f.relative_to(root))
            if f.is_symlink():entries[key]={'symlink':os.readlink(f)}
            elif f.is_file():
                h=hashlib.sha256()
                with f.open('rb') as stream:
                    for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
                entries[key]={'bytes':f.stat().st_size,'sha256':h.hexdigest()}
    return entries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-native',action='store_true',help='Offline fixtures only; does not certify 4-worker/500-step contracts')
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'],default='egl')
    parser.add_argument('--output',type=Path,help='New output directory, refuses existing paths')
    args=parser.parse_args();configure_backend(args.render_backend)
    directory=new_run_directory(args.output,'stage1_v3_pretraining_checks')
    frozen=PROJECT_ROOT/'results/训练前自检_20261128/protected_before.json'
    before=old_round_manifest()
    local_reference=json.loads(frozen.read_text()) if frozen.is_file() else before
    if before:
        assert before==local_reference,'Old-round inputs already differ from their frozen baseline'
    write_json(directory/'protected_before.json',before)
    sys.path.insert(0,str(PROJECT_ROOT/'tests'))
    suite=unittest.defaultTestLoader.discover(str(PROJECT_ROOT/'tests'))
    skip={'test_task_horizon','test_revision_native','test_revision_vector','test_pbrs_native'}
    selected=[t for t in flatten(suite) if not(args.skip_native and t.__class__.__module__ in skip)]
    from stable_baselines3 import SAC
    started=time.perf_counter()
    with (directory/'tests.log').open('w') as log:
        with patch.object(SAC,'learn',side_effect=AssertionError('Training forbidden in v3 self-check')) as learn, \
             patch.object(SAC,'train',side_effect=AssertionError('Gradient updates forbidden in v3 self-check')) as train:
            result=unittest.TextTestRunner(stream=Tee(sys.stdout,log),verbosity=2).run(unittest.TestSuite(selected))
    after=old_round_manifest()
    changed=[k for k in sorted(set(before)|set(after)) if before.get(k)!=after.get(k)]
    report=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),versions=versions(),
        scope='offline fixtures only' if args.skip_native else 'all inherited regression + PBRS fixtures + fixed-action MuJoCo/Subproc contracts',
        tests_run=result.testsRun,skipped=[{'test':t.id(),'reason':r} for t,r in result.skipped],
        failures=[t.id() for t,_ in result.failures],errors=[t.id() for t,_ in result.errors],
        sac_learn_calls=learn.call_count,sac_train_calls=train.call_count,
        training_started=False,policy_performance_evaluation_started=False,blind_seeds_used=[],
        measurements={t.__class__.__name__:t.__class__.measurements for t in selected if hasattr(t.__class__,'measurements')},
        old_round_file_entries=len(before),changed_original_files=changed,
        old_round_protection='full content SHA256 and symlink targets' if before else 'unavailable: old rounds not distributed on this machine',
        seconds_wall=time.perf_counter()-started,test_ids=[t.id() for t in selected])
    report['passed']=result.wasSuccessful() and not changed and learn.call_count==0 and train.call_count==0
    write_json(directory/'report.json',report)
    print('V3_CHECK_DIRECTORY',directory,flush=True)
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':main()
