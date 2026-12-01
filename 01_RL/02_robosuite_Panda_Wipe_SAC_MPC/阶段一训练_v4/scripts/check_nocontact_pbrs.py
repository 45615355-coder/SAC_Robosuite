"""Stage-one v4 pretraining checks. Training methods are blocked throughout."""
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

ALLOWED_V3_DOCS={f'阶段一训练_v3/{p}' for p in ['README.md','文件说明.md','使用说明.md','scripts/文件说明.md',
 'trouble/阶段一_v3_训练后问题分析.md','trouble/阶段一_v3_后续分析与调整计划.md','trouble/evidence_summary.json']}


def old_round_manifest():
    root=PROJECT_ROOT.parent;entries={}
    for version in ['阶段一训练_v1','阶段一训练_v2','阶段一训练_v3']:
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
    parser.add_argument('--skip-native',action='store_true',help='Only fixtures; does not certify MuJoCo/4-worker contracts')
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'],default='egl')
    parser.add_argument('--require-cuda',action='store_true',help='Cloud acceptance only: fail if CUDA is unavailable')
    parser.add_argument('--require-nvidia-egl',action='store_true',help='Cloud full check: require NVIDIA renderer on every v4 worker')
    parser.add_argument('--output',type=Path,help='New report directory; refuses overwrite')
    args=parser.parse_args();configure_backend(args.render_backend)
    if args.require_nvidia_egl and (args.skip_native or args.render_backend!='egl'):
        parser.error('--require-nvidia-egl requires full native checks and EGL')
    directory=new_run_directory(args.output,'stage1_v4_pretraining_checks')
    before=old_round_manifest();write_json(directory/'protected_before.json',before)
    frozen=PROJECT_ROOT/'results/历史文件保护_实施前_20261129.json'
    implementation_before=json.loads(frozen.read_text()) if frozen.is_file() else before
    # A v4-only server upload may include the local report baseline but none of
    # its historical inputs. Report that protection as unavailable, rather than
    # misclassifying the intentionally unshipped old rounds as deleted files.
    if not before:
        implementation_before = before
    changes=[k for k in sorted(set(implementation_before)|set(before)) if implementation_before.get(k)!=before.get(k)]
    forbidden=[k for k in changes if k not in ALLOWED_V3_DOCS]
    if forbidden:raise RuntimeError(f'Unauthorized changes in historical rounds: {forbidden}')
    sys.path.insert(0,str(PROJECT_ROOT/'tests'))
    suite=unittest.defaultTestLoader.discover(str(PROJECT_ROOT/'tests'))
    native={'test_task_horizon','test_revision_native','test_revision_vector','test_pbrs_native','test_nocontact_native'}
    selected=[t for t in flatten(suite) if not(args.skip_native and t.__class__.__module__ in native)]
    from stable_baselines3 import SAC
    started=time.perf_counter()
    with (directory/'tests.log').open('w') as log:
        with patch.object(SAC,'learn',side_effect=AssertionError('Training forbidden in v4 checks')) as learn, \
             patch.object(SAC,'train',side_effect=AssertionError('Updates forbidden in v4 checks')) as train:
            result=unittest.TextTestRunner(stream=Tee(sys.stdout,log),verbosity=2).run(unittest.TestSuite(selected))
    after=old_round_manifest();during=[k for k in sorted(set(before)|set(after)) if before.get(k)!=after.get(k)]
    measurements={}
    for t in selected:
        cls=t.__class__
        fields={name:getattr(cls,name) for name in dir(cls) if name=='measurements' or name.endswith('_measurements')}
        if fields:measurements[cls.__name__]=fields
    platform=versions()
    renderers=measurements.get('NoContactVectorTests',{}).get('measurements',{}).get('renderers',[])
    platform_ok=(not args.require_cuda or platform['cuda_available']) and (not args.require_nvidia_egl or len(renderers)==4 and all('NVIDIA' in s for s in renderers))
    report=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),versions=platform,
        scope='fixtures only' if args.skip_native else 'inherited regressions + no-contact rewards + native 500-step parity + 4-worker bootstrap',
        tests_run=result.testsRun,failures=[t.id() for t,_ in result.failures],errors=[t.id() for t,_ in result.errors],
        skipped=[{'test':t.id(),'reason':r} for t,r in result.skipped],
        sac_learn_calls=learn.call_count,sac_train_calls=train.call_count,training_started=False,policy_performance_evaluation_started=False,
        blind_seeds_used=[],measurements=measurements,seconds_wall=time.perf_counter()-started,test_ids=[t.id() for t in selected],
        old_round_file_entries=len(before),authorized_document_changes=changes,unexpected_historical_changes=forbidden,
        historical_changes_during_checks=during,
        historical_protection='SHA256 and symlink targets; explicit user-authorized v3 document exceptions' if before else 'Unavailable: historical rounds not distributed; frozen legacy code fixtures remain checked',
        platform_requirements_passed=platform_ok,require_cuda=args.require_cuda,require_nvidia_egl=args.require_nvidia_egl)
    report['passed']=result.wasSuccessful() and not during and not forbidden and learn.call_count==train.call_count==0 and platform_ok
    write_json(directory/'report.json',report)
    print('V4_CHECK_DIRECTORY',directory,flush=True)
    raise SystemExit(0 if report['passed'] else 1)

if __name__=='__main__':main()
