"""Run native Wipe environment/perception diagnostics. Never creates or trains SAC."""
import argparse
import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path
import platform
import time
import unittest

import cv2
import numpy as np
import robosuite
import mujoco
from PIL import Image, ImageDraw

from env_factory import DEFAULT_CONFIG, PROJECT_ROOT, make_env, read_config
from observations import assemble_observation
from perception import diagnostic_panel


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def pixels(env,points):
    """Evaluation ONLY: project model truth to audit field of view and RGB localization."""
    raw=env.adapter.raw;camera=env.adapter.camera
    cid=raw.sim.model.camera_name2id(camera['name'])
    R=raw.sim.data.cam_xmat[cid].reshape(3,3)
    p=(np.asarray(points)-raw.sim.data.cam_xpos[cid])@R
    f=.5*camera['height']/np.tan(np.deg2rad(camera['fovy_degrees']/2))
    return np.column_stack([camera['width']/2-f*p[:,0]/p[:,2],camera['height']/2+f*p[:,1]/p[:,2]])


def coverage_audit(env):
    raw=env.adapter.raw
    positions=np.array([raw.sim.data.body_xpos[raw.sim.model.body_name2id(m.root_body)] for m in raw.model.mujoco_arena.markers])
    uv=pixels(env,positions);h,w=env.osc.initial_rgb.shape[:2]
    inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    seen=[];inside_roi=[]
    roi=env.vision._roi((h,w))
    for x,y in np.rint(uv).astype(int):
        inside_roi.append(bool(0<=x<w and 0<=y<h and roi[y,x]))
        seen.append(bool(env.initial_vision.dirt[max(0,y-1):min(h,y+2),max(0,x-1):min(w,x+2)].any()) if 0<=x<w and 0<=y<h else False)
    table=np.array([[x,y,.9] for x in [-.1,.4] for y in [-.4,.4]])
    table_uv=pixels(env,table)
    return {'marker_centers_in_image':int(inside.sum()),'marker_centers_in_roi':sum(inside_roi),
        'initial_marker_centers_rgb_detected':sum(seen),'marker_count':len(positions),
        'table_corners_in_image':int(((table_uv[:,0]>=0)&(table_uv[:,0]<w)&(table_uv[:,1]>=0)&(table_uv[:,1]<h)).sum()),
        'initial_dirt_pixels':env.vision.initial_pixels}


def panel(env,label,initial=False):
    rgb=env.osc.initial_rgb if initial else env.render()
    result=env.initial_vision if initial else env.last_vision
    image=Image.fromarray(diagnostic_panel(rgb,result))
    tile=Image.new('RGB',(image.width,image.height+25),'white')
    tile.paste(image,(0,25));ImageDraw.Draw(tile).text((5,6),label+' | RGB / classes / remembered dirt / known pixels',fill='black')
    return tile


def stack_panels(images,path):
    canvas=Image.new('RGB',(max(i.width for i in images),sum(i.height for i in images)),'white')
    y=0
    for im in images:canvas.paste(im,(0,y));y+=im.height
    canvas.save(path)


def tool_error(env):
    if not env.last_vision.tool_valid:return None
    raw=env.adapter.raw
    gid=raw.sim.model.geom_name2id('gripper0_right_wiping_surface_vis')
    center=pixels(env,[raw.sim.data.geom_xpos[gid]])[0]
    return float(np.linalg.norm(center-env.last_vision.tool_center_xy))


def fixture_end_checks(config):
    """Native termination integration with explicit artificial state fixtures; not learned successes."""
    checks={}
    short=copy.deepcopy(config);short['task_horizon']=3
    env=make_env(short)
    try:
        env.reset(seed=777)
        flags=[]
        for _ in range(3):
            _,_,term,trunc,info=env.step(np.zeros(3));flags.append([term,trunc,info['termination_reason']])
        checks['horizon']={'flags':flags,'passed':flags==[[False,False,'running'],[False,False,'running'],[False,True,'horizon']]}
        env.reset(seed=777)
        env.adapter.raw.wiped_markers=list(env.adapter.raw.model.mujoco_arena.markers)
        _,_,term,trunc,info=env.step(np.zeros(3))
        checks['success_state_fixture']={'terminated':term,'truncated':trunc,'reason':info['termination_reason'],
            'passed':term and not trunc and info['termination_reason']=='success'}
        env.reset(seed=777)
        raw=env.adapter.raw;robot=raw.robots[0];j=robot._ref_joint_pos_indexes[-1]
        raw.sim.data.qpos[j]=raw.sim.model.jnt_range[robot._ref_joint_indexes[-1],1]-.002
        raw.sim.data.qvel[:]=0;raw.sim.forward()
        _,_,term,trunc,info=env.step(np.zeros(3))
        checks['joint_limit_state_fixture']={'terminated':term,'truncated':trunc,'reason':info['termination_reason'],
            'passed':term and not trunc and info['termination_reason']=='joint_limit'}
        env.reset(seed=777)
        raw=env.adapter.raw;gid=raw.sim.model.geom_name2id('table_collision')
        # Artificial contact fixture only: relocate the unchanged collision box to link5.
        target=raw.sim.model.geom_name2id('robot0_link5_collision')
        body=int(raw.sim.model.geom_bodyid[gid])
        raw.sim.model.geom_sameframe[gid]=0
        raw.sim.model.geom_pos[gid]=raw.sim.data.body_xmat[body].reshape(3,3).T @ (
            raw.sim.data.geom_xpos[target]-raw.sim.data.body_xpos[body])
        raw.sim.forward()
        _,_,term,trunc,info=env.step(np.zeros(3))
        checks['collision_geometry_fixture']={'terminated':term,'truncated':trunc,'reason':info['termination_reason'],
            'passed':term and not trunc and info['termination_reason']=='collision'}
    finally:env.close()
    return checks


def inspect_seed(config,seed,steps,out):
    env=make_env(config)
    observations=[];records=[];saved=[]
    try:
        observation,info=env.reset(seed=seed)
        initialization=info['initialization'];coverage=coverage_audit(env)
        initial_hash=hashlib.sha256(env.osc.initial_rgb.tobytes()).hexdigest()
        saved=[panel(env,f'seed {seed}: suspended initialization',True),panel(env,f'seed {seed}: ready')]
        # Counterfactual raw-key poisoning at fixed RGB/proprio/force (no state or reward alteration).
        raw_obs=env.adapter.raw._get_observations()
        force=env.adapter.raw.robots[0].ee_force['right']-env.adapter.force_bias
        before=assemble_observation(raw_obs,np.zeros(3),force,env.osc.joint_limits,env.last_vision,config['_observation'])
        poison=dict(raw_obs, wipe_centroid=np.full(3,np.nan),proportion_wiped=np.nan,
                    **{'object-state':np.full(8,np.nan),'marker0_pos':np.full(3,np.nan)})
        after=assemble_observation(poison,np.zeros(3),force,env.osc.joint_limits,env.last_vision,config['_observation'])
        isolation=bool(np.array_equal(before,after) and not env.adapter.raw.use_object_obs)
        waypoints=[ [.15,0,.896], [.02,-.18,.896], [.02,.18,.896], [.14,.18,.896],
                    [.14,-.18,.896], [.26,-.18,.896], [.26,.18,.896], [.15,0,.925] ]
        waypoint=0;seen_occlusion=False;seen_clear=False;errors=[];worst_error=0.
        for step in range(steps):
            position=env.osc.pose()[0]
            target=np.array(waypoints[waypoint])
            height_reached = position[2]<.902 if target[2]<.9 else abs(target[2]-position[2])<.002
            if np.linalg.norm(target[:2]-position[:2])<.008 and height_reached and waypoint<len(waypoints)-1:
                waypoint+=1;target=np.array(waypoints[waypoint])
            action=np.clip((target-position)/env.osc.translation_scale,-1,1)
            observation,reward,term,trunc,details=env.step(action)
            assert env.observation_space.contains(observation)
            observations.append(observation.copy());records.append(details)
            error=tool_error(env)
            details['tool_rgb_error_pixels_eval_only']=error
            if error is not None:
                errors.append(error)
                if error>max(worst_error,10):
                    panel(env,f'seed {seed}: RGB localization error {error:.1f}px, step {step+1}').save(out/f'seed_{seed}_tool_error.png')
                    worst_error=error
            v=env.last_vision
            if not seen_occlusion and v.retained_occluded_pixels>0:
                saved.append(panel(env,f'seed {seed}: remembered dirt under occlusion, step {step+1}'));seen_occlusion=True
            if not seen_clear and v.cleared_pixels>0 and details['truth_wiped_ratio']>0:
                saved.append(panel(env,f'seed {seed}: revealed table clears memory, step {step+1}'));seen_clear=True
            if term or trunc:break
            if (step+1)%100==0:
                print('SCRIPT',seed,step+1,'waypoint',waypoint,'wiped',round(details['truth_wiped_ratio'],3),flush=True)
        saved.append(panel(env,f'seed {seed}: final, {len(records)} steps'))
        stack_panels(saved,out/f'seed_{seed}_vision.png')
        np.savez_compressed(out/f'seed_{seed}_observations.npz',observations=np.array(observations))
        write_json(out/f'seed_{seed}_steps.json',records)
        obs=np.asarray(observations)
        summary={'seed':seed,'initialization':initialization,'coverage':coverage,'initial_rgb_sha256':initial_hash,
            'policy_truth_isolation':isolation,'steps':len(records),'total_reward':records[-1]['cumulative_return'],
            'true_final_wiped_ratio':records[-1]['truth_wiped_ratio'],'vision_final_remaining_ratio':records[-1]['vision_remaining_ratio'],
            'tool_valid_fraction':float(np.mean([r['vision_tool_valid'] for r in records])),
            'tool_rgb_position_error_pixels':{'median':float(np.median(errors)) if errors else None,'max':max(errors) if errors else None},
            'occluded_memory_observed':seen_occlusion,'revealed_clear_observed':seen_clear,
            'maximum_orientation_error_rad':max(r['orientation_error_rad'] for r in records),
            'maximum_abs_commanded_delta_m':np.abs([r['commanded_delta_m'] for r in records]).max(axis=0).tolist(),
            'maximum_abs_executed_delta_m':np.abs([r['executed_delta_m'] for r in records]).max(axis=0).tolist(),
            'mean_translation_tracking_error_m':float(np.mean([r['translation_tracking_error_m'] for r in records])),
            'max_confirmed_clear_pixels_per_frame':max(r['vision_cleared_pixels'] for r in records),
            'max_retained_occluded_pixels_per_frame':max(r['vision_retained_occluded_pixels'] for r in records),
            'maximum_force_control_raw_N':max(r['force_control_norm_raw_N'] for r in records),
            'maximum_force_control_debiased_N':max(r['force_control_norm_debiased_N'] for r in records),
            'maximum_force_physics_raw_N':max(r['force_physics_peak_raw_N'] for r in records if r['force_physics_peak_raw_N'] is not None) if config['diagnostics']['physics_force_samples'] else None,
            'maximum_force_physics_debiased_N':max(r['force_physics_peak_debiased_N'] for r in records if r['force_physics_peak_debiased_N'] is not None) if config['diagnostics']['physics_force_samples'] else None,
            'physics_samples_per_control_step':sorted(set(r['force_physics_sample_count'] for r in records)),
            'force_over_30N_fraction_debiased':float(np.mean([r['force_control_norm_debiased_N']>30 for r in records])),
            'force_over_60N_fraction_debiased':float(np.mean([r['force_control_norm_debiased_N']>60 for r in records])),
            'mean_contact_force_debiased_N':float(np.mean([r['force_control_norm_debiased_N'] for r in records if r['force_contact_debiased']])) if any(r['force_contact_debiased'] for r in records) else None,
            'observation_min':obs.min(axis=0).tolist(),'observation_max':obs.max(axis=0).tolist(),
            'final_terminated':term,'final_truncated':trunc,'final_reason':records[-1]['termination_reason']}
        print(json.dumps({k:summary[k] for k in ['seed','steps','coverage','tool_valid_fraction','tool_rgb_position_error_pixels','true_final_wiped_ratio','maximum_orientation_error_rad']},ensure_ascii=False),flush=True)
        return summary
    finally:env.close()


def benchmark(config,steps):
    env=make_env(config)
    try:
        env.reset(seed=9001)
        for _ in range(10):env.step(np.zeros(3))
        records=[];start=time.perf_counter()
        for _ in range(steps):
            _,_,term,trunc,info=env.step(np.zeros(3));records.append(info)
            if term or trunc:break
        seconds=time.perf_counter()-start
        try:
            from OpenGL.GL import GL_RENDERER,GL_VENDOR,glGetString
            renderer=glGetString(GL_RENDERER).decode();vendor=glGetString(GL_VENDOR).decode()
        except Exception:renderer=vendor='unavailable'
        return {'steps':len(records),'seconds':seconds,'full_environment_fps':len(records)/seconds,
            'seconds_native_step':sum(r['seconds_native_step'] for r in records),
            'seconds_render':sum(r['seconds_render'] for r in records),
            'seconds_perception':sum(r['seconds_perception'] for r in records),
            'resolution':[config['_camera']['width'],config['_camera']['height']],
            'physics_force_sampling':config['diagnostics']['physics_force_samples'],
            'opengl_renderer':renderer,'opengl_vendor':vendor,
            'includes':'single-env CPU physics, native reward, RGB render/readback, perception, wrappers, logging-field construction; no file I/O, reset or network update'}
    finally:env.close()


def reproducibility(config):
    env=make_env(config)
    try:
        obs1,i1=env.reset(seed=4242);rgb1=env.osc.initial_rgb.copy()
        for _ in range(3):env.step([.1,0,0])
        obs2,i2=env.reset(seed=4242);rgb2=env.osc.initial_rgb.copy()
        env.reset();rgb3=env.osc.initial_rgb.copy()
        return {'same_seed_observation_max_difference':float(np.max(np.abs(obs1-obs2))),
            'same_seed_initial_rgb_equal':bool(np.array_equal(rgb1,rgb2)),
            'unseeded_reset_advances_scene_rng':not bool(np.array_equal(rgb2,rgb3)),
            'same_seed_initialization_steps_equal':i1['initialization']['steps_by_stage']==i2['initialization']['steps_by_stage']}
    finally:env.close()


def observer_equivalence(config):
    trajectories=[]
    for enabled in [True,False]:
        trial=copy.deepcopy(config);trial['diagnostics']['physics_force_samples']=enabled
        env=make_env(trial)
        try:
            env.reset(seed=2026)
            trajectory=[]
            for k in range(45):
                action=[0,0,-1] if k<30 else [.15,0,-.3]
                obs,_,term,trunc,_=env.step(action)
                trajectory.append(np.r_[env.adapter.raw.sim.data.qpos.copy(),obs])
                if term or trunc:break
            trajectories.append(np.array(trajectory))
        finally:env.close()
    difference=float(np.max(np.abs(trajectories[0]-trajectories[1])))
    return {'same_seed_steps':len(trajectories[0]),'max_qpos_or_observation_difference':difference,'passed':difference<1e-9}


def source_hashes():
    paths=list((PROJECT_ROOT/'scripts').glob('*.py'))+list((PROJECT_ROOT/'configs').glob('*.json'))
    return {str(p.relative_to(PROJECT_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def library_hashes():
    root=Path(robosuite.__file__).parent
    paths=['environments/base.py','environments/manipulation/wipe.py','wrappers/gym_wrapper.py',
           'utils/binding_utils.py','controllers/parts/arm/osc.py','models/assets/grippers/wiping_gripper.xml']
    return {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    parser.add_argument('--script-steps',type=int,default=650)
    parser.add_argument('--benchmark-steps',type=int,default=200)
    parser.add_argument('--resolution',type=int,choices=[128,256],default=None)
    parser.add_argument('--no-physics-force',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.script_steps<1 or args.benchmark_steps<1:parser.error('step counts must be positive')
    config=read_config(args.config)
    if args.resolution:config['_camera']['width']=config['_camera']['height']=args.resolution
    if args.no_physics_force:config['diagnostics']['physics_force_samples']=False
    out=args.output or PROJECT_ROOT/'results'/('selfcheck_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'config.json',config)
    report={'scope':'Stage-one scripted environment/perception checks; no SAC or MPC training',
        'versions':{'python':platform.python_version(),'robosuite':robosuite.__version__,'mujoco':mujoco.__version__,'opencv':cv2.__version__},
        'terminal_fixtures_are_artificial':True,'source_sha256':source_hashes(),
        'library_source_sha256':library_hashes(),'seed_results':[]}
    suite=unittest.defaultTestLoader.discover(str(PROJECT_ROOT/'tests'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report['unit_tests']={'run':result.testsRun,'passed':result.wasSuccessful()}
    if not result.wasSuccessful():raise SystemExit('Behavioral contract tests failed')
    for seed in args.seeds:
        report['seed_results'].append(inspect_seed(config,seed,args.script_steps,out))
        write_json(out/'report.json',report)
    report['reproducibility']=reproducibility(config)
    report['termination_checks']=fixture_end_checks(config)
    report['force_observer_equivalence']=observer_equivalence(config)
    report['benchmark']=benchmark(config,args.benchmark_steps)
    report['third_party_sources_unchanged']=report['library_source_sha256']==library_hashes()
    report['all_checks_passed']=bool(
        report['third_party_sources_unchanged'] and all(s['policy_truth_isolation'] and s['coverage']['marker_centers_in_image']==s['coverage']['marker_count']
            and s['coverage']['marker_centers_in_roi']==s['coverage']['marker_count']
            and s['coverage']['initial_marker_centers_rgb_detected']==s['coverage']['marker_count']
            and s['tool_valid_fraction']>.95 and s['maximum_orientation_error_rad']<.05
            and s['tool_rgb_position_error_pixels']['median']<5*config['_camera']['height']/256
            and s['tool_rgb_position_error_pixels']['max']<10*config['_camera']['height']/256
            and .02<s['initialization']['ready_clearance_m']<.03 for s in report['seed_results'])
        and report['reproducibility']['same_seed_initial_rgb_equal']
        and report['reproducibility']['unseeded_reset_advances_scene_rng']
        and report['reproducibility']['same_seed_observation_max_difference']<1e-6
        and report['force_observer_equivalence']['passed']
        and all(c['passed'] for c in report['termination_checks'].values())
        and any(s['occluded_memory_observed'] for s in report['seed_results'])
        and any(s['revealed_clear_observed'] for s in report['seed_results']))
    write_json(out/'report.json',report)
    print('REPORT',out/'report.json',flush=True)
    print('ALL_CHECKS_PASSED',report['all_checks_passed'],'FPS',report['benchmark']['full_environment_fps'],flush=True)
    if not report['all_checks_passed']:raise SystemExit(1)


if __name__=='__main__':main()
