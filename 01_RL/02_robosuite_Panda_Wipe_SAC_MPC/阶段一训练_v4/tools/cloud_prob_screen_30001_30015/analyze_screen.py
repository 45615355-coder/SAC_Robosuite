"""Offline N=15 per-point statistics and predeclared three-point gates; no policies."""
import argparse,csv,json,statistics,subprocess,sys
from pathlib import Path
from common import *
def csvwrite(path,rows):
 with path.open('w',newline='') as f:
  keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def analyze(inputs,output,allow_synthetic=False):
 protocol_hash=check_protocol();manifest=json.loads((HERE/'models_manifest.json').read_text());expected={e['id']:e for e in manifest['models']};found={};synthetic_flags=set()
 files=sorted({f.resolve() for root in inputs for f in root.rglob('evaluation.json')})
 for f in files:
  report=json.loads(f.read_text());meta=report.get('screen_metadata')
  if not meta:raise ValueError('Not a screen evaluation: '+str(f))
  ident=meta['model_id']
  if ident not in expected or ident in found:raise ValueError('Unexpected/duplicate model slot: '+ident)
  e=expected[ident]
  for k in ['group','point','timesteps','gradient_updates','model_sha256','config_sha256']:
   if meta.get(k)!=e[k]:raise ValueError('Evaluation model metadata mismatch: '+k)
  if meta.get('protocol_sha256')!=protocol_hash:raise ValueError('Evaluation used a different gate/seed protocol')
  if meta.get('runtime_code_digest')!=digest(json.loads((HERE/'runtime_code_manifest.json').read_text())):raise ValueError('Runtime code mismatch')
  synth=meta.get('synthetic')
  if type(synth) is not bool:raise ValueError('Missing provenance flag')
  synthetic_flags.add(synth)
  if synth and not allow_synthetic:raise ValueError('Synthetic data is forbidden unless --allow-synthetic is explicit')
  if not report.get('deterministic') or not report.get('binding_verified'):raise ValueError('Deterministic bound evaluation required')
  if not synth:
   if meta.get('device')!='cuda:0':raise ValueError('CUDA device record missing')
   from run_cloud_screen import check_gl_strings
   check_gl_strings(meta['hardware']['egl_preflight'])
   for ep in report['episodes']:check_gl_strings(ep['screen_safety']['gl'])
  found[ident]=(f,report,point_stats(report['episodes']))
 if set(found)!=set(expected) or len(synthetic_flags)!=1:raise ValueError('Require exactly6 complete reports,90 episodes, one provenance type')
 output.mkdir(parents=True,exist_ok=False);synthetic=next(iter(synthetic_flags));points=[];failures=[];groups={}
 for e in manifest['models']:
  f,report,s=found[e['id']];points.append({'id':e['id'],'group':e['group'],'point':e['point'],'timesteps':e['timesteps'],'gradient_updates':e['gradient_updates'],**s})
  for ep in report['episodes']:
   if not ep['success'] or not safe95(ep):
    c,l,o=safety(ep);failures.append(dict(id=e['id'],seed=ep['seed'],strict_success=ep['success'],safe95=safe95(ep),true_wipe=ep['final_true_wiped_ratio'],longest_stall=ep['max_stagnant_steps'],press_fraction=ep['stationary_press_steps']/ep['task_steps'],tool_valid=ep['tool_valid_fraction'],end_reason=ep['end_reason'],collision=c,joint_limit=l,control_over60=o,force20_peak_N=ep['peak_force_control_debiased_N'],force500_peak_N=ep['peak_force_physics_debiased_N']))
 for g in ['seed100','seed42']:groups[g]=group_gate([next(p for p in points if p['id']==g+'_'+slot[0]) for slot in POINTS])
 data={'synthetic':synthetic,'protocol':PROTOCOL,'protocol_sha256':protocol_hash,'points':points,'groups':groups,'failures':failures,'input_files':{k:str(v[0]) for k,v in found.items()}}
 write_json(output/'analysis.json',data);csvwrite(output/'checkpoint_summary.csv',points);csvwrite(output/'failures.csv',failures or [{'note':'No failed or unsafe episodes'}]);csvwrite(output/'group_gates.csv',[{'group':g,**{k:v for k,v in d.items() if k!='checks'},**d['checks']} for g,d in groups.items()])
 banner='SYNTHETIC SELF-CHECK — NOT MODEL PERFORMANCE' if synthetic else '云端既有诊断场景摸底（非最终盲测）'
 lines=['# v4 六模型 ×15场景摸底评估','',f'**{banner}**','',
 '每个检查点N=15，Wilson95%区间按该点单独计算。两个训练种子下的三个检查点重复使用同一15场景，三点均值只作描述统计，不合并成N=45计算二项置信区间。30001～30015此前参与过诊断，不是未见过的最终验收集；40001～40020未使用。本表不使用不同回报排名。','',
 '|模型|擦拭率 均值±样本SD|中位/最小|SR@100% 命中/15；Wilson95%CI|安全SR@95% 命中/15；Wilson95%CI|', '|---|---|---|---|---|']
 for p in points:
  lines.append(f"|{p['id']}|{p['wipe_mean']:.1%} ±{p['wipe_sd_sample']:.1%}|{p['wipe_median']:.1%}/{p['wipe_min']:.1%}|{p['sr100_hits']}/15 ({p['sr100_rate']:.1%}); [{p['sr100_ci_low']:.1%},{p['sr100_ci_high']:.1%}]|{p['sr95_hits']}/15 ({p['sr95_rate']:.1%}); [{p['sr95_ci_low']:.1%},{p['sr95_ci_high']:.1%}]|")
 lines+=['','安全SR@95%要求最终真值擦拭率≥95%、零碰撞、零限位、控制步去偏超60N占比为0且峰值≤60N。附加的逐步被动安全标志用于防止“同一步成功掩盖碰撞/限位”；不改变原始奖励、终止或成功口径。','',
 '|模型|最长停滞均值/≥100步局数|按压步占比|工具有效率 均值/单局最低|去偏峰值20/500Hz N|碰撞/限位/控制超60N局数|', '|---|---|---|---|---|---|']
 for p in points:lines.append(f"|{p['id']}|{p['stagnation_mean']:.1f}/{p['long_stall_episodes']}|{p['stationary_press_fraction']:.1%}|{p['tool_valid_mean']:.1%}/{p['tool_valid_min']:.1%}|{p['force20_peak_N']:.2f}/{p['force500_peak_N']:.2f}|{p['collision_episodes']}/{p['joint_limit_episodes']}/{p['over60_control_episodes']}|")
 lines+=['','按压步占比为按压总步数/任务总步数；最长停滞与工具有效率均值为15局等权。样本标准差ddof=1。500Hz峰值单列诊断，不额外加到本次事前门禁。','',
 '## 三点稳定性与准入','',
 '事前门禁：每点平均擦拭率≥92%、三点擦拭率极差≤5个百分点；每点严格成功≥10/15且三点成功率均值≥70%；每点安全SR@95%≥12/15；每点零碰撞、控制步超60N为0%、限位≤1/15。没有添加停滞门槛或500Hz安全门槛。','']
 for g,d in groups.items():
  failed=[k for k,v in d['checks'].items() if not v];lines+=[f"- **{g}: {'通过摸底准入门禁' if d['passed'] else '未通过'}**；三点擦拭率均值{d['wipe_three_point_mean']:.1%}，极差{d['wipe_three_point_range']*100:.2f}个百分点；三点严格成功率均值{d['sr100_three_point_mean']:.1%}。失败项：{', '.join(failed) or '无'}。"]
 lines+=['','通过仅表示可提交阶段D盲测申请，不自动运行或提供盲测种子命令；未通过则回看失败清单，不自动训练v5。15局区间较宽；Wilson区间是条件于这些场景结果的名义估计，不能消除既有诊断集与模型选择带来的偏差。','',
 '## 失败原因速览','', '|模型|种子|擦拭率|最长停滞|按压占比|tool_valid|结束原因|安全SR95|', '|---|---:|---:|---:|---:|---:|---|---|']
 for e in failures:lines.append(f"|{e['id']}|{e['seed']}|{e['true_wipe']:.1%}|{e['longest_stall']}|{e['press_fraction']:.1%}|{e['tool_valid']:.1%}|{e['end_reason']}|{e['safe95']}|")
 if not failures:lines.append('|无失败||||||||')
 lines+=['','文件：`checkpoint_summary.csv`、`group_gates.csv`、`failures.csv`、`analysis.json`、`comparison.png`、`per_seed_heatmap.png`。输入评估文件路径及协议均归档在analysis.json中。','']
 (output/'summary.md').write_text('\n'.join(lines));return data

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-synthetic',action='store_true',help='Only for explicitly labelled offline test fixtures');p.add_argument('--plot-python',default=sys.executable,help='Existing interpreter with matplotlib; no installation')
 a=p.parse_args();data=analyze(a.input,a.output,a.allow_synthetic)
 subprocess.run([a.plot_python,str(HERE/'plot_screen.py'),'--analysis',str(a.output/'analysis.json')],check=True)
 print('SUMMARY',a.output/'summary.md','synthetic',data['synthetic'])
if __name__=='__main__':main()
