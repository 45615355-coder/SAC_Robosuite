"""Static scientific charts from screen JSON only; no training/runtime imports."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,required=True);a=p.parse_args();d=json.loads(a.analysis.read_text());out=a.analysis.parent;rows=d['points'];x=list(range(6));labels=[r['id'].replace('_','\n',1) for r in rows]
 title='SYNTHETIC SELF-CHECK — NOT PERFORMANCE' if d['synthetic'] else 'v4 probability screen |15 scenarios per checkpoint; repeated across points'
 fig,ax=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
 ax[0,0].bar(x,[r['wipe_mean']*100 for r in rows],yerr=[r['wipe_sd_sample']*100 for r in rows],capsize=4);ax[0,0].axhline(92,color='red',ls='--');ax[0,0].set_title('Mean true wipe +/- sample SD (not CI)');ax[0,0].set_ylabel('%')
 for key,color,offset,label in [('sr100','tab:blue',-.12,'Strict SR100'),('sr95','tab:orange',.12,'Safe SR95')]:
  y=[r[key+'_rate']*100 for r in rows];err=[[100*(r[key+'_rate']-r[key+'_ci_low']) for r in rows],[100*(r[key+'_ci_high']-r[key+'_rate']) for r in rows]]
  ax[0,1].errorbar([v+offset for v in x],y,yerr=err,fmt='o',color=color,capsize=4,label=label)
 ax[0,1].set_ylim(-2,102);ax[0,1].legend();ax[0,1].set_title('Per-point Wilson95%CI; each N=15')
 ax[1,0].bar(x,[r['stagnation_mean'] for r in rows]);ax[1,0].axhline(100,color='grey',ls=':');ax[1,0].set_title('Mean longest stagnation (task steps)')
 ax[1,1].plot(x,[r['force20_peak_N'] for r in rows],'o-',label='20Hz debiased');ax[1,1].plot(x,[r['force500_peak_N'] for r in rows],'s--',label='500Hz debiased');ax[1,1].axhline(60,color='red',ls='--');ax[1,1].set_ylabel('N');ax[1,1].legend();ax[1,1].set_title('Force maxima;500Hz is diagnostic, not an added gate')
 for axis in ax.flat:axis.set_xticks(x);axis.set_xticklabels(labels,fontsize=8);axis.grid(axis='y',alpha=.2)
 fig.suptitle(title);fig.savefig(out/'comparison.png',dpi=170);fig.savefig(out/'comparison.pdf');plt.close(fig)
 allreports={}
 for ident,file in d['input_files'].items():allreports[ident]=json.loads(Path(file).read_text())['episodes']
 fig,axs=plt.subplots(3,1,figsize=(16,9),constrained_layout=True)
 for axis,key,label in zip(axs,['final_true_wiped_ratio','max_stagnant_steps','tool_valid_fraction'],['True wipe','Longest stagnation','Tool valid']):
  values=[[e[key] for e in allreports[r['id']]] for r in rows];im=axis.imshow(values,aspect='auto',vmin=0,vmax=500 if key=='max_stagnant_steps' else 1,cmap='viridis');axis.set_yticks(x);axis.set_yticklabels([r['id'] for r in rows],fontsize=8);axis.set_xticks(range(15));axis.set_xticklabels(range(30001,30016));axis.set_title(label);fig.colorbar(im,ax=axis)
 fig.suptitle(title);fig.savefig(out/'per_seed_heatmap.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
