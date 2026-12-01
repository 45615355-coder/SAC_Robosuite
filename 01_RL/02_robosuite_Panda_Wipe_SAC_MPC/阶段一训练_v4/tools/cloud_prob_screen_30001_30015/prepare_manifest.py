"""Discover exactly6 archived models, inspect ZIP metadata without loading a policy."""
from common import *
def main():
 archive=PROJECT/'results/autodl_20261201';entries=[]
 for group in ['seed100','seed42']:
  for point,filename,steps,updates in POINTS:
   found=[p for p in archive.rglob(filename) if f'v4_nocontact_b500k_s{group[4:]}_' in str(p) and p.parent.name=='models']
   if len(found)!=1:raise ValueError((group,filename,'must resolve uniquely',found))
   p=found[0].resolve();c=Path(str(p)+'.config.json')
   e={'id':group+'_'+point,'group':group,'point':point,'timesteps':steps,'gradient_updates':updates,
    'model_relative_path':str(p.relative_to(PROJECT)),'config_relative_path':str(c.relative_to(PROJECT)),
    'local_absolute_path':str(p),'local_config_absolute_path':str(c),'model_bytes':p.stat().st_size,'config_bytes':c.stat().st_size,'model_sha256':sha(p),'config_sha256':sha(c)}
   verify_entry(e);entries.append(e)
 write_json(HERE/'screen_protocol.json',PROTOCOL)
 write_json(HERE/'models_manifest.json',{'format_version':1,'archive':'results/autodl_20261201','models':entries})
 code={str(p.relative_to(PROJECT)):sha(p) for sub,pattern in [('scripts','*.py'),('configs','*.json')] for p in sorted((PROJECT/sub).glob(pattern))}
 write_json(HERE/'runtime_code_manifest.json',code)
 print('Verified6 ZIPs and6 sidecars without SAC.load or simulation; ZIP bytes',sum(e['model_bytes'] for e in entries))
if __name__=='__main__':main()
