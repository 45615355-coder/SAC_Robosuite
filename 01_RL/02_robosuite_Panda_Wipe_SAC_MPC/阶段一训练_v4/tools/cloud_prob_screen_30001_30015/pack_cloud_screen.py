"""Whitelist-only portable package: runtime/config/tools and exactly6 bound models."""
import argparse,io,json,tarfile
from datetime import datetime
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'packages'/('wipe_v4_prob_screen_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.tar.gz'));a=p.parse_args();target=a.output.resolve()
 if not target.is_relative_to(HERE):raise ValueError('New package must remain inside this tool directory')
 if target.exists():raise FileExistsError(target)
 m=load_manifest();verify_code();paths=set()
 paths.update(p for p in (PROJECT/'scripts').glob('*.py'));paths.update(p for p in (PROJECT/'configs').glob('*.json'))
 guide=PROJECT/'scripts/文件说明.md'
 if guide.exists():paths.add(guide)
 for pattern in ['*.py','*.md','*.sh','*.json']:
  for f in HERE.glob(pattern):
   if f.name not in ['protected_before.json','protected_after.json','packaging_list.json']:paths.add(f)
 for e in m['models']:
  paths.add(contained(PROJECT,e['model_relative_path']));paths.add(contained(PROJECT,e['config_relative_path']))
 prefix=PROJECT.name;entries=[{'archive_path':prefix+'/'+str(f.relative_to(PROJECT)),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(paths)]
 listing={'format_version':1,'uncompressed_bytes':sum(e['bytes'] for e in entries),'models':6,'bound_configs':6,'files':entries,'excluded':'All other results, replay buffers, old logs, environments, caches, selfcheck outputs, archives; package manifest does not hash itself'}
 write_json(HERE/'packaging_list.json',listing)
 payload=json.dumps(listing,ensure_ascii=False,indent=2).encode();target.parent.mkdir(parents=True,exist_ok=True)
 # Exclusive file creation prevents overwriting an existing archive.
 with target.open('xb') as sink:
  with tarfile.open(fileobj=sink,mode='w:gz') as tar:
   for f,entry in zip(sorted(paths),entries):tar.add(f,arcname=entry['archive_path'],recursive=False)
   info=tarfile.TarInfo(prefix+'/tools/'+HERE.name+'/packaging_list.json');info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
 print(json.dumps({'package':str(target),'compressed_bytes':target.stat().st_size,'uncompressed_bytes':listing['uncompressed_bytes'],'files':len(entries)+1,'sha256':sha(target)},ensure_ascii=False))
if __name__=='__main__':main()
