"""Compare the working Python imports and electronic tools with the original v24 manifest."""
import hashlib,json,os,shutil,sys
from importlib.metadata import PackageNotFoundError,version
from pathlib import Path
p=Path(__file__).resolve().parent
manifest=p/'original_manifest.json'
if not manifest.exists():manifest=p.parent/'04_campaigns/results_v24-nir/reproducibility_manifest.json'
m=json.loads(manifest.read_text());checks=[]
for k,v in m['runtime']['packages'].items():
 try:r=version(k)
 except PackageNotFoundError:r='unavailable'
 checks.append((k,r,v,r.split('+')[0]==v.split('+')[0]))
for k in ['mordred','padelpy','openpyxl']:
 try:print(k,version(k))
 except PackageNotFoundError:print(k,'unavailable');checks.append((k,'unavailable','installed',False))
home=os.environ.get('XTB4STDAHOME')
for k in ['xtb','xtb4stda','stda']:
 path=shutil.which('xtb') if k=='xtb' else (Path(home)/k if home else None)
 h=hashlib.sha256()
 if path and Path(path).is_file():
  with open(path,'rb') as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  got=h.hexdigest()
 else:got='unavailable'
 ref=m['executables'][k]['sha256'];checks.append((k,got,ref,got==ref))
for name,got,expected,ok in checks:print('OK' if ok else 'DIFFERENT',name,got,'expected',expected)
print('Java:',shutil.which('java') or 'unavailable')
sys.exit(0 if all(x[-1] for x in checks) and shutil.which('java') else 1)
