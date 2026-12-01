"""Check the frozen campaign inputs and run its recorded argument list in a fresh design workspace."""
from pathlib import Path
import hashlib,os,json,sys,shutil
from subprocess import run
R=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def check(path,ref):
 if sha(path)!=ref:raise SystemExit('Hash mismatch: '+str(path))
def main():
 if len(sys.argv)>2 or (len(sys.argv)==2 and sys.argv[1]!='--check-only'):raise SystemExit('Usage: python run_archived.py [--check-only]')
 m=json.loads((R/'original_manifest.json').read_text());u=m['unit_contracts']['target']
 for rec in m['source_files']+m['input_files']+[u]:check(R/Path(rec['path']).name,rec['sha256'])
 cmd=list(m['argv']);assert cmd[0].endswith('mr_tadf_bo_pipeline_v24.py')
 cmd[0]=str(R/'mr_tadf_bo_pipeline_v24.py')
 missing=[]
 for k,r in m['training_descriptor_provenance'].items():
  n=Path(r['manifest_path']).name;csvpath=R/n.removesuffix('.manifest.json')
  check(csvpath,r['csv_sha256'])
  if not (R/n).exists():missing.append(n)
 if missing:
  print('Original per-source sidecars unavailable:',', '.join(missing),flush=True)
  print('Using the v24 compatibility option for these frozen CSVs after checking both hashes against the original verified run manifest.',flush=True)
  cmd.append('--allow_unverified_descriptor_csv')
 if len(sys.argv)==2:
  print('Original input, module and unit-contract hashes verified. No calculation started.');return
 if (R/'results_v24-nir').exists():raise SystemExit('results_v24-nir already exists. Prepare a fresh design workspace.')
 e=os.environ.copy()
 if not e.get('XTB4STDAHOME'):raise SystemExit('Set XTB4STDAHOME to the folder containing xtb4stda, stda and their parameters.')
 home=Path(e['XTB4STDAHOME']);xb=shutil.which('xtb')
 if not xb:raise SystemExit('xtb must be on PATH.')
 for name,p in [('xtb',xb),('xtb4stda',home/'xtb4stda'),('stda',home/'stda')]:check(p,m['executables'][name]['sha256'])
 for key,p in [('--xtb4stda_bin',home/'xtb4stda'),('--stda_bin',home/'stda')]:cmd[cmd.index(key)+1]=str(p)
 run([sys.executable,*cmd],cwd=R,env=e,check=True)
if __name__=='__main__':main()
