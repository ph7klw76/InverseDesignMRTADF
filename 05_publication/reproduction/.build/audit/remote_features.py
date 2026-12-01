from pathlib import Path
import concurrent.futures,os,json,csv,hashlib,shutil,subprocess
from rdkit import Chem
from rdkit.Chem import AllChem
from parse_stda_xtb_important_descriptors import parse_one
from xtb_descriptors import parse_xtb,cdft_descriptors,structural_features
from stda_overlap import overlap_from_molden
out=Path(os.environ['AUDIT_RUN']);out.mkdir(exist_ok=True)
items=list(csv.DictReader(Path(__file__).with_name('local_inputs.csv').open()))
home=Path(os.environ['XTB4STDAHOME']);xb=shutil.which('xtb')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(row):
 name=row['name'];p=out/name;p.mkdir(exist_ok=True)
 m=Chem.AddHs(Chem.MolFromSmiles(row['smiles']));par=AllChem.ETKDGv3();par.randomSeed=42
 if AllChem.EmbedMolecule(m,par)!=0:assert AllChem.EmbedMolecule(m,randomSeed=42,useRandomCoords=True)==0
 try:AllChem.MMFFOptimizeMolecule(m,maxIters=500)
 except Exception:pass
 Chem.MolToXYZFile(m,str(p/'seed.xyz'),precision=6)
 def call(args,log):
  with (p/log).open('w') as f:subprocess.run([str(k) for k in args],cwd=p,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
 call([xb,'seed.xyz','--gfn','2','--opt','normal'],'opt.log')
 assert (p/'xtbopt.xyz').exists()
 call([xb,'xtbopt.xyz','--gfn','2','--sp','--chrg','0','--uhf','0','--norestart'],'sp.log')
 x=parse_xtb((p/'sp.log').read_text());x.update(cdft_descriptors(x));x.update(structural_features(str(p/'xtbopt.xyz')));x['gap_recompute']=x['E_LUMO']-x['E_HOMO'];x['E_total_per_atom']=x['E_total_Eh']/x['n_atoms']
 call([xb,'xtbopt.xyz','--molden','--sp'],'molden.log');o=overlap_from_molden(str(p/'molden.input'))
 call([home/'xtb4stda','xtbopt.xyz'],'wfn.log')
 for spin,flags in [('singlet',[]),('triplet',['-t'])]:
  call([home/'stda','-xtb',*flags,'-e','10'],'stda_'+spin+'.out');shutil.copy2(p/'tda.dat',p/('tda_'+spin+'.dat'))
 y=parse_one(name,p)
 rec={'name':name,'xtb':x,'stda':y,'overlap':o,'hashes':{str(k):sha(k) for k in [xb,home/'stda',home/'xtb4stda']}}
 (out/(name+'.json')).write_text(json.dumps(rec,default=float));print(name,y.get('S1_stda_xtb_eV'),y.get('DeltaEST_stda_xtb_eV'),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 fs={pool.submit(run,r):r for r in items}
 for f in concurrent.futures.as_completed(fs):
  try:f.result()
  except Exception as exc:print('FAIL',fs[f]['name'],repr(exc),flush=True);raise
