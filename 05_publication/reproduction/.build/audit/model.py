from pathlib import Path
import sys,csv,json,hashlib,os,warnings,zipfile
import pandas as pd,numpy as np,joblib
from rdkit import Chem
from sklearn.linear_model import LinearRegression
D=Path(__file__).resolve().parent;R=Path('D:/Inverteddesign');BACK=Path('D:/Inverteddesign1/finaldata')
sys.path[:0]=[str(R),str(BACK)]
import mr_tadf_bo_pipeline_v24 as v
import stda_overlap as ov
import parse_stda_xtb_important_descriptors as parser
import xtb_descriptors as xt
def run():
 mf=json.loads((R/'results_v24-nir/reproducibility_manifest.json').read_text())
 for item in mf['input_files']+mf['source_files']:
  f=R/Path(item['path']).name
  if not f.exists():f=BACK/f.name
  assert hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256'],f
 df,B,yg,_,_,_,_,ys,dn,_,bi=v.load_data(R/'final_updated_data.xlsx',R/'target5-new1_reordered.xlsx')
 names=list(df['Name']);can=list(df['SMILES']); n=len(names);assert n==526
 X,xc,xi,_=v.load_xtb_train_block(names,R/'xtb_descriptors.csv',return_raw=True)
 S,sc,si,_=v.load_stda_train_block(names,R/'stda_xtb_important_descriptors.csv',return_raw=True)
 h=v.heavy_pos_block(can);hi=v._median_imputer().fit(h)
 oh={};geom={i:hashlib.sha256((R/'validatedxyz'/(i+'.xyz')).read_bytes()).hexdigest() for i in names}
 xt_hash=mf['executables']['xtb']['sha256'];ov_hash=next(x['sha256'] for x in mf['source_files'] if x['path'].endswith('/stda_overlap.py'))
 with zipfile.ZipFile(R/'overlap.zip') as z:
  for entry in z.infolist():
   if len(Path(entry.filename).stem)!=24:continue
   row=json.loads(z.read(entry));man=row.get('_manifest',{});k=man.get('name')
   if k in geom and man.get('geometry_sha256')==geom[k] and man.get('xtb_executable',{}).get('sha256')==xt_hash and man.get('parser',{}).get('sha256')==ov_hash and man.get('geometry_source')=='xyz_dir' and man.get('timeout_s')==1200: oh[k]=row
 print('training overlap SHA matches',len(oh),flush=True);assert len(oh)==526
 o=np.array([[oh[k][c] for c in ov.OVERLAP_COLS] for k in names]);oi=v._median_imputer().fit(o)
 A=np.column_stack([B,X,S,hi.transform(h),oi.transform(o)]);assert A.shape==(526,203)
 # The archived SLURM campaign used the CPU XGBoost backend.
 v._dgpu=lambda:'cpu'
 mods=[]
 for key,y in [('Singlets',ys),('DeltaEST',yg)]:
  finite=np.isfinite(y);mods.append(v.train_ens(A[finite],y[finite],13,key,mt=2,quiet=True))
 linear=[]
 for col,y in [('S1_stda_xtb_eV',ys),('DeltaEST_stda_xtb_eV',yg)]:
  raw=S[:,sc.index(col)];use=np.isfinite(y)&np.isfinite(raw)
  linear.append(LinearRegression().fit(raw[use,None],y[use]))
 joblib.dump((dn,xc,sc,bi,xi,si,hi,oi,mods,linear),D/'surrogates.pkl')
if __name__=='__main__':run()
