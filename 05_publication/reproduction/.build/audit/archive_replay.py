from model import *
import sqlite3
dn,xc,sc,bi,xi,si,hi,oi,mods,linear=joblib.load(D/'surrogates.pkl')
series=R/'results_v24-nir';data=pd.read_csv(series/'all_scored.csv').set_index('smiles')
sel=set(data.index); manifest=json.loads((series/'reproducibility_manifest.json').read_text());xhash=manifest['executables']['xtb']['sha256']
def collect(items,kind):
 ret={}
 for item,fetch in items:
  if len(item.stem)!=24:continue
  row=json.loads(fetch());m=row.get('_manifest',{});s=m.get('canonical_smiles')
  if s not in sel or s in ret or not (m.get('geometry_generation') or {}).get('candidate_xtb_opt'):continue
  if kind=='stda' and (m.get('timeout_s')!=1200 or m.get('ewin_eV')!=10 or m['stda_executable']['sha256']!=manifest['executables']['stda']['sha256']):continue
  if kind in ('xtb','overlap') and m.get('xtb_executable',{}).get('sha256')!=xhash:continue
  if kind=='overlap' and m.get('name') is not None:continue
  ret[s]=row
  if len(ret)==len(sel):break
 return ret
def zipped(p,k):
 with zipfile.ZipFile(p) as z:return collect(((Path(i.filename),lambda i=i:z.read(i)) for i in sorted(z.infolist(),key=lambda i:i.date_time,reverse=True)),k)
s=zipped(R/'stda_out.zip','stda');o=zipped(R/'overlap.zip','overlap')
sel=set(s)&set(o)&sel
x=collect(((p,p.read_bytes) for p in sorted((R/'xtb_out/xtb_cache_cand').glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True)),'xtb')
sm=sorted(set(x)&sel);print('matched checks',len(sm),flush=True)
db=sqlite3.connect((series/'external_descriptor_checkpoint.db').as_uri()+'?mode=ro',uri=True)
ext=pd.read_csv(series/'candidate_external_descriptors.csv');lut=dict(db.execute('select name,smiles from molecules'));ext['__canon_smiles__']=ext.Name.map(lut).map(v._canon_smiles_or_none);base,stats=v.align_external_descriptors(ext,sm,dn);assert stats['n_matched']==len(sm)
def ar(blob,cols):return np.array([[blob[k].get(c,np.nan) for c in cols] for k in sm],dtype=float)
A=np.column_stack([bi.transform(base),xi.transform(ar(x,xc)),si.transform(ar(s,sc)),hi.transform(v.heavy_pos_block(sm)),oi.transform(ar(o,ov.OVERLAP_COLS))])
rr=pd.DataFrame(index=sm);rr.index.name='smiles'
for (models,scale),key in zip(mods,['Singlets','DeltaEST']):
 rr[key]=v.pred_unc(models,scale,A)[0];rr['archived_'+key]=data.loc[sm,'pred_'+key]
 diff=np.abs(rr[key]-rr['archived_'+key]);print(key,'median/MAE/max:',diff.median(),diff.mean(),diff.max(),flush=True)
rr.to_csv(D/'archive_replay.csv')
