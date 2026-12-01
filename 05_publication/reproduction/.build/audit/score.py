from model import *
def main():
 dn,xc,sc,bi,xi,si,hi,oi,mods,linear=joblib.load(D/'surrogates.pkl')
 ext=v.load_external_descriptor_table(str(D/'base2.csv')); rows=[]
 ids=pd.read_csv(D/'local_inputs.csv').set_index('name').smiles
 assert set(ext.Name)==set(ids.index) and ext.Name.is_unique
 ext['__canon_smiles__']=ext.Name.map(ids).map(v._canon_smiles_or_none)
 alternate=os.environ.get('MR_BNS_REFERENCE')=='1'
 for entry in csv.DictReader((D/'local_inputs.csv').open()):
  k=entry['name'];sm=entry['smiles']; path=D/(k+'_cluster.json')
  if alternate and k!='BNS':continue
  if k=='BNS':
   if alternate:path=D/'BNS_reference_cluster.json'
   else:
    assert path.exists()
    (D/'bns_mode.txt').write_text('standard')
  if not path.exists():continue
  rec=json.loads(path.read_text()); raw_s=rec['stda']['S1_stda_xtb_eV'];raw_g=rec['stda']['DeltaEST_stda_xtb_eV']
  base,stat=v.align_external_descriptors(ext,[sm],dn)
  x=np.array([[rec['xtb'].get(c,np.nan) for c in xc]],dtype=float);s=np.array([[rec['stda'].get(c,np.nan) for c in sc]],dtype=float);o=np.array([[rec['overlap'].get(c,np.nan) for c in ov.OVERLAP_COLS]],dtype=float)
  assert np.isfinite(x).all() and np.isfinite(s).all() and np.isfinite(o).all(),(k,x,s,o)
  A=np.column_stack([bi.transform(base),xi.transform(x),si.transform(s),hi.transform(v.heavy_pos_block([sm])),oi.transform(o)])
  assert A.shape==(1,203)
  scores=[float(v.pred_unc(models,scale,A)[0][0]) for models,scale in mods]
  calib=[float(m.predict([[z]])[0]) for m,z in zip(linear,[raw_s,raw_g])]
  rows.append([k,*scores,raw_s,raw_g,*calib]);print(k,rows[-1][1:])
 outfile='reference_pose_predictions.csv' if alternate else 'masked_electronic_predictions.csv'
 with (D/outfile).open('w',newline='') as f:csv.writer(f).writerows([['name','model_S1','model_gap','raw_S1','raw_gap','cal_S1','cal_gap']]+rows)
if __name__=='__main__':main()
