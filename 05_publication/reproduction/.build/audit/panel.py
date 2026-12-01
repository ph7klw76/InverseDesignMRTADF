from pathlib import Path
from collections import Counter
import re,csv,json,hashlib
from openpyxl import load_workbook
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdDetermineBonds,rdMolDescriptors,rdFingerprintGenerator
import networkx as nx
import numpy as np
from sklearn.ensemble import RandomForestRegressor
D=Path(__file__).resolve().parent
R=Path('D:/Inverteddesign'); BACK=Path('D:/Inverteddesign1')
RDLogger.DisableLog('rdApp.warning')
def conn(block):
 m=Chem.MolFromXYZBlock(block); rdDetermineBonds.DetermineConnectivity(m);return m
def neutral(m):
 m=Chem.RWMol(m); deficits={a.GetIdx():{'C':4,'H':1,'N':3,'B':3,'O':2,'S':2}[a.GetSymbol()]-a.GetDegree() for a in m.GetAtoms()}
 assert set(deficits.values())<= {0,1},Counter(deficits.values())
 g=nx.Graph()
 for b in m.GetBonds():
  i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
  if deficits[i] and deficits[j]:g.add_edge(i,j)
 pairs=nx.max_weight_matching(g,maxcardinality=True);assert len(pairs)*2==sum(deficits.values())
 for i,j in pairs:m.GetBondBetweenAtoms(i,j).SetBondType(Chem.BondType.DOUBLE)
 Chem.SanitizeMol(m);return Chem.RemoveHs(m)
def graph(m):
 g=nx.Graph()
 for a in m.GetAtoms():
  if a.GetAtomicNum()>1:g.add_node(a.GetIdx(),z=a.GetAtomicNum())
 for b in m.GetBonds():
  i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
  if i in g and j in g:g.add_edge(i,j)
 return g
def equal(a,b):
 return nx.is_isomorphic(a,b,node_match=lambda x,y:x['z']==y['z'])
def formula(m):return rdMolDescriptors.CalcMolFormula(m)
def put(path,rows):
 with (D/path).open('w',newline='',encoding='utf8') as f: csv.writer(f).writerows(rows)
def main():
 r=load_workbook(R/'final_updated_data.xlsx',read_only=True,data_only=True); it=iter(r.active.values);next(it); train={row[0]:Chem.MolFromSmiles(row[1]) for row in it};r.close()
 t=(BACK/'data extraction/_verified_text_cache/anie202303093-sup-0001-misc_information.pdf.txt').read_text(encoding='utf8',errors='replace')
 t=t.split('Cartesian coordinates obtained in gas-phase DFT calculations of BNS')[-1].split('Cartesian coordinates of TIPS-BEA')[0]
 lines=re.findall(r'(?m)^\s*\d+\s+([CHNB])\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$',t)
 assert len(lines)==136,len(lines)
 bns=neutral(conn('136\nBNS\n'+'\n'.join(' '.join(row) for row in lines)+'\n'))
 two=Chem.MolFromSmiles((BACK/'finaldata/nir_seeds.smi').read_text().splitlines()[3]); one=Chem.RWMol(two); Chem.Kekulize(one,clearAromaticFlags=True)
 s=next(a.GetIdx() for a in one.GetAtoms() if a.GetSymbol()=='S');one.RemoveAtom(s);Chem.SanitizeMol(one)
 panel={'S-BN':one,'2S-BN':two,'BNS':bns};assert [formula(m) for m in panel.values()]==['C46H47BN2S','C46H45BN2S2','C86H44B2N4']
 gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
 names=[n for n,m in train.items() if m is not None]; fps=[gen.GetFingerprint(train[n]) for n in names]
 structures=[]; repeats={}; gs={k:graph(m) for k,m in panel.items()}
 for k,m in panel.items():
  sims=DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m),fps);hi=int(np.argmax(sims))
  matches=[n for n in names if equal(graph(train[n]),gs[k])]
  repeats[k]=set(matches);structures.append([k,Chem.MolToSmiles(m),formula(m),names[hi],sims[hi],','.join(matches)])
 xyz_repeats={k:[] for k in panel}
 for f in (R/'validatedxyz').glob('*.xyz'):
  try: gg=graph(conn(f.read_text()))
  except Exception: continue
  for k,g in gs.items():
   if equal(g,gg):xyz_repeats[k].append(f.stem);repeats[k].add(f.stem)
 for a in structures:a.append(','.join(xyz_repeats[a[0]]))
 put('structures.csv',[['id','smiles','formula','nearest_label','morgan_tanimoto','heavy_graph_match_workbook','heavy_graph_match_archive_xyz']]+structures)
 print('structures',[(a[0],a[2:]) for a in structures])
 for n in ['34-ol8','48-v-DABNA','135-v-DABNA','153-R-TBN']:
  m=train[n];xyz=conn((R/'validatedxyz'/(n+'.xyz')).read_text())
  print(n,formula(m),'rad',sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()),'same xyz',equal(graph(xyz),graph(m)),Counter(a.GetSymbol() for a in xyz.GetAtoms()))
 print('nu pair',equal(graph(train['48-v-DABNA']),graph(train['135-v-DABNA'])))
 eligible={k:m for k,m in panel.items() if not repeats[k]}
 (D/'inputs.smi').write_text(''.join(Chem.MolToSmiles(m)+'\n' for m in eligible.values()))
 w=load_workbook(R/'target5-new1_reordered.xlsx',read_only=True,data_only=True);it=iter(w.active.values);h=next(it);Y={z[0]:z for z in it};w.close()
 pred={k:[] for k in eligible}
 for key in ['Singlets','DeltaEST']:
  Y={n.strip():v for n,v in Y.items()}
  use=[n for n in names if isinstance(Y[n.strip()][h.index(key)],(float,int))]
  X=np.stack([gen.GetFingerprintAsNumPy(train[n]) for n in use])
  model=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=1.0,random_state=20261201,n_jobs=4).fit(X,[Y[n.strip()][h.index(key)] for n in use])
  for k,m in eligible.items(): pred[k].append(float(model.predict([gen.GetFingerprintAsNumPy(m)])[0]))
 print('masked fingerprint outputs',pred);put('mask_predictions.csv',[['id','S1_eV','gap_eV']]+[[k,*v] for k,v in pred.items()])
if __name__=='__main__':main()
