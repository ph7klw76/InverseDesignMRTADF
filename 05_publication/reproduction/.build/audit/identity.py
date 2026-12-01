from panel import *
def ol8_reference():
 g=nx.Graph()
 def atom(k,el):g.add_node(k,z={'C':6,'N':7,'B':5}[el]);return k
 def edge(a,b):g.add_edge(a,b)
 for row,n in [('u',3),('l',4)]:
  for i in range(n):
   ring=[atom((row,i,j),'C') for j in range(6)]
   nx.add_cycle(g,ring)
 for i in range(4):
  nn=atom(('N',i),'N');edge(nn,('l',i,0))
  if i<3:edge(nn,('u',i,4))
  if i>0:edge(nn,('u',i-1,2))
 for i in range(3):
  b=atom(('B',i),'B');edge(b,('u',i,3));edge(b,('l',i,1));edge(b,('l',i+1,5))
 for i in [0,2]:
  b=atom(('BH',i),'B');edge(b,('l',i,2));edge(b,('l',i+1,4))
 return g
w=load_workbook(R/'final_updated_data.xlsx',read_only=True,data_only=True); it=iter(w.active.values);next(it); T={r[0].strip():Chem.MolFromSmiles(r[1]) for r in it}
for n in ['34-ol8','48-v-DABNA','135-v-DABNA','153-R-TBN']:
 m=T[n];g=graph(m); print(n,'N coordination',[a.GetDegree() for a in m.GetAtoms() if a.GetSymbol()=='N'],'fig3a#8 matches',equal(g,ol8_reference()))
print('candidate all xTB raw archives lookup')
from zipfile import ZipFile
targets={r['smiles']:r['id'] for r in csv.DictReader((D/'structures.csv').open())}
found=[]
with ZipFile(R/'stda_out.zip') as z:
 for i in z.infolist():
  if not i.filename.endswith('.json'):continue
  try:r=json.loads(z.read(i))
  except Exception:continue
  can=r.get('_manifest',{}).get('canonical_smiles')
  if can in targets:found.append((targets[can],r.get('S1_stda_xtb_eV'),r.get('DeltaEST_stda_xtb_eV')))
print('found',found)
