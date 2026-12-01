from panel import *
s=(D/'Kondo-SI.txt').read_text(encoding='utf8').split('Cartesian coordinates')[-1]
s=s.replace('1.21744000 1  0.84480700','1.21744000 10.84480700')
r=re.findall(r'(?m)^\s*([CBNH])\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$',s)[:140]
assert Counter(x[0] for x in r)=={'C':78,'H':54,'B':2,'N':6}
ref=conn('140\nKondo SI\n'+'\n'.join(' '.join(x) for x in r)+'\n')
w=load_workbook(R/'final_updated_data.xlsx',data_only=True,read_only=True);it=iter(w.active.values);next(it)
for row in it:
 if row[0] in ['48-v-DABNA','135-v-DABNA']:
  m=Chem.MolFromSmiles(row[1]);x=conn((R/'validatedxyz'/(row[0]+'.xyz')).read_text())
  print(row[0],equal(graph(ref),graph(m)),equal(graph(ref),graph(x)))
w=load_workbook(R/'target5-new1_reordered.xlsx',data_only=True,read_only=True);it=iter(w.active.values);h=next(it)
for row in it:
 if row[0]=='135-v-DABNA':print('duplicate S1 gap',row[1],row[13])
