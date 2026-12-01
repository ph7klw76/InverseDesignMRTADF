"""Verify handoff checksums with Python 3.10+; --deep also validates individual archive members."""
import argparse,csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
R=Path(__file__).resolve().parent
V=R/'07_verification'
def sha(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--deep',action='store_true');deep=ap.parse_args().deep
 with (V/'SHA256SUMS.csv').open(encoding='utf8') as f:inventory=list(csv.DictReader(f))
 expected={r['path'] for r in inventory}
 on_disk={p.relative_to(R).as_posix() for p in R.rglob('*') if p.is_file()}-{'07_verification/SHA256SUMS.csv'}
 if expected!=on_disk:raise ValueError(('Unexpected/missing files',sorted(on_disk^expected)[:20]))
 for r in inventory:
  p=R/r['path']
  with p.open('rb') as f:
   if p.stat().st_size!=int(r['bytes']) or sha(f)!=r['sha256']:raise ValueError(p)
 print('All',len(inventory),'listed files match SHA-256.',flush=True)
 if not deep:return
 members=defaultdict(dict)
 for ledger in sorted(V.glob('*_sources.csv')):
  with ledger.open(encoding='utf8') as f:
   for row in csv.DictReader(f):
    if row['member']:members[row['package_file']][row['member']]=(int(row['bytes']),row['sha256'])
 for p in sorted(R.rglob('*.zip')):
  n=p.relative_to(R).as_posix()
  with ZipFile(p) as z:
   if n in members:
    ref=members[n];infos=[i for i in z.infolist() if not i.is_dir()]
    if len(infos)!=len(ref) or {i.filename for i in infos}!=set(ref):raise ValueError(n+' inventory')
    for info in infos:
     size,digest=ref[info.filename]
     with z.open(info) as f:
      if size!=info.file_size or sha(f)!=digest:raise ValueError((n,info.filename))
   elif n.endswith('/DICC_benchmark_raw.zip'):
    ref=json.loads(z.read('source_sha256.json'));assert len(ref)==132
    assert set(z.namelist())==set(ref)|{'source_sha256.json'}
    for item,record in ref.items():
     with z.open(item) as f:
      if sha(f)!=record['sha256'] or z.getinfo(item).file_size!=record['bytes']:raise ValueError(item)
   else:
    bad=z.testzip()
    if bad:raise ValueError((n,bad))
 print('All ZIPs passed; newly packed file members match the source stream hashes.',flush=True)
if __name__=='__main__':main()
