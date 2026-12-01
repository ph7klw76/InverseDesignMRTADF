"""Create a working copy for a new campaign or a frozen benchmark replay."""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parent
def extract(archive,destination):
 with ZipFile(archive) as z:
  for item in z.infolist():
   name=PurePosixPath(item.filename)
   if name.is_absolute() or '..' in name.parts or '\\' in item.filename or ':' in item.filename:
    raise ValueError(f'Unexpected archive member: {item.filename}')
  z.extractall(destination)
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('mode',choices=['design','benchmark']);ap.add_argument('destination',type=Path)
 ap.add_argument('--with-caches',action='store_true',help='Restore candidate xTB, sTDA and overlap caches. Required for archive_replay.py.')
 args=ap.parse_args();dst=args.destination.resolve()
 if dst==ROOT or ROOT in dst.parents:ap.error('Use a new working directory outside the handoff.')
 dst.mkdir(parents=True,exist_ok=False)
 eng=ROOT/'01_engine';caches=ROOT/'03_raw_and_caches';archive=ROOT/'04_campaigns/results_v24-nir';audit=ROOT/'05_publication/reproduction/.build/audit'
 shutil.copytree(eng,dst,dirs_exist_ok=True);shutil.copytree(ROOT/'02_inputs',dst,dirs_exist_ok=True)
 shutil.copy2(archive/'reproducibility_manifest.json',dst/'original_manifest.json')
 if args.mode=='design':
  shutil.copytree(caches/'model_cache_1',dst/'model_cache_1')
  if not args.with_caches:print('Cold start: missing electronic caches will be computed by the pipeline.')
 else:
  sub=dst/'benchmark';sub.mkdir()
  for n in ['model.py','score.py','archive_replay.py','surrogates.pkl','local_inputs.csv','base2.csv','reference_pose_predictions.csv','masked_electronic_predictions.csv']:
   shutil.copy2(audit/n,sub/n)
  for f in audit.glob('*_cluster.json'):shutil.copy2(f,sub/f.name)
  m=sub/'model.py';t=m.read_text(encoding='utf8')
  old="R=Path('D:/Inverteddesign');BACK=Path('D:/Inverteddesign1/finaldata')"
  if t.count(old)!=1:raise ValueError('Benchmark source changed; inspect its root definitions.')
  m.write_text(t.replace(old,'R=D.parent;BACK=R'),encoding='utf8')
  shutil.copytree(archive,dst/'results_v24-nir')
  shutil.copy2(caches/'overlap.zip',dst/'overlap.zip')
 if args.with_caches:
  extract(caches/'xtb_out.zip',dst/'xtb_out')
  with (ROOT/'07_verification/xtb_mtimes.csv').open() as f:
   for path,ns in list(csv.reader(f))[1:]:
    target=dst/'xtb_out'/path;os.utime(target,ns=(int(ns),int(ns)))
  for name in ['stda_out.zip','overlap.zip']:
   extract(caches/name,dst)
   if args.mode=='benchmark' and not (dst/name).exists():shutil.copy2(caches/name,dst/name)
 print('Prepared',dst)
if __name__=='__main__':main()
