from panel import *
f=BACK/'data extraction/_verified_text_cache/anie202303093-sup-0001-misc_information.pdf.txt'
s=f.read_text(encoding='utf8',errors='replace').split('Cartesian coordinates obtained in gas-phase DFT calculations of BNS')[-1].split('Cartesian coordinates of TIPS-BEA')[0]
aaa=re.findall(r'(?m)^\s*\d+\s+([CHNB])\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$',s);assert len(aaa)==136
p=D/'local/BNS_published';p.mkdir(exist_ok=True);(p/'mol.xyz').write_text('136\nPublished PBE0 ground-state starting geometry\n'+'\n'.join(' '.join(a) for a in aaa)+'\n')
