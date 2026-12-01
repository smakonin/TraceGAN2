from pathlib import Path
import csv, hashlib, json, subprocess, sys, shlex
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
freeze=out/'freeze'
protocol=json.loads((freeze/'protocol.json').read_text())
root=Path(protocol['generator_worktree'])
def verify(path, expected):
    with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path
subprocess.run(['shasum','-a','256','-c','SHA256SUMS.txt'],cwd=freeze,check=True)
for path,sha in protocol['generator_file_sha256'].items(): verify(root/path,sha)
for row in csv.DictReader((freeze/'source-members.csv').open()): verify(Path(protocol['source_root'])/row['archive_member'],row['sha256'])
commands=[]
for arm,key in [('hlst','waveforms'),('measured_reuse','empirical_reuse')]:
    bank=json.loads((freeze/'banks.json').read_text())[key]
    verify(Path(bank['path']),bank['sha256'])
    for row in csv.DictReader((freeze/'test-cases.csv').open()):
        guide=freeze/row['guide_file']
        verify(guide,row['guide_sha256'])
        for seed in [7,17,27]:
            dest=out/row['case']/arm/str(seed)/'trace.csv'
            dest.parent.mkdir(parents=True,exist_ok=True)
            commands.append([sys.executable,'-m','synth_gen_tool.household','--utility-csv',str(guide),'--timestamp-position','start','--utc-offset','0','--appliances','fridge;washer;dryer;dishwasher','--priority','fixed','--routine','idle','--background','constant','--step-seconds','60','--waveforms',bank['path'],'--seed',str(seed),'--event-ledger','--output',str(dest)])
(out/'commands.sh').write_text('cd '+shlex.quote(str(root))+'\n'+'\n'.join(map(shlex.join,commands))+'\n')
def run(cmd):
    with Path(cmd[-1]).with_suffix('.log').open('w') as f: subprocess.run(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(run,commands))
