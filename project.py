"""Cross-size benchmark. The two archives are read-only inputs."""
import os,sys,csv,time,json,hashlib,shutil,datetime
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent
SIZES={"1U":"h3","6U":"h4.4"}
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,ob):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(ob,indent=2,allow_nan=False),encoding="utf8");tmp.replace(p)
def csvout(p,rows):
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def names(s,role):return [r['name'] for r in read(ROOT/'features.json')[s] if r['role']==role]
