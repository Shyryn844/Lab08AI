import json
import subprocess
import sys
from pathlib import Path

def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str,args)],
        cwd=Path(__file__).parents[1], text=True, capture_output=True)

def test_train_evaluate_and_resume(tmp_path):
    cp=tmp_path/"checkpoint.json"
    r=run("train","--fee",200,"--days",20,"--seed",7,"--out",cp)
    assert r.returncode==0, r.stderr
    first=json.loads(cp.read_text())
    assert first["days_trained"]==20
    r=run("evaluate",cp)
    assert r.returncode==0, r.stderr
    out=json.loads(r.stdout)
    assert len(out["policy"])==11 and len(out["q_sha256"])==64
    r=run("train","--fee",200,"--days",10,"--seed",7,"--out",cp,"--resume",cp)
    assert r.returncode==0, r.stderr
    assert json.loads(cp.read_text())["days_trained"]==30

def test_missing_checkpoint():
    r=run("evaluate","missing-file.json")
    assert r.returncode!=0 and "error:" in r.stderr

def test_bad_version(tmp_path):
    p=tmp_path/"bad.json"; p.write_text(json.dumps({"version":999}))
    r=run("evaluate",p)
    assert r.returncode!=0 and "version" in r.stderr

def test_resume_mismatch(tmp_path):
    cp=tmp_path/"c.json"
    assert run("train","--fee",20,"--days",3,"--seed",1,"--out",cp).returncode==0
    before=cp.read_text()
    r=run("train","--fee",21,"--days",2,"--seed",1,"--out",cp,"--resume",cp)
    assert r.returncode!=0 and cp.read_text()==before

def test_invalid_days(tmp_path):
    r=run("train","--fee",0,"--days",0,"--seed",0,"--out",tmp_path/"x")
    assert r.returncode!=0
