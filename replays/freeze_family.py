"""Write FREEZE_<family>.json: sha256 of the adapter, historical sources, inputs and the engine commit.
usage: python -I freeze_family.py <family> <engine_repo> <file> [<file> ...]"""
import hashlib, json, subprocess, sys, time
from pathlib import Path
fam, eng, files = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
out = Path(__file__).resolve().parent / fam / f"FREEZE_{fam}.json"
if out.exists():
    sys.exit(f"{out} exists: a frozen manifest is never overwritten")
h = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
commit = subprocess.run(["git", "-C", str(eng), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rec = dict(family=fam, frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), engine_commit=commit, sha256=h)
rec["id"] = hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()[:16]
out.write_text(json.dumps(rec, indent=1))
print(rec["id"], out)
