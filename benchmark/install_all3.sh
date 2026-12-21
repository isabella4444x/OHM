#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 2 ]] || { echo "Usage: $0 DATASET_DIR MODEL_DIR" >&2; exit 2; }
dataset=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")/.."
weights=ohm_all3_pc_epoch0250.ckpt
while read -r hash file; do
  dir=$dataset
  if [[ $file == "$weights" ]]; then dir=$model; fi
  (cd "$dir" && printf '%s  %s\n' "$hash" "$file" | sha256sum -c -)
done <benchmark/all3_SHA256SUMS
# Avoid silently mixing a different revision with local research data.
python - "$dataset" "$model/$weights" <<'PY'
import sys,zipfile,hashlib,shutil
from pathlib import Path
folder,ckpt=map(Path,sys.argv[1:])
dest=Path('checkpoints')/ckpt.name
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as src:
        for chunk in iter(lambda:src.read(1048576),b''):
            h.update(chunk)
    return h.digest()
if dest.exists() and digest(dest)!=digest(ckpt):
    sys.exit(f'Checkpoint conflict at {dest}. Use a clean checkout.')
archives=[folder/(name+'.zip') for name in ('assets','object_interaction','climbing','sitting')]
for archive in archives:
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p=Path(name)
            if p.exists() and digest(p)!=hashlib.sha256(z.read(name)).digest():
                sys.exit(f'Conflict at {p}. Use a clean checkout.')
for archive in archives:
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not Path(name).exists():
                z.extract(name)
dest.parent.mkdir(exist_ok=True)
if not dest.exists():
    shutil.copyfile(ckpt,dest)
print('Installed OHM benchmark files.')
PY
