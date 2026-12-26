"""Check every listed file with the Python standard library."""
from pathlib import Path
import csv
import hashlib
import sys

root = Path(__file__).resolve().parent
with (root / "SHA256SUMS.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
seen = set()
for row in rows:
    p = (root / row["path"]).resolve()
    if not p.is_relative_to(root) or p in seen or not p.is_file():
        sys.exit(f"Missing, duplicate or unsafe entry {row['path']}")
    seen.add(p)
    if p.stat().st_size != int(row["bytes"]) or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
        sys.exit(f"Mismatch in {row['path']}")
if not rows:
    sys.exit("Empty manifest")
print(f"Verified {len(rows)} files")
