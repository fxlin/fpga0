"""Turn run_sweep.sh's RESULT lines into a markdown table (see labs/lab05_timing/summarize.py)."""
import re
import sys

rows = []
for line in open(sys.argv[1]):
    if line.startswith("RESULT"):
        kv = dict(re.findall(r"(\w+)=(\S+)", line))
        rows.append(kv)
cols = ["generics", "wall_s", "peak_mb", "WNS", "Fmax", "LUT", "FF", "DSP", "crit_start"]
print("| " + " | ".join(cols) + " |")
print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(r.get(c, "") for c in cols) + " |")
if rows:
    print(f"\npart={rows[0].get('part')}  target period={rows[0].get('period')}")
