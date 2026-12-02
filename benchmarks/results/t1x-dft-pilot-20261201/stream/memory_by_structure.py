"""Device memory (nvidia-smi samples of the whole GPU) inside each structure of one stream directory.

Usage: python -I memory_by_structure.py STREAM_OUTPUT_DIR

The timestamps of nvidia-smi.csv are matched to the wall-clock interval of every record. The sampler is
device-wide, so the attribution to the stream process holds only when it has the GPU to itself.
"""
import json, sys, datetime
d = sys.argv[1]
rows = [json.loads(l) for l in open(d + "/records.jsonl")]
smi = []
for line in open(d + "/nvidia-smi.csv"):
    p = [x.strip() for x in line.split(",")]
    if len(p) >= 4 and p[2].isdigit():
        t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
        smi.append((t, int(p[2]), p[3]))
print("samples", len(smi), "max", max(m for _, m, _ in smi))
big = [(t, m) for t, m, _ in smi if m > 5000]
print("samples above 5000 MiB:", len(big), "first/last", big[0] if big else None, big[-1] if big else None)
# nvidia-smi timestamps are local time of the node; align by offset to the first record
off = None
for r in rows:
    lo, hi = r["wall_start_unix"], r["wall_end_unix"]
    inside = [m for t, m, _ in smi if lo <= t <= hi]
    inside_shift = [m for t, m, _ in smi if lo <= t - 8 * 3600 <= hi]
    print(r["role"], r["id"], "sec %.2f" % r["seconds"], "it", r.get("iterations"), "peak(utc)", max(inside) if inside else None,
          "peak(utc+8)", max(inside_shift) if inside_shift else None)
