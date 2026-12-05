from datetime import datetime
from pathlib import Path
import json
import sys

src, out = map(Path,sys.argv[1:])
windows = []
for line in src.read_text().splitlines():
    cols = line.split("\t")
    if len(cols) != 5 or not cols[3].startswith("s2r1-"):
        continue
    start,end,node,label,exit_code = cols
    seconds = (datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()
    assert seconds>=0
    windows.append(dict(start_utc=start,end_utc=end,node=node,label=label,exit_code=int(exit_code),
                        seconds=seconds,h100_card_hours=seconds/3600))
windows.sort(key=lambda r:r["start_utc"])
for past, now in zip(windows,windows[1:]):
    assert past["end_utc"] <= now["start_utc"],(past, now)
data={"windows":windows, "total_h100_card_hours": sum(r["h100_card_hours"] for r in windows),
      "build_hours":sum(r["h100_card_hours"] for r in windows if r["label"]=="s2r1-build")}
out.write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data,indent=2))
