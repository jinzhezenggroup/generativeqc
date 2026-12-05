from collections import Counter
import gzip
import json
from pathlib import Path
import sys
q = Path(sys.argv[1])
cases = json.load(gzip.open(q/"cases.json.gz","rt"))
seen = [json.loads(line) for line in gzip.open(q/"scan.jsonl.gz","rt")]
expected = {(stream,row["id"]):row for stream,case in cases.items() for row in case["frames"]}
observed = {(row["stream"],row["id"]):row for row in seen if row["role"]=="production"}
assert set(expected) == set(observed)
assert len(observed) == sum(row["role"]=="production" for row in seen)
c = Counter()
bins = {}
errors = []
tune = []
for key, test in expected.items():
    row = observed[key]
    truth = row.get("route")
    if truth not in ("exact", "fitted") or "error" in row:
        errors.append(row)
        continue
    if any(label.startswith("tune-") for label in test["labels"]):
        tune.append({"id":row["id"],"route":truth,"gates":row["gates"]})
        continue
    pred = test["predicted_exact"]
    status = ("T" if pred == (truth=="exact") else "F") + ("P" if pred else "N")
    c[status] += 1
    one = bins.setdefault(str(test["bin"]),Counter())
    one[status] += 1
    if status.startswith("F"):
        errors.append({"id":row["id"],"native":truth,"cpu_exact":pred,"erf":test["erf"],"labels":test["labels"]})
result = {"n":sum(c.values()),"confusion":{k:c[k] for k in ("TP","TN","FP","FN")},
          "by_bin":bins,"tune":tune,"mismatches":errors}
(q/"route-confirm.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
raise SystemExit(int(bool(errors)))
