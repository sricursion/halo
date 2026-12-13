"""Run 8V mix: run 8's 32,000 CVE rows with the filing CNA's own CVSS v3.1 vector and CWEs added to the prompt where
the CNA gave them, dropped on a seeded quarter of those rows so one adapter also serves description-only inputs.
Replay rows and row order are run 8's. Also writes eval items carrying the CNA fields.

    PYTHONHASHSEED=0 python build_run8v_mix.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, r"Z:\pr\halo-wc\halo-private\projects\cve_triage")
from cvss import SYSTEM, user_prompt  # noqa: E402

CVE = Path(r"Z:\pr\halo-wc\build\cve")
vm = json.loads((CVE / "vendor_map_cna.json").read_text(encoding="utf-8"))
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
desc = {r["id"]: r["desc"] for f in ("train", "dev", "eval") for r in load(CVE / "splits" / f"{f}.jsonl")}
rng = random.Random(1)
stats = {"cve_rows": 0, "with_fields": 0, "fields_dropped": 0, "no_cna_fields": 0}
out = []
for r in load(CVE / "rows_run8.jsonl"):
    if r["group"].startswith("CVE-"):
        vec, cwe = vm.get(r["id"], [None, []])
        item = {"desc": desc[r["id"]]}
        stats["cve_rows"] += 1
        if vec or cwe:
            if rng.random() < 0.25:
                stats["fields_dropped"] += 1
            else:
                item.update(vendor_vector=vec, vendor_cwe=cwe)
                stats["with_fields"] += 1
        else:
            stats["no_cna_fields"] += 1
        assert r["messages"][1]["content"] == user_prompt({"desc": item["desc"]})
        r["messages"][1]["content"] = user_prompt(item)
    out.append(r)
(CVE / "rows_run8v.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
for name in ("eval2000", "holdout_pool1000", "fresh_after_freeze", "backlog_30d"):
    items = load(CVE / f"{name}.jsonl")
    for it in items:
        vec, cwe = vm.get(it["id"], [None, []])
        it["vendor_vector"], it["vendor_cwe"] = vec, cwe
    (CVE / f"{name}_cna.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    stats[f"{name}_with_vector"] = round(sum(1 for i in items if i["vendor_vector"]) / len(items), 3)
stats["total_rows"] = len(out)
(CVE / "rows_run8v_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
print(json.dumps(stats))
