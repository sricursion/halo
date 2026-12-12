"""The NVD backlog, scored: CVEs NVD has not given a v3.1 vector, run through the tuned model, packaged for the app.

    python projects/cve_triage/backlog.py extract --feed CVE-2026.json.xz --since 2026-11-12 --out backlog.jsonl
    python projects/cve_triage/eval_glimmer.py --backend hf --mode none --items backlog.jsonl \
        --adapter 0sz/muse-glimmer-30b-cvss-decision-lora --out /tmp/backlog
    python projects/cve_triage/backlog.py package --items backlog.jsonl --pred /tmp/backlog/predictions_seed0.jsonl --out backlog.json

The feed is a yearly file of the fkie-cad NVD mirror. Backlog items carry a placeholder gold vector so the eval script
can run on them: the accuracy it prints for them means nothing. The package step adds the CVSS v3.1 base score and
severity of the predicted vector, and the vendor's own v3.1 vector where the record has one.
"""
import argparse
import json
import lzma
import math
from pathlib import Path

from cvss import COMPONENTS

VALUES = {"AV": "NALP", "AC": "LH", "PR": "NLH", "UI": "NR", "S": "UC", "C": "HLN", "I": "HLN", "A": "HLN"}
PLACEHOLDER = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N"
WEIGHTS = {"AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}, "AC": {"L": 0.77, "H": 0.44}, "UI": {"N": 0.85, "R": 0.62},
           "CIA": {"H": 0.56, "L": 0.22, "N": 0.0}}


def _roundup(x: float) -> float:
    i = round(x * 100000)
    return i / 100000.0 if i % 10000 == 0 else (math.floor(i / 10000) + 1) / 10.0


def base_score(v: dict) -> float:
    """CVSS v3.1 base score of a vector given as {metric: value}, per the FIRST specification."""
    changed = v["S"] == "C"
    pr = {"N": 0.85, "L": 0.68 if changed else 0.62, "H": 0.5 if changed else 0.27}[v["PR"]]
    iss = 1 - (1 - WEIGHTS["CIA"][v["C"]]) * (1 - WEIGHTS["CIA"][v["I"]]) * (1 - WEIGHTS["CIA"][v["A"]])
    impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if changed else 6.42 * iss
    expl = 8.22 * WEIGHTS["AV"][v["AV"]] * WEIGHTS["AC"][v["AC"]] * pr * WEIGHTS["UI"][v["UI"]]
    if impact <= 0:
        return 0.0
    return _roundup(min((1.08 if changed else 1.0) * (impact + expl), 10))


def severity(score: float) -> str:
    return "None" if score == 0 else "Low" if score < 4 else "Medium" if score < 7 else "High" if score < 9 else "Critical"


def _parse(vector: str) -> dict:
    return dict(p.split(":") for p in vector.split("/")[1:])


def extract(feed: Path, since: str, out: Path) -> None:
    data = json.loads(lzma.decompress(feed.read_bytes()))
    rows = []
    for x in data["cve_items"]:
        if x.get("vulnStatus") == "Rejected":
            continue
        m31 = (x.get("metrics") or {}).get("cvssMetricV31", [])
        if any(m.get("source") == "nvd@nist.gov" and m.get("type") == "Primary" for m in m31):
            continue
        desc = next((e["value"] for e in x.get("descriptions", []) if e.get("lang") == "en"), "")
        if len(desc) < 40 or x.get("published", "")[:10] < since:
            continue
        cna = next((m["cvssData"]["vectorString"] for m in m31
                    if m.get("type") == "Secondary" and m["cvssData"]["vectorString"].startswith("CVSS:3.1/")), None)
        rows.append({"id": x["id"], "desc": desc, "published": x["published"], "status": x.get("vulnStatus"), "cna": cna,
                     "nvd": PLACEHOLDER})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} CVEs without an NVD v3.1 vector, published from {since}; {sum(1 for r in rows if r['cna'])} carry a vendor vector")


def package(items: Path, pred: Path, out: Path) -> None:
    by_id = {json.loads(l)["id"]: json.loads(l) for l in items.read_text(encoding="utf-8").splitlines()}
    rows = []
    for line in pred.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if not r.get("pred") or len(r["pred"]) != 8:
            continue
        it, v = by_id[r["id"]], dict(zip(COMPONENTS, r["pred"]))
        probs = []
        for c in COMPONENTS:
            p = (r.get("probs") or {}).get(c)
            p = dict(zip(VALUES[c], p)) if isinstance(p, list) else (p or {})
            probs.append([round(float(p.get(x, 0.0)) * 1000) for x in VALUES[c]])
        row = {"id": it["id"], "d": it["desc"], "pub": it["published"][:10], "st": it["status"], "t": "".join(r["pred"]),
               "tp": probs, "score": base_score(v), "sev": severity(base_score(v))}
        if it.get("cna"):
            cv = _parse(it["cna"])
            row["cna"], row["cna_score"] = "".join(cv[c] for c in COMPONENTS), base_score(cv)
        rows.append(row)
    rows.sort(key=lambda x: x["pub"], reverse=True)
    meta = {"metrics": list(COMPONENTS), "values": VALUES, "probs_scale": 1000, "unparsed_dropped": len(by_id) - len(rows),
            "window": [min(r["pub"] for r in rows), max(r["pub"] for r in rows)]}
    out.write_text(json.dumps({"meta": meta, "rows": rows}, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} rows, {meta['unparsed_dropped']} unparsed dropped, window {meta['window']}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--feed", type=Path, required=True)
    e.add_argument("--since", required=True)
    e.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("package")
    k.add_argument("--items", type=Path, required=True)
    k.add_argument("--pred", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    extract(a.feed, a.since, a.out) if a.cmd == "extract" else package(a.items, a.pred, a.out)


if __name__ == "__main__":
    main()
