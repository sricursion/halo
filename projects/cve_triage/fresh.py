"""Fresh eval items: CVEs that NVD gave a CVSS v3.1 vector between two releases of the NVD feed.

    PYTHONHASHSEED=0 python projects/cve_triage/fresh.py --old old/CVE-2026.json.xz --new new/CVE-2026.json.xz \
        --train hf://0sz/cvss-decision-nvd/splits/train.jsonl --out fresh.jsonl

The feeds are releases of fkie-cad/nvd-json-data-feeds; take the older one from after the model was frozen. Kept: published
on or after 2026-01-05, not rejected, an English description of 40 characters or more, an NVD Primary v3.1 vector in the
newer feed and none in the older, and hashed word-gram cosine below 0.8 to every training description (the rule in
data.py). Score the output with eval_glimmer.py --items fresh.jsonl.
"""
import argparse
import gc
import json
import lzma
from pathlib import Path

from huggingface_hub import hf_hub_download

from data import features, max_cosine


def _items(feed: Path) -> list[dict]:
    data = json.loads(lzma.decompress(feed.read_bytes()))
    out = []
    for x in data["cve_items"]:
        m31 = (x.get("metrics") or {}).get("cvssMetricV31", [])
        out.append({
            "id": x["id"], "published": x.get("published"), "status": x.get("vulnStatus"),
            "desc": next((e["value"] for e in x.get("descriptions", []) if e.get("lang") == "en"), ""),
            "nvd": next((m["cvssData"]["vectorString"] for m in m31
                         if m.get("source") == "nvd@nist.gov" and m.get("type") == "Primary"), None),
            "cna": next((m["cvssData"]["vectorString"] for m in m31 if m.get("source") != "nvd@nist.gov"), None),
            "cwe": sorted({d["value"] for w in x.get("weaknesses", []) for d in w.get("description", [])
                           if d.get("value", "").startswith("CWE-")}),
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--old", required=True, help="older CVE-2026.json.xz")
    p.add_argument("--new", required=True, help="newer CVE-2026.json.xz")
    p.add_argument("--train", required=True, help="training split: a JSONL path or hf://<owner>/<dataset>/<file>")
    p.add_argument("--out", required=True)
    p.add_argument("--dup_cosine", type=float, default=0.8)
    args = p.parse_args()
    scored_before = {r["id"] for r in _items(Path(args.old)) if r["nvd"]}
    gc.collect()
    new = [r for r in _items(Path(args.new))
           if r["nvd"] and r["nvd"].startswith("CVSS:3.1/") and r["id"] not in scored_before
           and r["status"] != "Rejected" and len(r["desc"]) >= 40 and r["published"] >= "2026-01-05"]
    train = args.train
    if train.startswith("hf://"):
        owner, name, file = train[5:].split("/", 2)
        train = hf_hub_download(f"{owner}/{name}", file, repo_type="dataset")
    descs = [json.loads(l)["desc"] for l in Path(train).read_text(encoding="utf-8").splitlines() if l.strip()]
    sim = max_cosine(features([r["desc"] for r in new]), features(descs)) if new else []
    kept = [dict(r, max_cos_train=round(float(c), 3)) for r, c in zip(new, sim) if c < args.dup_cosine]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    print(json.dumps({"newly_scored": len(new), "kept": len(kept), "dropped_as_near_duplicates": len(new) - len(kept)}))


if __name__ == "__main__":
    main()
