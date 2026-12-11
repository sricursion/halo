"""Score TypeSafe's Jev decision model on the CVSS task: one request per CVE with eight typed choice questions.

    python projects/cve_triage/jev_baseline.py --items pilot.jsonl --out jev.jsonl

Jev's outputs are scored only; they are never used to train anything (TypeSafe's terms bar distillation).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cvss import COMPONENTS, score

URL = "https://api.typesafe.ai/v1/systemone"
QUESTIONS = {
    "AV": ("CVSS v3.1 attack vector, as NVD analysts would record it for this CVE.",
           {"N": "network: exploitable remotely over a network", "A": "adjacent: same local network segment or Bluetooth",
            "L": "local: needs local access or a user to open a file", "P": "physical: needs physical access"}),
    "AC": ("CVSS v3.1 attack complexity.", {"L": "low: no special conditions", "H": "high: needs conditions outside the attacker's control"}),
    "PR": ("CVSS v3.1 privileges required.", {"N": "none: unauthenticated", "L": "low: basic user account", "H": "high: admin rights"}),
    "UI": ("CVSS v3.1 user interaction.", {"N": "none", "R": "required: a user must take an action"}),
    "S": ("CVSS v3.1 scope.", {"U": "unchanged: impact stays in the vulnerable component",
                               "C": "changed: impact reaches other components, as with stored or reflected XSS"}),
    "C": ("CVSS v3.1 confidentiality impact.", {"H": "high: total loss", "L": "low: some information disclosed", "N": "none"}),
    "I": ("CVSS v3.1 integrity impact.", {"H": "high: total loss", "L": "low: limited modification", "N": "none"}),
    "A": ("CVSS v3.1 availability impact.", {"H": "high: full denial of service", "L": "low: reduced performance", "N": "none"}),
}


def ask(desc: str, model: str) -> dict:
    body = {"model": model, "state": f"CVE description: {desc}",
            "questions": {c: {"type": "choice", "instructions": q, "criteria": crit} for c, (q, crit) in QUESTIONS.items()}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 529) and e.code < 500 or attempt == 5:
                raise
            time.sleep(4 * 2 ** attempt)
    raise RuntimeError("unreachable")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", required=True)
    p.add_argument("--model", default="jev-latest")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    items = [json.loads(l) for l in Path(args.items).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("ok")} \
        if out.exists() else set()
    lock = threading.Lock()

    def one(item):
        try:
            resp = ask(item["desc"], args.model)
        except Exception as e:  # recorded and left for a rerun
            return {"id": item["id"], "ok": False, "error": f"{type(e).__name__} {getattr(e, 'code', '')}"}
        ans = resp["answers"]
        pred = tuple(ans[c]["choice"] for c in COMPONENTS)
        return {"id": item["id"], "ok": True, "pred": pred, **score(pred, item), "usage": resp.get("usage"),
                "probs": {c: ans[c].get("probabilities") for c in COMPONENTS}}

    with ThreadPoolExecutor(args.workers) as pool, out.open("a", encoding="utf-8") as f:
        for fut in as_completed([pool.submit(one, it) for it in items if it["id"] not in done]):
            with lock:
                f.write(json.dumps(fut.result()) + "\n"); f.flush()
    rows = {json.loads(l)["id"]: json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    ok = [r for r in rows.values() if r.get("ok")]
    comp = [sum(r["components"][k] for r in ok) / max(1, len(ok)) for k in range(8)]
    print(json.dumps({"model": f"typesafe:{args.model}", "answered": len(ok), "of": len(items), "mean_component": round(sum(comp) / 8, 4),
                      "exact": round(sum(r["exact"] for r in ok) / max(1, len(ok)), 4), "per_component": [round(c, 3) for c in comp]}))


if __name__ == "__main__":
    main()
