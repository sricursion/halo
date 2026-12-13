"""CVSS v3.1 base-vector task: the prompt every model sees, the parser and the per-component grader."""

from __future__ import annotations

import re

COMPONENTS = ["AV", "AC", "PR", "UI", "S", "C", "I", "A"]
VALUES = {"AV": "NALP", "AC": "LH", "PR": "NLH", "UI": "NR", "S": "UC", "C": "HLN", "I": "HLN", "A": "HLN"}
SYSTEM = (
    "You score software vulnerabilities with the CVSS v3.1 base metrics, the way NVD analysts record them. From the CVE "
    "description, choose one value for each metric:\n"
    "AV attack vector: N network, A adjacent, L local, P physical. AC attack complexity: L low, H high. "
    "PR privileges required: N none, L low, H high. UI user interaction: N none, R required. "
    "S scope: U unchanged, C changed. C, I, A impact on confidentiality, integrity and availability: H high, L low, N none.\n"
    "Answer with the vector only, on one line, in this form: CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
)
_VECTOR = re.compile(r"AV:([NALP])\s*/\s*AC:([LH])\s*/\s*PR:([NLH])\s*/\s*UI:([NR])\s*/\s*S:([UC])\s*/\s*"
                     r"C:([HLN])\s*/\s*I:([HLN])\s*/\s*A:([HLN])")


def user_prompt(item: dict) -> str:
    """The description, then the filing CNA's own CVSS v3.1 vector and CWEs when an item carries them."""
    text = f"CVE description:\n{item['desc']}"
    if item.get("vendor_vector"):
        text += f"\n\nCVSS v3.1 vector from the CNA that filed it: {item['vendor_vector']}"
    if item.get("vendor_cwe"):
        text += ("\n\n" if not item.get("vendor_vector") else "\n") + f"CWE from the CNA: {', '.join(item['vendor_cwe'])}"
    return text


def parse(text: str) -> tuple[str, ...] | None:
    """The last complete vector in the text, as a tuple of eight values; None when there is none."""
    hits = _VECTOR.findall(text or "")
    return tuple(hits[-1]) if hits else None


def gold(vector: str) -> tuple[str, ...]:
    parts = dict(p.split(":") for p in vector.split("/")[1:])
    return tuple(parts[c] for c in COMPONENTS)


def score(pred: tuple[str, ...] | None, item: dict) -> dict:
    """Per-component hits and the exact-vector hit; a missing vector counts as all wrong."""
    g = gold(item["nvd"])
    hits = [bool(pred) and pred[k] == g[k] for k in range(8)]
    return {"components": hits, "exact": all(hits), "mean": sum(hits) / 8}
