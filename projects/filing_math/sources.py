"""Find and fetch fresh filing pages: Tavily search for URLs, Firecrawl scrape to markdown, every call in a usage ledger.

    python projects/filing_math/sources.py search --queries queries.txt --start_date 2026-01-05 --out urls.jsonl
    python projects/filing_math/sources.py fetch --urls urls.jsonl --out pages/ --limit 20

Keys come from TAVILY_API_KEY and FIRECRAWL_API_KEY; the ledger path from FILING_MATH_LEDGER.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LEDGER = Path(os.environ.get("FILING_MATH_LEDGER", "usage_ledger.jsonl"))
_ledger_lock = threading.Lock()
NEWSWIRES = ["businesswire.com", "prnewswire.com", "globenewswire.com", "sec.gov"]


def record(platform: str, call: str, **fields) -> None:
    """Append one platform call to the usage ledger; the writeup's Platforms used section is computed from it."""
    line = json.dumps({"ts": time.time(), "platform": platform, "call": call, **fields}) + "\n"
    with _ledger_lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(line)


def post_json(url: str, body: dict, key: str, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tavily_search(query: str, start_date: str, max_results: int) -> list[dict]:
    body = {"query": query, "max_results": max_results, "search_depth": "basic", "topic": "news",
            "include_domains": NEWSWIRES, "start_date": start_date}
    data = post_json("https://api.tavily.com/search", body, os.environ["TAVILY_API_KEY"])
    hits = data.get("results", [])
    record("tavily", "search", query=query, results=len(hits), credits=1)
    return [{"url": h["url"], "title": h.get("title", ""), "published": h.get("published_date"), "query": query}
            for h in hits]


def firecrawl_scrape(url: str) -> dict:
    body = {"url": url, "formats": ["markdown"], "onlyMainContent": True}
    try:
        data = post_json("https://api.firecrawl.dev/v2/scrape", body, os.environ["FIRECRAWL_API_KEY"], timeout=180)
    except urllib.error.HTTPError as e:
        record("firecrawl", "scrape", url=url, ok=False, status=e.code)
        return {"url": url, "ok": False, "status": e.code}
    doc = data.get("data", {})
    md = doc.get("markdown", "")
    meta = doc.get("metadata", {})
    record("firecrawl", "scrape", url=url, ok=bool(md), chars=len(md), credits=meta.get("creditsUsed", 1))
    return {"url": url, "ok": bool(md), "markdown": md, "title": meta.get("title"),
            "published": meta.get("publishedTime") or meta.get("article:published_time"),
            "sha256": hashlib.sha256(md.encode()).hexdigest()}


def cmd_search(args) -> None:
    queries = [q.strip() for q in Path(args.queries).read_text(encoding="utf-8").splitlines() if q.strip()]
    seen, rows = set(), []
    for q in queries:
        for hit in tavily_search(q, args.start_date, args.max_results):
            if hit["url"] not in seen:
                seen.add(hit["url"])
                rows.append(hit)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} unique URLs from {len(queries)} queries")


def cmd_fetch(args) -> None:
    urls = [json.loads(line)["url"] for line in Path(args.urls).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [u for u in urls if not (out / (hashlib.sha1(u.encode()).hexdigest() + ".json")).exists()]
    todo = todo[:args.limit] if args.limit else todo
    with ThreadPoolExecutor(args.workers) as pool:
        for page in pool.map(firecrawl_scrape, todo):
            (out / (hashlib.sha1(page["url"].encode()).hexdigest() + ".json")).write_text(
                json.dumps(page), encoding="utf-8")
    print(f"fetched {len(todo)} pages into {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--queries", required=True)
    s.add_argument("--start_date", default="2026-01-05", help="after the model's knowledge cutoff")
    s.add_argument("--max_results", type=int, default=20)
    s.add_argument("--out", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--urls", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    {"search": cmd_search, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
