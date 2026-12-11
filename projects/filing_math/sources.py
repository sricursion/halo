"""Find and fetch fresh filing pages: Tavily search for URLs, Firecrawl scrape to markdown, every call in a usage ledger.

    python projects/filing_math/sources.py search --queries queries.txt --start_date 2026-01-05 --out urls.jsonl
    python projects/filing_math/sources.py select --urls urls.jsonl --per_issuer 3 --out picked.jsonl
    python projects/filing_math/sources.py fetch --urls urls.jsonl --out pages/ --limit 20

Keys come from TAVILY_API_KEY and FIRECRAWL_API_KEY; the ledger path from FILING_MATH_LEDGER.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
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
    for attempt in range(5):  # a dropped connection is retried; an HTTP error status is the caller's to handle
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError("unreachable")


def tavily_search(query: str, start_date: str, max_results: int) -> list[dict]:
    body = {"query": query, "max_results": max_results, "search_depth": "basic", "topic": "news",
            "include_domains": NEWSWIRES, "start_date": start_date}
    data = post_json("https://api.tavily.com/search", body, os.environ["TAVILY_API_KEY"])
    hits = data.get("results", [])
    record("tavily", "search", query=query, results=len(hits), credits=1)
    return [{"url": h["url"], "title": h.get("title", ""), "published": h.get("published_date"), "query": query}
            for h in hits]


def firecrawl_scrape(url: str, tries: int = 6) -> dict:
    """Scrape one page, waiting out rate limits (429) and server errors with backoff before giving up."""
    body = {"url": url, "formats": ["markdown"], "onlyMainContent": True}
    for attempt in range(tries):
        try:
            data = post_json("https://api.firecrawl.dev/v2/scrape", body, os.environ["FIRECRAWL_API_KEY"], timeout=180)
            break
        except urllib.error.HTTPError as e:
            record("firecrawl", "scrape", url=url, ok=False, status=e.code)
            if (e.code != 429 and e.code < 500) or attempt == tries - 1:
                return {"url": url, "ok": False, "status": e.code}
            time.sleep(float(e.headers.get("Retry-After") or 0) or 10 * 2 ** attempt)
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
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda q: tavily_search(q, args.start_date, args.max_results), queries))
    for hits in results:
        for hit in hits:
            if hit["url"] not in seen:
                seen.add(hit["url"])
                rows.append(hit)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} unique URLs from {len(queries)} queries")


_RESULTS_URL = re.compile(r"result|earnings|reports", re.I)
_NOT_RESULTS = re.compile(r"date-of|to-report|to-release|will-report|conference-call|webcast|/subject/|schedule|"
                          r"to-announce|to-host|preliminary|dividend", re.I)
_ISSUER = re.compile(r"^(.+?)\s+(?:reports|announces|posts|delivers|reported|releases)\b", re.I)


def issuer_name(title: str) -> str:
    """A rough issuer name from a release title, used only to spread the fetch over companies."""
    m = _ISSUER.match(title or "")
    name = (m.group(1) if m else title or "").lower()
    name = re.sub(r"\b(inc|corp|corporation|company|co|ltd|plc|holdings?|group|n\.?v|s\.?a)\b\.?", " ", name)
    return re.sub(r"[^a-z0-9]+", " ", name).strip()


def cmd_select(args) -> None:
    rows = [json.loads(line) for p in args.urls for line in Path(p).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    rows = [r for r in rows if _RESULTS_URL.search(r["url"]) and not _NOT_RESULTS.search(r["url"])]
    by_issuer: dict[str, list[dict]] = {}
    for r in {r["url"]: r for r in rows}.values():
        by_issuer.setdefault(issuer_name(r.get("title", "")), []).append(r)
    picked = [r for group in by_issuer.values() for r in group[:args.per_issuer]][:args.limit or None]
    Path(args.out).write_text("\n".join(json.dumps(r) for r in picked) + "\n", encoding="utf-8")
    print(f"{len(picked)} URLs from {len(by_issuer)} issuers")


def cmd_fetch(args) -> None:
    hits = {row["url"]: row for row in (json.loads(line) for line in
                                         Path(args.urls).read_text(encoding="utf-8").splitlines() if line.strip())}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    def fetched(url: str) -> bool:
        path = out / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("ok") is True

    todo = [u for u in hits if not fetched(u)]
    todo = todo[:args.limit] if args.limit else todo
    with ThreadPoolExecutor(args.workers) as pool:
        for page in pool.map(firecrawl_scrape, todo):
            hit = hits[page["url"]]
            page["published"] = page.get("published") or hit.get("published")
            page["title"] = page.get("title") or hit.get("title")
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
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", required=True)
    c = sub.add_parser("select")
    c.add_argument("--urls", nargs="+", required=True)
    c.add_argument("--per_issuer", type=int, default=3)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--out", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--urls", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    {"search": cmd_search, "select": cmd_select, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
