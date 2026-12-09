#!/usr/bin/env python3
"""Best-effort PDF download for AKBC papers based on papers.csv.

Strategy by host:
  aclanthology.org/<id>/   -> https://aclanthology.org/<id>.pdf        (reliable)
  openreview.net/forum?id  -> https://openreview.net/pdf?id=<id>       (browser hdrs)
  akbc.ws / www.akbc.ws    -> client-rendered OpenReview mirror; try to
                              recover an OpenReview id, else skip.
  doi.org/10.24432/...     -> DataCite repo landing, not a PDF; skip.

Writes PDFs to pdf/<year>/<dblp_bibkey>.pdf and updates a download log CSV.
"""
import csv
import re
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[2]
PDF_DIR = OUT / "pdf"
LOG = OUT / "pdf_download_log.csv"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/pdf,*/*",
}


def acl_pdf_url(u):
    m = re.search(r"aclanthology\.org/([A-Za-z0-9.\-]+?)/?$", u)
    return f"https://aclanthology.org/{m.group(1)}.pdf" if m else None


def openreview_id(*urls):
    for u in urls:
        m = re.search(r"[?&]id=([A-Za-z0-9_\-]+)", u)
        if m:
            return m.group(1)
    return None


def resolve(row):
    """Return (pdf_url, note) or (None, reason)."""
    ee = row["ee_all"]
    pdf = row["pdf_url"]
    # 1. aclanthology direct
    for u in (pdf, ee):
        if "aclanthology.org" in u:
            au = acl_pdf_url(u.split(" | ")[0] if " | " in u else u)
            if au:
                return au, "aclanthology"
    # 2. openreview forum -> pdf
    orid = openreview_id(pdf, *ee.split(" | "))
    if orid:
        return f"https://openreview.net/pdf?id={orid}", "openreview"
    if "openreview.net" in ee:
        return pdf, "openreview-direct"
    # 3. akbc.ws mirror (JS-rendered, no id in url) -> cannot resolve statically
    if "akbc.ws" in (pdf + ee):
        return None, "akbc.ws-js-only"
    # 4. doi datacite repo -> not a pdf
    if "doi.org" in pdf:
        return None, "doi-datacite-landing"
    return None, "no-pdf-source"


def download(url, dest):
    r = requests.get(url, headers=HEADERS, timeout=45, allow_redirects=True)
    ctype = r.headers.get("Content-Type", "")
    if r.status_code == 200 and ("pdf" in ctype or r.content[:4] == b"%PDF"):
        dest.write_bytes(r.content)
        return True, f"{len(r.content)} bytes"
    return False, f"http={r.status_code} type={ctype}"


def main():
    rows = [r for r in csv.DictReader(open(OUT / "papers.csv")) if r["dblp_key"]]
    log = []
    ok = skip = fail = 0
    for r in rows:
        year = r["year"]
        bib = r["dblp_key"].split("/")[-1]
        pdf_url, note = resolve(r)
        dest = PDF_DIR / year / f"{bib}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        status = note
        detail = ""
        if dest.exists():
            status, detail = "already", f"{dest.stat().st_size} bytes"
            ok += 1
        elif pdf_url is None:
            status = f"skip:{note}"
            skip += 1
        else:
            try:
                got, detail = download(pdf_url, dest)
                if got:
                    status, ok = f"ok:{note}", ok + 1
                else:
                    status, fail = f"fail:{note}", fail + 1
            except Exception as e:
                status, detail, fail = f"error:{note}", str(e)[:80], fail + 1
            time.sleep(1.5)
        print(f"[{year}] {bib:28s} {status:22s} {detail}  {r['title'][:40]}")
        log.append({"year": year, "bibkey": bib, "title": r["title"],
                    "pdf_url": pdf_url or "", "status": status, "detail": detail})

    with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["year", "bibkey", "title", "pdf_url", "status", "detail"])
        w.writeheader()
        w.writerows(log)
    print(f"\nDownloaded/present: {ok}  |  skipped: {skip}  |  failed: {fail}  |  total: {len(rows)}")
    print(f"Log: {LOG}")


if __name__ == "__main__":
    main()
