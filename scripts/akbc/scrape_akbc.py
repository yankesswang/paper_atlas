#!/usr/bin/env python3
"""Scrape AKBC papers from DBLP toc XML -> per-year .bib + master CSV.

AKBC history:
  Workshop era (co-located under a host conference):
    2010  1st  @ ??? Grenoble      -- NOT in DBLP
    2012  2nd  @ NAACL-HLT          db/conf/naacl/naacl2012aw
    2013  3rd  @ CIKM               db/conf/cikm/akbc2013
    2014  4th  @ NIPS               -- NOT in DBLP
    2016  5th  @ NAACL-HLT          db/conf/akbc/akbc2016
    2017  6th  @ NIPS               db/conf/akbc/akbc2017
  Conference era (standalone):
    2019  1st Conference  Amherst   db/conf/akbc/akbc2019
    2020  2nd Conference  virtual   db/conf/akbc/akbc2020
    2021  3rd Conference  virtual   db/conf/akbc/akbc2021
    2022  4th Conference  London    db/conf/akbc/akbc2022
"""
import csv
import html
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

UA = "Mozilla/5.0 (research paper collector; contact yankesswang@gmail.com)"
BASE = "https://dblp.org/{key}.xml"
OUT = Path(__file__).resolve().parents[2]
BIB_DIR = OUT / "bib"
BIB_DIR.mkdir(exist_ok=True)

# year -> (dblp toc key, edition label, format, venue/location)
YEARS = {
    2012: ("db/conf/naacl/naacl2012aw", "2nd Workshop", "workshop", "NAACL-HLT, Montreal, Canada"),
    2013: ("db/conf/cikm/akbc2013",     "3rd Workshop", "workshop", "CIKM, San Francisco, USA"),
    2016: ("db/conf/akbc/akbc2016",     "5th Workshop", "workshop", "NAACL-HLT, San Diego, USA"),
    2017: ("db/conf/akbc/akbc2017",     "6th Workshop", "workshop", "NIPS, Long Beach, USA"),
    2019: ("db/conf/akbc/akbc2019",     "1st Conference", "conference", "Amherst, MA, USA"),
    2020: ("db/conf/akbc/akbc2020",     "2nd Conference", "conference", "Virtual"),
    2021: ("db/conf/akbc/akbc2021",     "3rd Conference", "conference", "Virtual"),
    2022: ("db/conf/akbc/akbc2022",     "4th Conference", "conference", "London, UK"),
}

# Years AKBC ran but DBLP has no archived proceedings toc:
MISSING = {
    2010: ("1st Workshop", "workshop", "Grenoble, France"),
    2014: ("4th Workshop", "workshop", "NIPS, Montreal, Canada"),
}


def fetch(key, retries=4):
    url = BASE.format(key=key)
    for attempt in range(retries):
        r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
        if r.status_code == 200:
            return r.text
        # 503 = DBLP rate limit; back off
        wait = 5 * (attempt + 1)
        print(f"  {url} -> {r.status_code}, retry in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}")


def text_of(el):
    return html.unescape("".join(el.itertext())).strip() if el is not None else ""


def bibkey(rec):
    return rec.get("key", "").split("/")[-1]


def parse_records(xml_text):
    """Return list of paper dicts from a DBLP toc XML."""
    root = ET.fromstring(xml_text)
    papers = []
    for rec in root.iter("inproceedings"):
        title = text_of(rec.find("title")).rstrip(".")
        authors = [text_of(a) for a in rec.findall("author")]
        ees = [text_of(e) for e in rec.findall("ee")]
        doi = ""
        pdf = ""
        for ee in ees:
            if "doi.org" in ee:
                doi = ee.replace("https://doi.org/", "")
            if ee.endswith(".pdf") or "openreview.net/pdf" in ee or "aclanthology" in ee or "openreview.net/forum" in ee:
                pdf = pdf or ee
        pdf = pdf or (ees[0] if ees else "")
        papers.append({
            "key": rec.get("key", ""),
            "bibkey": bibkey(rec),
            "title": title,
            "authors": authors,
            "doi": doi,
            "pdf": pdf,
            "ee": ees,
        })
    return papers


def bibtex_entry(p, year, booktitle):
    authors = " and ".join(p["authors"])
    lines = [f"@inproceedings{{DBLP:{p['key']},"]
    lines.append(f"  author    = {{{authors}}},")
    lines.append(f"  title     = {{{p['title']}}},")
    lines.append(f"  booktitle = {{{booktitle}}},")
    lines.append(f"  year      = {{{year}}},")
    if p["doi"]:
        lines.append(f"  doi       = {{{p['doi']}}},")
    if p["ee"]:
        lines.append(f"  url       = {{{p['ee'][0]}}},")
    lines.append(f"  biburl    = {{https://dblp.org/rec/{p['key']}.html}},")
    lines.append("}")
    return "\n".join(lines)


def main():
    master = []
    for year in sorted(YEARS):
        key, edition, fmt, venue = YEARS[year]
        print(f"[{year}] {edition} ({fmt}) @ {venue}")
        xml_text = fetch(key)
        papers = parse_records(xml_text)
        booktitle = f"AKBC {year} ({edition}, {venue})"
        # per-year bib
        bibpath = BIB_DIR / f"akbc{year}.bib"
        with open(bibpath, "w", encoding="utf-8") as f:
            f.write(f"% AKBC {year} — {edition} — {fmt} — {venue}\n")
            f.write(f"% DBLP toc: https://dblp.org/{key}.html\n")
            f.write(f"% {len(papers)} papers\n\n")
            for p in papers:
                f.write(bibtex_entry(p, year, booktitle) + "\n\n")
        print(f"    -> {len(papers)} papers -> {bibpath.name}")
        for p in papers:
            master.append({
                "year": year,
                "edition": edition,
                "format": fmt,
                "venue": venue,
                "title": p["title"],
                "authors": "; ".join(p["authors"]),
                "n_authors": len(p["authors"]),
                "doi": p["doi"],
                "pdf_url": p["pdf"],
                "dblp_key": p["key"],
                "ee_all": " | ".join(p["ee"]),
            })
        time.sleep(3)  # be polite to DBLP

    # note missing years in the CSV as informational rows
    for year in sorted(MISSING):
        edition, fmt, venue = MISSING[year]
        master.append({
            "year": year, "edition": edition, "format": fmt, "venue": venue,
            "title": "(NO DBLP PROCEEDINGS — informal workshop, not archived)",
            "authors": "", "n_authors": 0, "doi": "", "pdf_url": "",
            "dblp_key": "", "ee_all": "",
        })

    master.sort(key=lambda r: (r["year"], r["title"]))
    csvpath = OUT / "papers.csv"
    cols = ["year", "edition", "format", "venue", "title", "authors",
            "n_authors", "doi", "pdf_url", "dblp_key", "ee_all"]
    with open(csvpath, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(master)

    real = [r for r in master if r["dblp_key"]]
    print(f"\nMaster CSV: {csvpath} ({len(real)} papers across {len(YEARS)} years)")


if __name__ == "__main__":
    main()
