"""研究領域:在大主題(topic_areas)之上再加一層更大的分類,供主題關係網以「領域」為中心往外延伸。

大主題是互斥分割(每個子主題只屬於一個),同一個研究方向(例如 Agent)常散在好幾個大主題裡。
研究領域允許重疊:每個子主題屬於 1–2 個領域(第一個是主要領域),
讓「Agent」能收齊代理系統、代理安全、代理評測、代理強化學習等所有相關子主題。

輸出:topic_domains collection,_id = "domain:<scope>:<名稱>",欄位 name / summary / topics / primary / order;
另存 cache/topic_domains_<scope>.json。不改動 topics 與 topic_areas。

用法:
  python -m pipelines.knowledge.topic_domains [--scope emnlp2026]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from pipelines.paths import ROOT
from tagging.terms import TERM_RULE  # noqa: E402  技術術語保留英文,見 tagging/terms.py

DOMAIN_SYS = """你是研究領域策展人。給你一個會議的所有研究子主題(編號、名稱、篇數、所屬大主題、一句話說明),
請定出 8–12 個「研究領域」,讓讀者先選一個大方向,再看它底下有哪些子主題。

規則:
- 領域要比大主題更大、更好懂,是研究者平常會說的方向。例如「Agent」「檢索與知識」「推理」「評估與基準」
  「安全與對齊」「推論效率」「多模態」「多語言與文化」「人機互動與社會」「可解釋性」「訓練與學習方法」「垂直應用」。
  名稱用繁體中文或常見英文縮寫,2–8 字。
- 每個子主題必須放進 1–2 個領域;第一個是主要領域。只有在子主題明顯同時屬於兩個方向時才給第二個
  (例:「LLM 代理強化學習之獎勵設計」→ Agent、訓練與學習方法;「LLM 智能體安全風險評估」→ Agent、安全與對齊)。
- 名稱或內容是關於代理/智能體的子主題,一律把 Agent 列為其中一個領域。
- 每個領域至少 4 個子主題。
- why:一句話說明這個領域涵蓋什麼。
只輸出 JSON:{"domains":[{"name":"...","why":"..."}],"assign":[{"topic":編號,"domains":["主要領域名","次要領域名"]}]}"""
DOMAIN_SYS += TERM_RULE


def run(scope: str = "") -> dict:
    from rag.db import get_db
    from tagging import config
    from tagging.llm import chat_obj

    from pipelines.knowledge import topic_links

    db = get_db()
    scope = scope or topic_links.default_scope(db)
    area_name = {a["_id"]: a["name"] for a in db.topic_areas.find({"scope": scope}, {"name": 1})}
    topics = sorted(db.topics.find({"scope": scope}, {"name": 1, "summary": 1, "area": 1, "papers": 1}),
                    key=lambda t: (area_name.get(t.get("area"), "~"), t["name"]))
    lines = [f"[{i}] {t['name']}({len(t.get('papers') or [])} 篇;大主題:{area_name.get(t.get('area'), '未分')})\n"
             f"    {t.get('summary', '')[:120]}" for i, t in enumerate(topics, 1)]
    print(f"scope={scope} 子主題={len(topics)} 模型={config.CHAT_MODEL}", flush=True)
    out = chat_obj(DOMAIN_SYS, f"共 {len(topics)} 個子主題:\n\n" + "\n".join(lines), max_tokens=6000)

    names = [str(x.get("name") or "").strip() for x in out.get("domains") or [] if str(x.get("name") or "").strip()]
    why = {str(x.get("name") or "").strip(): str(x.get("why") or "").strip() for x in out.get("domains") or []}
    members: dict[str, list[str]] = {n: [] for n in names}
    primary: dict[str, list[str]] = {n: [] for n in names}
    missing = []
    seen = set()
    for a in out.get("assign") or []:
        try:
            t = topics[int(a.get("topic")) - 1]
        except (TypeError, ValueError, IndexError):
            continue
        ds = [d for d in (a.get("domains") or []) if d in members][:2]
        if not ds or t["_id"] in seen:
            continue
        seen.add(t["_id"])
        for k, dn in enumerate(ds):
            members[dn].append(t["_id"])
            if k == 0:
                primary[dn].append(t["_id"])
    missing = [t["name"] for t in topics if t["_id"] not in seen]

    now = datetime.now(timezone.utc)
    docs = [{"_id": f"domain:{scope}:{n}", "scope": scope, "name": n, "summary": why.get(n, ""),
             "topics": members[n], "primary": primary[n], "order": i, "model": config.CHAT_MODEL, "updated_at": now}
            for i, n in enumerate(sorted(names, key=lambda n: -len(members[n]))) if members[n]]
    db.topic_domains.delete_many({"scope": scope})
    if docs:
        db.topic_domains.insert_many(docs)
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    tname = {t["_id"]: t["name"] for t in topics}
    report = {"scope": scope, "created_at": now.isoformat(), "missing": missing,
              "domains": [{"name": d["name"], "summary": d["summary"],
                           "topics": [tname[x] + ("" if x in d["primary"] else "(次要)") for x in d["topics"]]} for d in docs]}
    (cache / f"topic_domains_{scope}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for d in report["domains"]:
        print(f"\n## {d['name']}({len(d['topics'])}):{d['summary']}\n   " + " | ".join(d["topics"]))
    if missing:
        print(f"\n!! 未分配 {len(missing)} 個:{missing}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", default="")
    a = ap.parse_args()
    run(a.scope)


if __name__ == "__main__":
    main()
