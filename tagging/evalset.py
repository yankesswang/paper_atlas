"""門檻校準用的人工標註集。

build:從遷移 dry run 的 forms(name+definition 向量)取 pair,分層抽樣:
  cos 分箱(0.95+ / 0.90 / 0.85 / 0.80 / 0.70 / 0.55)× 近鄰對
  + 跨語言對(中 vs 英)+ 縮寫對 + 字面相近但向量遠的對(lexical trap)
  同時算第二個 embedding 模型的 cos(預設 bge-m3)做比較;附 resolver 在 dry run 的判定。
  → tagging/eval/pairs_<ts>.csv,人工填 label 欄:
     same / narrower(a⊂b)/ broader(a⊃b)/ related / different;不確定留空(不計)
calibrate:讀標好的 CSV,對每個 embedding 模型掃門檻,
  選「預測 same 的 precision ≥ 目標(預設 0.99)且預測數 ≥ min_pred」的最小 cos;
  另報 LLM resolver 的 same precision / recall。--write 寫入 thresholds.json。
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np

from . import config
from .textnorm import is_acronym, lang_of, tokens

BINS = [(0.95, 1.01), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85), (0.70, 0.80), (0.55, 0.70)]
LABELS = ("same", "narrower", "broader", "related", "different")


def _load_report(report: Path):
    forms = [json.loads(ln) for ln in (report / "forms.jsonl").open()]
    vecs = np.load(report / "forms_vec.npy")
    mapping = {r["normalized"]: r for r in csv.DictReader((report / "mapping.csv").open())}
    return forms, vecs, mapping


def _resolved_tag(mapping: dict, k: str) -> str:
    r = mapping.get(k) or {}
    return r.get("new_tag") or (r.get("target") if r.get("action") == "reuse" else "") or ""


def build(report: Path, n_per_bin: int = 40, n_special: int = 30, alt_model: str | None =
          "text-embedding-bge-m3-embeddings", seed: int = 7) -> Path:
    rnd = random.Random(seed)
    forms, vecs, mapping = _load_report(report)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -1)
    nn = np.argsort(-sim, axis=1)[:, :15]          # 每個形式取前 15 近鄰當候選 pair
    pairs: dict[tuple[int, int], str] = {}

    def add(i: int, j: int, stratum: str) -> None:
        a, b = sorted((int(i), int(j)))
        pairs.setdefault((a, b), stratum)

    cand = [(i, int(j)) for i in range(len(forms)) for j in nn[i] if i < j]
    for lo, hi in BINS:
        pool = [p for p in cand if lo <= sim[p] < hi]
        for p in rnd.sample(pool, min(n_per_bin, len(pool))):
            add(*p, f"cos[{lo:.2f},{hi:.2f})")
    cross =[p for p in cand if {lang_of(forms[p[0]]["display"]), lang_of(forms[p[1]]["display"])} == {"zh", "en"}
             and sim[p] >= 0.7]
    for p in rnd.sample(cross, min(n_special, len(cross))):
        add(*p, "cross_lang")
    acr = [p for p in cand if (is_acronym(forms[p[0]]["display"]) or is_acronym(forms[p[1]]["display"]))
           and sim[p] >= 0.7]
    for p in rnd.sample(acr, min(n_special, len(acr))):
        add(*p, "acronym")
    # lexical trap:字面 token 高度重疊但向量不近(如 LoRA vs QLoRA、RAG vs GraphRAG)
    tok = [set(tokens(f["display"])) | set(tokens(f.get("canonical_en", ""))) for f in forms]
    trap = []
    for i in range(len(forms)):
        for j in rnd.sample(range(len(forms)), min(60, len(forms))):
            if i < j and tok[i] and tok[j]:
                jac = len(tok[i] & tok[j]) / len(tok[i] | tok[j])
                if jac >= 0.5 and sim[i, j] < 0.85:
                    trap.append((i, j))
    for p in rnd.sample(trap, min(n_special, len(trap))):
        add(*p, "lexical_trap")

    keys = list(pairs)
    alt = None
    if alt_model:
        from . import llm
        from .llm import tag_embed_text
        saved = config.EMB_MODEL
        try:
            config.EMB_MODEL = alt_model
            idx = sorted({i for p in keys for i in p})
            av = llm.embed([tag_embed_text(forms[i].get("canonical_zh", ""), forms[i].get("canonical_en", "")
                                           or forms[i]["display"], forms[i].get("definition", "")) for i in idx])
            alt = dict(zip(idx, av))
        finally:
            config.EMB_MODEL = saved

    out_dir = config.HERE / "eval"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / time.strftime("pairs_%Y%m%d_%H%M%S.csv")
    cols = ["pair_id", "stratum", "a", "a_type", "a_def", "b", "b_type", "b_def",
            "cos_primary", "cos_alt", "resolver_same", "label", "note"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for n, (i, j) in enumerate(sorted(keys, key=lambda p: -sim[p])):
            fa, fb = forms[i], forms[j]
            ta, tb = _resolved_tag(mapping, fa["normalized"]), _resolved_tag(mapping, fb["normalized"])
            w.writerow({"pair_id": n, "stratum": pairs[(i, j)],
                        "a": _disp(fa), "a_type": fa.get("type", ""), "a_def": fa.get("definition", ""),
                        "b": _disp(fb), "b_type": fb.get("type", ""), "b_def": fb.get("definition", ""),
                        "cos_primary": round(float(sim[i, j]), 4),
                        "cos_alt": round(float(alt[i] @ alt[j]), 4) if alt else "",
                        "resolver_same": int(bool(ta) and ta == tb), "label": "", "note": ""})
    meta = {"report": str(report), "primary_model": config.EMB_MODEL, "alt_model": alt_model,
            "pairs": len(keys), "strata": {s: list(pairs.values()).count(s) for s in set(pairs.values())}}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"-> {out}\n請在 label 欄填:{' / '.join(LABELS)}(不確定留空)")
    return out


def _disp(f: dict) -> str:
    names = [x for x in (f.get("canonical_zh"), f.get("canonical_en")) if x]
    s = " / ".join(names) or f["display"]
    return s if f["display"] in s else f"{s} 〔{f['display']}〕"


def calibrate(path: Path, target: float = 0.99, min_pred: int = 20, write: bool = False) -> dict:
    rows = [r for r in csv.DictReader(path.open()) if r["label"].strip() in LABELS]
    if not rows:
        raise SystemExit("沒有已標註的列(label 欄空)")
    y = np.array([r["label"].strip() == "same" for r in rows])
    acr = np.array([is_acronym(r["a"].split(" / ")[0]) or is_acronym(r["b"].split(" / ")[0]) for r in rows])
    res: dict = {"labeled": len(rows), "same": int(y.sum()), "models": {}}
    for col, name in (("cos_primary", config.EMB_MODEL), ("cos_alt", "alt")):
        if not rows[0].get(col):
            continue
        s = np.array([float(r[col]) for r in rows])
        sweep, best = [], None
        for th in np.round(np.arange(0.80, 0.995, 0.005), 3):
            pred = (s >= th) & ~acr                  # 縮寫永不靠向量自動合併
            npred = int(pred.sum())
            prec = float(y[pred].mean()) if npred else 1.0
            rec = float((pred & y).sum() / max(y.sum(), 1))
            sweep.append({"th": float(th), "pred": npred, "precision": round(prec, 4), "recall": round(rec, 4)})
            if best is None and npred >= min_pred and prec >= target:
                best = float(th)
        res["models"][name] = {"auto_same_cos": best, "sweep": sweep}
        print(f"\n[{name}] 目標 precision ≥ {target}、預測 ≥ {min_pred}:auto_same_cos = {best}")
        for r in sweep[::4]:
            print(f"  th={r['th']:.3f} pred={r['pred']:4d} P={r['precision']:.3f} R={r['recall']:.3f}")
    rs = np.array([r["resolver_same"] == "1" for r in rows])
    if rs.any():
        res["resolver"] = {"same_precision": round(float(y[rs].mean()), 4),
                           "same_recall": round(float((rs & y).sum() / max(y.sum(), 1)), 4)}
        print(f"\n[resolver dry run] same precision={res['resolver']['same_precision']}"
              f" recall={res['resolver']['same_recall']}")
    if write:
        best = res["models"].get(config.EMB_MODEL, {}).get("auto_same_cos")
        t = config.thresholds()
        t.update({"auto_same_cos": best, "calibrated": True,
                  "calibration": {"file": str(path), "target_precision": target, "labeled": len(rows),
                                  "emb_model": config.EMB_MODEL, "emb_version": config.EMB_VERSION,
                                  "at": time.strftime("%Y-%m-%d %H:%M")}})
        config.THRESHOLDS_PATH.write_text(json.dumps(t, ensure_ascii=False, indent=2))
        print(f"-> {config.THRESHOLDS_PATH}(auto_same_cos={best})")
    return res
