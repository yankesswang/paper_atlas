"""對抗式審稿與精準補丁模組（Adversarial Critic + Surgical Patcher）。

供 topic_agent.py（主題整合 Markdown）與 fusion_engine.py（四層問題融合 JSON）共用。

核心原則（借鏡 hyperresearch Step 12/14/15 與 unlazy Gate）：
1. 獨立審稿視角：專門挑出機器正則抓不到的四類品質問題——
   (a) 假洞見（僅把「A 做 X、B 做 Y，兩者互補」拼成一句空話，缺乏機制或交互作用）
   (b) 假衝突／漏條件（跨不同基準、模型規模或任務硬比，或單篇內部對照冒充跨論文衝突）
   (c) 遺漏反例（忽略輸入論文已報告的失敗模式、代價或負面結果）
   (d) 跨段重複與空泛包裝詞（同一組數字在多個非矩陣段落反覆出現）
2. 只做精準補丁（Patch, never regenerate）：
   - Markdown 模式只允許替換或刪除特定條目，絕不重寫整份筆記，且鎖死不可修改「## 方法路線」與既有的 [[連結]] 目標檔名。
   - JSON 模式只允許針對具名欄位（summary / relation / decision_rule / understanding / inference / hypothesis）做局部替換或刪除，且保留原 source_ids 與結構完整。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable

from tagging.terms import TERM_RULE

NUM_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(%|×|x|倍|分|點|pp)?")
WIKILINK_RE = re.compile(r"\[\[([^\]|\\]+)(?:\|[^\]]+)?\]\]")

BANNED_CLICHES = (
    "兩者互補",
    "有機結合",
    "多維度賦能",
    "全鏈路",
    "範式轉移",
    "深刻轉變",
    "顯著提升",
    "該過程涉及",
    "核心能力",
)

TOPIC_CRITIC_SYS = """你是嚴苛的學術主編，負責在主題整合筆記發布前做最後一次品質把關。
你會拿到「草稿筆記」與「各論文閱讀卡（含結果與限制）」，以及程式預先標記的疑似問題。

請只針對以下 4 類真正影響閱讀品質的缺陷提出**精準局部補丁（Surgical Patch）**：
1. **假洞見**：在「合看才得到的洞見」裡，只是把「A 做了 X、B 做了 Y，兩者互補」並排講一遍，沒有指出具體因果機制、瓶頸傳導或結合前提 → 改寫成具體機制，若硬掰不出真洞見則刪除該條（new 設為空字串）。
2. **假衝突／漏條件**：在「分歧與取捨」或「主要發現」裡，把完全不同任務/基準/模型規模的數字硬比優劣，或把各做各的互補工作寫成衝突 → 補清差異條件，或改寫為真實取捨。
3. **單篇重述冒充綜合**：在「主要發現」出現只講單一篇論文、跟「方法路線」重複的條目，且能跟另一篇合併對照 → 合併成跨論文結論或精簡。
4. **遺漏反例／空泛廢話**：忽略某篇論文已報告的明確限制或代價、或使用空泛包裝詞（如「兩者互補」「有機結合」「顯著提升（未帶數字）」）→ 補上具體代價/條件或改為直白工程表達。

嚴格規則（違反者補丁會被系統拒收）：
- 絕對不要修改「## 方法路線」與「## 從哪讀起」章節。
- `old` 必須一字不差地逐字摘自草稿（單一條列或單一句子），不可整段重寫。
- 必須保留原本正確的 `[[檔名|顯示名]]` 格式，不可發明不存在的連結或數字；所有數字必須來自草稿或提供的閱讀卡。
- 最多提出 6 個最有價值的補丁；若草稿已達高標準，回傳 `{"issues":[],"patches":[]}`。

只輸出合法 JSON：
{"issues":["簡述發現的問題"], "patches":[{"old":"草稿中的精確原文行或子句","new":"修正後文字（要刪除整條空洞條列則填 \"\"）","reason":"一句話說明修正理由"}]}"""
TOPIC_CRITIC_SYS += TERM_RULE


FUSION_CRITIC_SYS = """你是嚴苛的系統架構主編，負責在四層問題融合筆記發布前做品質審查與精準補丁。
你會拿到「研究問題」、「綜合矩陣」、「論證關係」、「整合結論（summary/decision_rules/current_understanding/inferences/hypotheses）」、「各論文主張與限制」，以及程式預先偵測到的「跨段重複數字」與「疑似單篇論證」。

請檢查以下 4 類問題並只針對有缺陷的欄位提出**精準局部補丁**：
1. **跨段車軲轆重複**：同一篇論文的同一組數字在「一句話」「速查規則」「現階段理解」「論證關係」「跨來源推論」重複出現 3 次以上 → 保留矩陣與最核心一處，其餘改為抽象決策條件或刪除重複敘述。
2. **單篇冒充跨來源**：在 `current_understanding` 或 `inferences` 裡只是單篇論文結果重抄（跟綜合矩陣完全重複）→ 改寫為跨來源綜合結論，或將冗餘條目 `action: "drop"`。
3. **假洞見／空泛包裝**：在 `inferences` 出現「A 與 B 互補」「需要綜合考量」等空話，或未說明具體機制與適用前提 → 改成有具體代價/條件/因果的工程判斷。
4. **遺漏反例／條件失真**：結論過度樂觀、未提某篇已證實的高昂代價（例如 4 倍成本、小模型失效、對抗脆弱）或把不同基準的數字直接比較 → 補上關鍵條件或代價。

嚴格規則：
- 只能修改下列 `target` 格式之一：
  - `"summary"`
  - `"relation:<id>:summary"` 或 `"relation:<id>:plain_takeaway"` 或 `"relation:<id>:so_what"`
  - `"decision_rule:<index>:why"` 或 `"decision_rule:<index>:do"`
  - `"understanding:<index>"`（可 `replace` 或 `drop`）
  - `"inference:<index>"`（可 `replace` 或 `drop`）
  - `"hypothesis:<index>"`
- `action` 必須是 `"replace"` 或 `"drop"`（`drop` 僅可用於 `understanding:<index>` 或 `inference:<index>`，且至少保留 1 條）。
- 嚴禁捏造未出現在輸入中的數字或模型名；所有數字必須來自輸入素材。
- 最多提出 8 個高價值補丁；若已足夠精煉，回傳 `{"issues":[],"patches":[]}`。

只輸出合法 JSON：
{"issues":["簡述問題"], "patches":[{"target":"understanding:0","action":"replace","new":"修正後文字","reason":"修正理由"}]}"""
FUSION_CRITIC_SYS += TERM_RULE


def _extract_nums(text: str) -> set[str]:
    clean = re.sub(r"\[\[[^\]]*\]\]", "", text or "")
    return {m.group(1) for m in NUM_RE.finditer(clean) if not re.fullmatch(r"[1-9]|20\d\d", m.group(1))}


def detect_markdown_hygiene_hints(md: str) -> list[str]:
    """確定性預檢 Markdown 草稿的重複數字、空泛詞與單篇引用，提供給 Critic 精準瞄準。"""
    hints: list[str] = []
    body_no_routes = re.sub(r"^## 方法路線.*?(?=^## |\Z)", "", md or "", flags=re.S | re.M)
    body_no_routes = re.sub(r"^## 從哪讀起.*?(?=^## |\Z)", "", body_no_routes, flags=re.S | re.M)

    # 1. 空泛詞偵測
    for phrase in BANNED_CLICHES:
        if phrase in body_no_routes:
            hints.append(f"出現禁用或空泛詞「{phrase}」，請改寫為具體機制或帶條件的數字描述。")

    # 2. 檢查「主要發現」「分歧與取捨」「合看才得到的洞見」裡的單篇條目
    for sec in ("主要發現", "分歧與取捨", "合看才得到的洞見"):
        m = re.search(rf"^## {sec}\s*\n(.*?)(?=^## |\Z)", body_no_routes, flags=re.S | re.M)
        if not m:
            continue
        single_count = 0
        for ln in m.group(1).splitlines():
            if not ln.lstrip().startswith(("-", "*")):
                continue
            links = set(WIKILINK_RE.findall(ln))
            if len(links) == 1:
                single_count += 1
        if single_count:
            hints.append(f"「## {sec}」有 {single_count} 條僅引用 1 篇論文，請確認是否為單篇重述或假分歧。")

    # 3. 同一數字跨多行反覆出現
    num_lines: Counter[str] = Counter()
    for ln in body_no_routes.splitlines():
        if ln.lstrip().startswith(("-", "*")):
            for n in _extract_nums(ln):
                num_lines[n] += 1
    repeated = [f"{n}(出現{c}次)" for n, c in num_lines.most_common(6) if c >= 3]
    if repeated:
        hints.append(f"以下數字在非路線段落反覆出現：{', '.join(repeated)}，請避免跨段重複車軲轆。")

    return hints


def apply_markdown_patches(
    md: str,
    patches: list[dict],
    allowed_stems: set[str],
    max_patches: int = 6,
) -> tuple[str, list[dict]]:
    """以工具級硬保護套用 Markdown Surgical Patches（鎖定不可動方法路線、不可造假連結、不可過度刪減）。"""
    if not patches:
        return md, []

    routes_match = re.search(r"^## 方法路線.*?(?=^## |\Z)", md, flags=re.S | re.M)
    routes_block = routes_match.group(0) if routes_match else ""

    applied: list[dict] = []
    cur = md
    for p in patches[:max_patches]:
        if not isinstance(p, dict):
            continue
        old = str(p.get("old") or "").strip()
        new = str(p.get("new") if p.get("new") is not None else "").strip()
        reason = str(p.get("reason") or "").strip()
        if not old or len(old) < 12:
            continue
        # 禁止改動標題行或方法路線區塊
        if old.startswith("## ") or old.startswith("### "):
            continue
        if routes_block and old in routes_block:
            continue
        if old not in cur:
            continue
        # 避免整塊覆寫（單個 patch 上限 600 字且不可跨 3 行以上）
        if len(old) > 600 or old.count("\n") > 2:
            continue
        if new:
            # 不可引入未知的 [[stem]]
            new_stems = set(WIKILINK_RE.findall(new))
            if allowed_stems and not new_stems.issubset(allowed_stems):
                continue
            updated = cur.replace(old, new, 1)
        else:
            # 只允許刪除單一條列（- 或 * 開頭），且該章節刪除後必須仍留有至少 1 條條列
            if not old.lstrip().startswith(("-", "*")):
                continue
            pos = cur.find(old)
            sec_start = cur.rfind("\n## ", 0, pos)
            sec_end = cur.find("\n## ", pos + len(old))
            sec_text = cur[sec_start if sec_start != -1 else 0 : sec_end if sec_end != -1 else len(cur)]
            bullets = [ln for ln in sec_text.splitlines() if ln.lstrip().startswith(("-", "*"))]
            if len(bullets) <= 1:
                continue
            updated = cur.replace(old + "\n", "", 1) if (old + "\n") in cur else cur.replace(old, "", 1)

        cur = updated
        applied.append({"old": old[:120], "new": new[:120], "reason": reason})

    cur = re.sub(r"\n{3,}", "\n\n", cur).strip()
    return cur, applied


def critique_topic_markdown(
    topic_name: str,
    md: str,
    paper_cards: list[dict],
    allowed_stems: set[str],
    llm_json_fn: Callable[[str, str, int], dict],
    force_llm: bool = False,
) -> tuple[str, dict]:
    """對 topic_agent 產出的 Markdown 執行對抗式審查與精準補丁。
    當確定性預檢零異常（hints 為空）且未設 force_llm 時直接快速通過，避免本地推理模型空轉耗時。"""
    hints = detect_markdown_hygiene_hints(md)
    if not hints and not force_llm:
        return md, {"hints": [], "issues": [], "proposed": 0, "applied": 0, "skipped": "no_hygiene_hints"}
    # 只送可修改的綜合章節給 Critic，排除「方法路線」「從哪讀起」「離群論文」，大幅節省 context 並避免推理超時
    review_md = re.sub(r"^## 方法路線.*?(?=^## |\Z)", "", md or "", flags=re.S | re.M)
    review_md = re.sub(r"^## 從哪讀起.*?(?=^## |\Z)", "", review_md, flags=re.S | re.M)
    review_md = re.sub(r"^## 關聯較弱.*?(?=^## |\Z)", "", review_md, flags=re.S | re.M).strip()
    if not review_md:
        return md, {"hints": hints, "issues": [], "proposed": 0, "applied": 0, "skipped": "empty_review_body"}
    cards_brief = "\n".join(
        f"- {c.get('title', '')[:45]} | 限制: {c.get('limits', '')[:100]}"
        for c in paper_cards[:15]
        if c.get("limits")
    )
    user = (
        f"子主題：{topic_name}\n\n"
        f"=== 程式預檢提示 ===\n" + ("\n".join(f"- {h}" for h in hints) or "（無預檢異常）") + "\n\n"
        f"=== 待審綜合章節 ===\n{review_md[:5000]}\n\n"
        f"=== 各論文主要限制 ===\n{cards_brief[:1800]}\n\n"
        "請簡短思考後直接輸出 JSON；若沒有明顯缺陷直接輸出 {\"issues\":[],\"patches\":[]}。"
    )
    try:
        res = llm_json_fn(TOPIC_CRITIC_SYS, user, 4500)
    except Exception as e:  # noqa: BLE001
        return md, {"hints": hints, "issues": [], "proposed": 0, "applied": 0, "error": str(e)[:120]}

    issues = [str(x).strip() for x in (res.get("issues") or []) if str(x).strip()] if isinstance(res, dict) else []
    patches = res.get("patches") if isinstance(res, dict) and isinstance(res.get("patches"), list) else []
    patched_md, applied = apply_markdown_patches(md, patches, allowed_stems)
    return patched_md, {
        "hints": hints,
        "issues": issues[:8],
        "proposed": len(patches),
        "applied": len(applied),
        "applied_reasons": [a["reason"] for a in applied if a.get("reason")],
    }


def detect_fusion_hygiene_hints(relations: list[dict], synthesis: dict) -> list[str]:
    """確定性預檢融合筆記中的跨段重複數字、空泛詞與單篇條目。"""
    hints: list[str] = []
    section_nums: dict[str, set[str]] = {
        "summary": _extract_nums(synthesis.get("summary") or ""),
        "decision_rules": set(),
        "current_understanding": set(),
        "relations": set(),
        "inferences": set(),
    }
    all_texts: list[str] = [synthesis.get("summary") or ""]

    for dr in synthesis.get("decision_rules") or []:
        t = f"{dr.get('when', '')} {dr.get('do', '')} {dr.get('why', '')}"
        section_nums["decision_rules"].update(_extract_nums(t))
        all_texts.append(t)

    single_u = 0
    for u in synthesis.get("current_understanding") or []:
        t = u.get("text") or ""
        section_nums["current_understanding"].update(_extract_nums(t))
        all_texts.append(t)
        if len(set(u.get("source_ids") or [])) < 2:
            single_u += 1
    if single_u:
        hints.append(f"current_understanding 有 {single_u} 條只引用 1 篇來源（疑似重複綜合矩陣的單篇摘要），建議合併成跨篇結論或精簡。")

    for r in relations or []:
        t = f"{r.get('plain_takeaway', '')} {r.get('summary', '')} {r.get('so_what', '')}"
        section_nums["relations"].update(_extract_nums(t))
        all_texts.append(t)

    for inf in synthesis.get("inferences") or []:
        t = inf.get("text") or ""
        section_nums["inferences"].update(_extract_nums(t))
        all_texts.append(t)

    # 統計哪些數字跨 ≥3 個非矩陣區塊重複出現
    appear: Counter[str] = Counter()
    for nums in section_nums.values():
        for n in nums:
            appear[n] += 1
    repeated = [f"{n}(跨{c}區)" for n, c in appear.most_common(6) if c >= 3]
    if repeated:
        hints.append(f"以下數字在非矩陣段落跨區重複出現：{', '.join(repeated)}，請只保留在最關鍵位置，其餘改為抽象條件避免車軲轆。")

    joined = "\n".join(all_texts)
    for phrase in BANNED_CLICHES:
        if phrase in joined:
            hints.append(f"出現禁用或空泛詞「{phrase}」，請改為具體機制、代價或條件判斷。")

    return hints


def apply_fusion_patches(
    relations: list[dict],
    synthesis: dict,
    patches: list[dict],
    max_patches: int = 8,
) -> list[dict]:
    """對 fusion_engine 的 relations 與 synthesis 執行安全 Surgical Patch（原地修改並回傳套用紀錄）。"""
    if not patches:
        return []

    rel_by_id = {str(r.get("id")): r for r in relations}
    applied: list[dict] = []
    drop_u: set[int] = set()
    drop_inf: set[int] = set()

    for p in patches[:max_patches]:
        if not isinstance(p, dict):
            continue
        target = str(p.get("target") or "").strip()
        action = str(p.get("action") or "replace").strip().lower()
        new = str(p.get("new") or "").strip()
        reason = str(p.get("reason") or "").strip()
        if not target:
            continue

        if target == "summary" and action == "replace" and new:
            synthesis["summary"] = new
            applied.append({"target": target, "action": action, "reason": reason})
            continue

        if target.startswith("relation:") and action == "replace" and new:
            parts = target.split(":", 2)
            if len(parts) == 3:
                _, rid, field = parts
                if rid in rel_by_id and field in ("summary", "plain_takeaway", "so_what"):
                    rel_by_id[rid][field] = new
                    applied.append({"target": target, "action": action, "reason": reason})
            continue

        if target.startswith("decision_rule:") and action == "replace" and new:
            parts = target.split(":", 2)
            if len(parts) == 3 and parts[1].isdigit() and parts[2] in ("when", "do", "why"):
                idx = int(parts[1])
                drs = synthesis.get("decision_rules") or []
                if 0 <= idx < len(drs):
                    drs[idx][parts[2]] = new
                    applied.append({"target": target, "action": action, "reason": reason})
            continue

        if target.startswith("understanding:"):
            idx_s = target.split(":", 1)[1]
            us = synthesis.get("current_understanding") or []
            if idx_s.isdigit():
                idx = int(idx_s)
                if 0 <= idx < len(us):
                    if action == "drop" and (len(us) - len(drop_u)) > 1:
                        drop_u.add(idx)
                        applied.append({"target": target, "action": "drop", "reason": reason})
                    elif action == "replace" and new:
                        us[idx]["text"] = new
                        applied.append({"target": target, "action": "replace", "reason": reason})
            continue

        if target.startswith("inference:"):
            idx_s = target.split(":", 1)[1]
            infs = synthesis.get("inferences") or []
            if idx_s.isdigit():
                idx = int(idx_s)
                if 0 <= idx < len(infs):
                    if action == "drop" and (len(infs) - len(drop_inf)) > 1:
                        drop_inf.add(idx)
                        applied.append({"target": target, "action": "drop", "reason": reason})
                    elif action == "replace" and new:
                        infs[idx]["text"] = new
                        applied.append({"target": target, "action": "replace", "reason": reason})
            continue

        if target.startswith("hypothesis:") and action == "replace" and new:
            idx_s = target.split(":", 1)[1]
            hyps = synthesis.get("hypotheses") or []
            if idx_s.isdigit():
                idx = int(idx_s)
                if 0 <= idx < len(hyps):
                    hyps[idx]["hypothesis"] = new
                    applied.append({"target": target, "action": "replace", "reason": reason})

    if drop_u:
        synthesis["current_understanding"] = [
            u for i, u in enumerate(synthesis.get("current_understanding") or []) if i not in drop_u
        ]
    if drop_inf:
        synthesis["inferences"] = [
            inf for i, inf in enumerate(synthesis.get("inferences") or []) if i not in drop_inf
        ]
    return applied


def critique_fusion_output(
    question: str,
    matrix: dict,
    relations: list[dict],
    synthesis: dict,
    claims_by_pid: dict[str, list[dict]],
    llm_json_fn: Callable[[str, str, int], dict],
    force_llm: bool = False,
) -> dict:
    """對 fusion_engine 的 relations 與 synthesis 執行精簡對抗式審查與精準補丁。
    當確定性預檢零異常（hints 為空）且未設 force_llm 時直接快速通過，避免本地推理模型空轉耗時。"""
    hints = detect_fusion_hygiene_hints(relations, synthesis)
    if not hints and not force_llm:
        return {"hints": [], "issues": [], "proposed": 0, "applied": 0, "skipped": "no_hygiene_hints"}
    # 僅傳入待審欄位與各論文簡短代價/限制（不重送整張大矩陣與完整主張），大幅壓低 prompt tokens 避免推理模型超時
    matrix_limits = {
        r.get("source_id"): str((r.get("cells") or {}).get("limits") or "")[:90]
        for r in (matrix.get("rows") or [])
        if r.get("source_id")
    }
    payload = {
        "research_question": question,
        "hygiene_hints": hints,
        "paper_limits": matrix_limits,
        "relations": [
            {
                "id": r.get("id"),
                "kind": r.get("kind"),
                "title": r.get("title"),
                "plain_takeaway": str(r.get("plain_takeaway") or "")[:90],
                "summary": str(r.get("summary") or "")[:180],
                "source_ids": r.get("source_ids"),
            }
            for r in relations
        ],
        "synthesis": {
            "summary": synthesis.get("summary"),
            "decision_rules": synthesis.get("decision_rules"),
            "current_understanding": synthesis.get("current_understanding"),
            "inferences": synthesis.get("inferences"),
            "hypotheses": [
                {"hypothesis": h.get("hypothesis"), "basis_sources": h.get("basis_sources")}
                for h in (synthesis.get("hypotheses") or [])
            ],
        },
        "note": "請精簡思考並直接輸出 JSON；若沒有明顯缺陷請輸出 {\"issues\":[],\"patches\":[]}。",
    }
    try:
        res = llm_json_fn(FUSION_CRITIC_SYS, json.dumps(payload, ensure_ascii=False)[:7500], 4500)
    except Exception as e:  # noqa: BLE001
        return {"hints": hints, "issues": [], "proposed": 0, "applied": 0, "error": str(e)[:120]}

    issues = [str(x).strip() for x in (res.get("issues") or []) if str(x).strip()] if isinstance(res, dict) else []
    patches = res.get("patches") if isinstance(res, dict) and isinstance(res.get("patches"), list) else []
    applied = apply_fusion_patches(relations, synthesis, patches)
    return {
        "hints": hints,
        "issues": issues[:8],
        "proposed": len(patches),
        "applied": len(applied),
        "applied_reasons": [a["reason"] for a in applied if a.get("reason")],
    }
