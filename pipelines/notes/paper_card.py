"""通用科普「一圖看懂論文」生成器（GCC 27B 抽白話故事 JSON + GCC MiniMax H3 純概念插圖 + Playwright 16:9 渲染）。

設計原則：
  - 假設讀者不是該領域專家，10 秒內看懂「在做什麼 → 怎麼運作 → 為什麼以前做不到 → 有什麼用」。
  - 禁止堆疊未解釋的英文縮寫與數據集代號，全部轉成白話。
  - MiniMax H3 只畫純視覺概念插圖（無文字），所有文字與排版交給 HTML 2x Retina 渲染，零亂碼。
"""
from __future__ import annotations

import base64
import html as H
import json
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

from pipelines import cloud_llm

CARD_SPEC_SYS = """你是科普視覺編輯。請將這篇論文濃縮成「非該領域專家也能 10 秒看懂」的資訊圖 JSON。

嚴格規則：
1. 全面使用台灣繁體中文（影片、資訊、資料集、雜訊、解析度），禁止簡體字。
2. 禁止直接丟出未解釋的領域縮寫（如 sMRI、fMRI、GQA、KV-cache、ABIDE、RULER 等），一律翻譯成白話概念。
3. 每個欄位必須極度精簡（寧短勿長，確保排版絕不爆框）。
4. 只輸出合法 JSON，不要任何 markdown 圍欄或前後說明。

JSON 格式如下：
{
  "hook_plain": "一句大白話講清楚這篇論文在做什麼（18-28字，例如：給 AI 看一小段大腦活動，它就能往後「續拍」出 10 倍長的未來大腦影片）",
  "hero_metric_num": "最有感的一個數字（≤8字，如 91.2% 或 2.6× 加速）",
  "hero_metric_label": "該數字的白話意思（≤12字，如 預測與真人腦活動相似度）",
  "inputs": [
    {"icon": "單一emoji", "title": "輸入1白話名（≤12字）", "desc": "一句白話（≤18字）"},
    {"icon": "單一emoji", "title": "輸入2白話名（≤12字）", "desc": "一句白話（≤18字）"},
    {"icon": "單一emoji", "title": "輸入3白話名（≤12字）", "desc": "一句白話（≤18字）"}
  ],
  "engine_name": "方法簡稱 + 模擬/推理引擎（≤14字）",
  "engine_desc": "用一句白話講核心運作方式（≤28字）",
  "flow_title": "右側流程區小標（≤24字）",
  "flow_steps": [
    {"tag": "步驟標籤(≤5字)", "big": "核心詞(≤7字)", "sub": "短說明(≤8字)"},
    {"tag": "...", "big": "...", "sub": "..."},
    {"tag": "...", "big": "...", "sub": "..."},
    {"tag": "...", "big": "...", "sub": "..."},
    {"tag": "...", "big": "...", "sub": "..."}
  ],
  "highlights": [
    {"big": "亮點數字1(≤6字)", "title": "白話標題(≤14字)", "sub": "短說明(≤18字)"},
    {"big": "亮點數字2(≤6字)", "title": "白話標題(≤14字)", "sub": "短說明(≤18字)"}
  ],
  "metaphor_title": "為什麼以前做不到？用「生活比喻」一秒看懂（≤24字）",
  "old_title": "✕ 以前的 AI（白話比喻，≤16字）",
  "old_desc": "舊做法的本質問題（≤32字）",
  "old_result": "結果：一句白話後果（≤24字）",
  "new_title": "✓ 本論文做法（白話比喻，≤16字）",
  "new_desc": "新做法的關鍵突破（≤32字）",
  "new_result": "結果：一句白話改善（≤24字）",
  "impacts": [
    {"title": "① 實際用處1（≤12字）", "desc": "白話說明（≤34字）", "num": "一句有感數字（≤14字）"},
    {"title": "② 實際用處2（≤12字）", "desc": "白話說明（≤34字）", "num": "一句有感數字（≤14字）"},
    {"title": "③ 實際用處3（≤12字）", "desc": "白話說明（≤34字）", "num": "一句有感數字（≤14字）"}
  ],
  "knowledge_points": [
    {"tag": "關鍵機制(≤5字)", "title": "本論文核心概念1（≤13字）", "desc": "白話講清這篇獨有的技術/機制與具體數字（≤34字）"},
    {"tag": "訓練技巧(≤5字)", "title": "本論文核心概念2（≤13字）", "desc": "白話講清這篇怎麼訓練或優化（≤34字）"},
    {"tag": "關鍵發現(≤5字)", "title": "本論文核心概念3（≤13字）", "desc": "白話講清消融實驗或反直覺發現（≤34字）"},
    {"tag": "實務細節(≤5字)", "title": "本論文核心概念4（≤13字）", "desc": "白話講清落地細節、速度、成本或限制（≤34字）"}
  ],
  "hero_image_prompt": "English prompt for a clean, minimalist Nature-journal-style 3D editorial scientific illustration on a PURE SOLID WHITE background (#FFFFFF) visually symbolizing this paper's core concept. Must end with: 'completely text-free, no letters, no labels, no numbers, centered composition'."
}"""

TEMPLATE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: #F6F7FB;
    --surface: #FFFFFF;
    --ink: #0F172A;
    --muted: #475569;
    --line: #E2E8F0;
    --navy: #0F2547;
    --teal: #0D9488;
    --coral: #EA580C;
  }
  html, body {
    width: 1600px; height: 920px; overflow: hidden;
    background: var(--bg); color: var(--ink);
    font-family: "Noto Sans CJK TC", "Noto Sans CJK HK", "Inter", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .page {
    width: 1600px; height: 920px;
    padding: 22px 34px 20px;
    display: flex; flex-direction: column; gap: 14px;
  }
  .header {
    background: linear-gradient(120deg, #0F2547 0%, #163A6B 65%, #0F766E 100%);
    color: #fff; border-radius: 16px; padding: 18px 26px;
    display: flex; align-items: center; justify-content: space-between; gap: 24px;
  }
  .h-left { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
  .h-top { display: flex; align-items: center; gap: 10px; }
  .pill {
    background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28);
    color: #E0F2FE; font-size: 12.5px; font-weight: 800; letter-spacing: 0.08em;
    padding: 3px 10px; border-radius: 99px; white-space: nowrap;
  }
  .h-en { font-size: 13px; color: #CBD5E1; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hook { font-size: 26px; font-weight: 900; line-height: 1.25; letter-spacing: -0.01em; }
  .h-badge {
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 12px; padding: 11px 18px; text-align: center; flex-shrink: 0;
  }
  .h-badge-n { font-size: 27px; font-weight: 900; color: #5EEAD4; line-height: 1.05; }
  .h-badge-l { font-size: 12.5px; color: #E2E8F0; font-weight: 700; margin-top: 4px; }

  .story {
    background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
    padding: 18px 24px;
    display: grid; grid-template-columns: 330px 42px 305px 42px 1fr;
    align-items: center; gap: 8px;
    box-shadow: 0 2px 12px rgba(15,23,42,0.04);
  }
  .col-label {
    font-size: 13px; font-weight: 800; letter-spacing: 0.05em;
    color: var(--teal); margin-bottom: 10px;
  }
  .inputs { display: flex; flex-direction: column; gap: 10px; }
  .in-card {
    display: flex; align-items: center; gap: 12px;
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 12px; padding: 10px 13px;
  }
  .in-card.key { background: #EFF6FF; border-color: #93C5FD; }
  .in-ico {
    width: 40px; height: 40px; border-radius: 10px; background: #fff; border: 1px solid #E2E8F0;
    display: flex; align-items: center; justify-content: center; font-size: 21px; flex-shrink: 0;
  }
  .in-t { font-size: 14.5px; font-weight: 900; color: var(--navy); }
  .in-s { font-size: 12px; color: var(--muted); font-weight: 600; margin-top: 2px; line-height: 1.3; }
  .big-arrow { display: flex; align-items: center; justify-content: center; }

  .engine {
    display: flex; flex-direction: column; align-items: center; text-align: center;
    background: radial-gradient(circle at 50% 45%, #F0FDFA 0%, #FFFFFF 70%);
    border: 2px solid #99F6E4; border-radius: 16px; padding: 12px 14px;
  }
  .engine img { width: 230px; height: 230px; object-fit: contain; margin: -6px 0; }
  .engine-name { font-size: 16.5px; font-weight: 900; color: var(--navy); margin-top: 2px; }
  .engine-desc { font-size: 12.5px; color: var(--teal); font-weight: 700; margin-top: 4px; line-height: 1.35; }

  .output-col { display: flex; flex-direction: column; gap: 12px; padding-left: 4px; }
  .filmstrip { background: #0F172A; border-radius: 14px; padding: 13px 15px; color: #fff; }
  .sprockets { display: flex; justify-content: space-between; margin-bottom: 9px; opacity: 0.45; }
  .sprockets.bot { margin-top: 9px; margin-bottom: 0; }
  .sp { width: 16px; height: 6px; border-radius: 2px; background: #94A3B8; }
  .frames { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; align-items: stretch; }
  .frame {
    border-radius: 8px; padding: 12px 6px; text-align: center;
    display: flex; flex-direction: column; justify-content: center; gap: 4px;
  }
  .f0 { background: #1E3A8A; border: 2px solid #60A5FA; }
  .f1 { background: #115E59; border: 1.5px solid #2DD4BF; }
  .f2 { background: #0F766E; border: 1.5px solid #2DD4BF; }
  .f3 { background: #0D9488; border: 1.5px solid #5EEAD4; }
  .f4 { background: #C2410C; border: 2px solid #FDBA74; }
  .f-tag { font-size: 11px; font-weight: 800; opacity: 0.85; }
  .f-num { font-size: 15px; font-weight: 900; line-height: 1.15; }
  .f-note { font-size: 11px; opacity: 0.9; font-weight: 600; }

  .out-summary { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .out-stat {
    background: #F8FAFC; border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 14px; display: flex; align-items: center; gap: 12px;
  }
  .os-big { font-size: 22px; font-weight: 900; color: var(--teal); line-height: 1; white-space: nowrap; }
  .os-big.coral { color: var(--coral); }
  .os-txt { font-size: 13px; font-weight: 800; color: var(--ink); line-height: 1.25; }
  .os-sub { font-size: 11.5px; color: var(--muted); font-weight: 600; margin-top: 2px; }

  .bottom { display: grid; grid-template-columns: 0.92fr 1.08fr; gap: 16px; flex: 1; min-height: 0; }
  .card {
    background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
    padding: 16px 20px; display: flex; flex-direction: column; gap: 12px;
    box-shadow: 0 2px 12px rgba(15,23,42,0.04);
  }
  .c-head { font-size: 16.5px; font-weight: 900; color: var(--navy); display: flex; justify-content: space-between; align-items: center; }
  .c-hint { font-size: 12.5px; color: var(--muted); font-weight: 600; }

  .vs-rows { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; flex: 1; }
  .vs-card { border-radius: 12px; padding: 14px 16px; display: flex; flex-direction: column; justify-content: space-between; gap: 10px; }
  .vs-bad { background: #F8FAFC; border: 1.5px solid #CBD5E1; }
  .vs-good { background: #ECFDF5; border: 2px solid #0D9488; }
  .vs-title { font-size: 15.5px; font-weight: 900; }
  .vs-bad .vs-title { color: #475569; }
  .vs-good .vs-title { color: #0F766E; }
  .vs-metaphor { font-size: 14px; font-weight: 700; color: var(--ink); line-height: 1.5; }
  .vs-result { font-size: 13px; font-weight: 800; padding: 8px 11px; border-radius: 8px; line-height: 1.35; }
  .vs-bad .vs-result { background: #E2E8F0; color: #334155; }
  .vs-good .vs-result { background: #CCFBF1; color: #115E59; }

  .impacts { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; flex: 1; }
  .imp {
    background: #F8FAFC; border: 1px solid var(--line); border-top: 4px solid var(--navy);
    border-radius: 12px; padding: 14px 15px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 10px;
  }
  .imp.t1 { border-top-color: var(--teal); }
  .imp.t2 { border-top-color: var(--coral); }
  .imp-title { font-size: 15px; font-weight: 900; color: var(--navy); line-height: 1.3; margin-bottom: 5px; }
  .imp-desc { font-size: 13.5px; color: var(--muted); font-weight: 600; line-height: 1.48; }
  .imp-num {
    background: #fff; border: 1.5px solid var(--line); border-radius: 8px;
    padding: 8px 10px; font-size: 14px; font-weight: 900; color: var(--teal); text-align: center;
  }
  .imp.t2 .imp-num { color: var(--coral); }

  /* Row 3: 4 Paper-Specific Knowledge Points */
  .kp-wrap {
    background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
    padding: 13px 18px 15px; display: flex; flex-direction: column; gap: 10px;
    box-shadow: 0 2px 12px rgba(15,23,42,0.04);
  }
  .kp-head {
    font-size: 15px; font-weight: 900; color: var(--navy);
    display: flex; align-items: center; justify-content: space-between;
  }
  .kp-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .kp-item {
    background: #F8FAFC; border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 13px; display: flex; flex-direction: column; gap: 5px;
  }
  .kp-top { display: flex; align-items: center; gap: 7px; }
  .kp-tag {
    font-size: 11px; font-weight: 800; padding: 2px 7px; border-radius: 5px;
    white-space: nowrap; flex-shrink: 0;
  }
  .kp-item.k0 .kp-tag { background: #E0E7FF; color: #3730A3; }
  .kp-item.k1 .kp-tag { background: #CCFBF1; color: #0F766E; }
  .kp-item.k2 .kp-tag { background: #FFEDD5; color: #C2410C; }
  .kp-item.k3 .kp-tag { background: #FEF3C7; color: #92400E; }
  .kp-t { font-size: 13.8px; font-weight: 900; color: var(--navy); line-height: 1.25; }
  .kp-d { font-size: 12.4px; font-weight: 600; color: var(--muted); line-height: 1.42; }
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div class="h-left">
      <div class="h-top">
        <span class="pill">{{venue}}</span>
        <span class="h-en">{{title}}</span>
      </div>
      <div class="hook">{{hook_plain}}</div>
    </div>
    <div class="h-badge">
      <div class="h-badge-n">{{hero_metric_num}}</div>
      <div class="h-badge-l">{{hero_metric_label}}</div>
    </div>
  </div>

  <div class="story">
    <div>
      <div class="col-label">STEP 1 · 給 AI 看這些資訊</div>
      <div class="inputs">{{inputs_html}}</div>
    </div>
    <div class="big-arrow">
      <svg width="36" height="36" viewBox="0 0 38 38"><path d="M4 19 H28 M21 11 L30 19 L21 27" fill="none" stroke="#0F2547" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>
    <div class="engine">
      {{hero_img_html}}
      <div class="engine-name">{{engine_name}}</div>
      <div class="engine-desc">{{engine_desc}}</div>
    </div>
    <div class="big-arrow">
      <svg width="36" height="36" viewBox="0 0 38 38"><path d="M4 19 H28 M21 11 L30 19 L21 27" fill="none" stroke="#0D9488" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>
    <div class="output-col">
      <div class="col-label">STEP 2 · {{flow_title}}</div>
      <div class="filmstrip">
        <div class="sprockets"><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span></div>
        <div class="frames">{{frames_html}}</div>
        <div class="sprockets bot"><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span><span class="sp"></span></div>
      </div>
      <div class="out-summary">{{highlights_html}}</div>
    </div>
  </div>

  <div class="bottom">
    <div class="card">
      <div class="c-head"><span>{{metaphor_title}}</span><span class="c-hint">關鍵突破</span></div>
      <div class="vs-rows">
        <div class="vs-card vs-bad">
          <div class="vs-title">{{old_title}}</div>
          <div class="vs-metaphor">{{old_desc}}</div>
          <div class="vs-result">{{old_result}}</div>
        </div>
        <div class="vs-card vs-good">
          <div class="vs-title">{{new_title}}</div>
          <div class="vs-metaphor">{{new_desc}}</div>
          <div class="vs-result">{{new_result}}</div>
        </div>
      </div>
    </div>
    <div class="card">
      <div class="c-head"><span>做出來能幹嘛？3 個實際用處</span><span class="c-hint">白話成果</span></div>
      <div class="impacts">{{impacts_html}}</div>
    </div>
  </div>

  <div class="kp-wrap">
    <div class="kp-head">
      <span>📚 讀完這篇必記的 4 個核心知識點</span>
      <span class="c-hint">機制 · 訓練 · 消融發現 · 實務細節</span>
    </div>
    <div class="kp-grid">{{kp_html}}</div>
  </div>
</div>
</body>
</html>
"""


def _post_json(url: str, body: dict, timeout: int = 300, token: str = "") -> dict:
    headers = {
        "Content-Type": "application/json",
        "X-GCC-Source": "paper-atlas-notes",
        "X-GCC-Priority": os.environ.get("GCC_PRIORITY", "10"),
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(url, data=json.dumps(body).encode(), headers=headers)
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _gcc_generate_hero(gcc_base: str, prompt: str, token: str = "",
                       model: str = "comfyui:minimax_h3_image_pruned_int8_convrot.safetensors") -> bytes | None:
    """透過 GCC /api/v1/jobs (task_type=image_generate, model_type=diffusion) 生成 ComfyUI 純概念插圖。"""
    base = gcc_base.rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "X-GCC-Source": "paper-atlas-notes",
        "X-GCC-Priority": os.environ.get("GCC_PRIORITY", "10"),
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        job = _post_json(f"{base}/api/jobs", {
            "task_type": "image_generate",
            "name": "Paper Overview Hero",
            "model": model,
            "prompt": prompt,
            "negative_prompt": "text, words, letters, numbers, labels, watermark, signature, frame, border, dark background",
            "width": 768, "height": 768, "steps": 20, "cfg": 7.0, "batch_size": 1,
            "preferred_node_id": "emily-pc",
            "source": "paper_pipeline",
        }, timeout=30, token=token)
        jid = job.get("id")
        if not jid:
            return None
        deadline = time.time() + 180
        while time.time() < deadline:
            time.sleep(2.5)
            req = Request(f"{base}/api/v1/jobs/{jid}", headers=headers)
            with urlopen(req, timeout=15) as r:
                st = json.load(r)
            if st.get("status") == "completed":
                imgs = (st.get("result") or {}).get("images") or []
                if imgs and imgs[0].get("artifact_id"):
                    aid = imgs[0]["artifact_id"]
                    areq = Request(f"{base}/api/v1/artifacts/{aid}", headers=headers)
                    with urlopen(areq, timeout=30) as ar:
                        return ar.read()
                return None
            if st.get("status") in ("failed", "cancelled"):
                print(f"  .. hero job {st.get('status')}: {str(st.get('error'))[:120]}")
                return None
    except Exception as e:  # noqa: BLE001
        print(f"  .. hero image skip: {str(e)[:80]}")
    return None


def _render_html(spec: dict, venue: str, title: str, hero_png: bytes | None) -> str:
    esc = H.escape
    inputs_html = ""
    for i, it in enumerate((spec.get("inputs") or [])[:3]):
        cls = "in-card key" if i == 0 else "in-card"
        inputs_html += (
            f'<div class="{cls}"><div class="in-ico">{esc(str(it.get("icon", "📄")))}</div>'
            f'<div><div class="in-t">{esc(str(it.get("title", "")))}</div>'
            f'<div class="in-s">{esc(str(it.get("desc", "")))}</div></div></div>'
        )
    frames_html = ""
    for i, st in enumerate((spec.get("flow_steps") or [])[:5]):
        frames_html += (
            f'<div class="frame f{i}"><div class="f-tag">{esc(str(st.get("tag", "")))}</div>'
            f'<div class="f-num">{esc(str(st.get("big", "")))}</div>'
            f'<div class="f-note">{esc(str(st.get("sub", "")))}</div></div>'
        )
    highlights_html = ""
    for i, hi in enumerate((spec.get("highlights") or [])[:2]):
        bcls = "os-big coral" if i == 1 else "os-big"
        highlights_html += (
            f'<div class="out-stat"><div class="{bcls}">{esc(str(hi.get("big", "")))}</div>'
            f'<div><div class="os-txt">{esc(str(hi.get("title", "")))}</div>'
            f'<div class="os-sub">{esc(str(hi.get("sub", "")))}</div></div></div>'
        )
    impacts_html = ""
    for i, im in enumerate((spec.get("impacts") or [])[:3]):
        impacts_html += (
            f'<div class="imp t{i}"><div><div class="imp-title">{esc(str(im.get("title", "")))}</div>'
            f'<div class="imp-desc">{esc(str(im.get("desc", "")))}</div></div>'
            f'<div class="imp-num">{esc(str(im.get("num", "")))}</div></div>'
        )
    kp_html = "".join(
        f'<div class="kp-item k{i}">'
        f'<div class="kp-top"><span class="kp-tag">{esc(str(it.get("tag", "知識點")))}</span>'
        f'<span class="kp-t">{esc(str(it.get("title", "")))}</span></div>'
        f'<div class="kp-d">{esc(str(it.get("desc", "")))}</div></div>'
        for i, it in enumerate((spec.get("knowledge_points") or [])[:4])
    )
    if hero_png:
        b64 = base64.b64encode(hero_png).decode()
        hero_img_html = f'<img src="data:image/png;base64,{b64}" />'
    else:
        hero_img_html = '<div style="font-size:84px;line-height:1.4;margin:28px 0">🧠</div>'

    out = TEMPLATE
    for k, v in {
        "{{venue}}": esc(venue.upper()),
        "{{title}}": esc(title),
        "{{hook_plain}}": esc(str(spec.get("hook_plain", ""))),
        "{{hero_metric_num}}": esc(str(spec.get("hero_metric_num", ""))),
        "{{hero_metric_label}}": esc(str(spec.get("hero_metric_label", ""))),
        "{{inputs_html}}": inputs_html,
        "{{hero_img_html}}": hero_img_html,
        "{{engine_name}}": esc(str(spec.get("engine_name", ""))),
        "{{engine_desc}}": esc(str(spec.get("engine_desc", ""))),
        "{{flow_title}}": esc(str(spec.get("flow_title", ""))),
        "{{frames_html}}": frames_html,
        "{{highlights_html}}": highlights_html,
        "{{metaphor_title}}": esc(str(spec.get("metaphor_title", ""))),
        "{{old_title}}": esc(str(spec.get("old_title", ""))),
        "{{old_desc}}": esc(str(spec.get("old_desc", ""))),
        "{{old_result}}": esc(str(spec.get("old_result", ""))),
        "{{new_title}}": esc(str(spec.get("new_title", ""))),
        "{{new_desc}}": esc(str(spec.get("new_desc", ""))),
        "{{new_result}}": esc(str(spec.get("new_result", ""))),
        "{{impacts_html}}": impacts_html,
        "{{kp_html}}": kp_html,
    }.items():
        out = out.replace(k, v)
    return out


def render_png(html_str: str, scale: int = 2) -> bytes:
    from playwright.sync_api import sync_playwright

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html_str)
        tmp_html = Path(tf.name)
    tmp_png = tmp_html.with_suffix(".png")
    try:
        with sync_playwright() as p:
            exe = next((c for c in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/snap/bin/chromium")
                        if Path(c).exists()), None)
            browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
            page = browser.new_page(viewport={"width": 1600, "height": 920}, device_scale_factor=scale)
            page.goto(f"file://{tmp_html}", wait_until="networkidle")
            page.screenshot(path=str(tmp_png), type="png")
            browser.close()
        return tmp_png.read_bytes()
    finally:
        tmp_html.unlink(missing_ok=True)
        tmp_png.unlink(missing_ok=True)


def generate_overview_card(note_md: str, title: str, venue: str,
                           chat_api: str, chat_model: str,
                           gcc_url: str = "http://127.0.0.1:8088",
                           reasoning_effort: str = "off") -> bytes | None:
    """從筆記正文自動產出「一圖看懂」PNG bytes（失敗回傳 None，不中斷筆記生成）。"""
    token = os.environ.get("TAG_CHAT_API_TOKEN", "")
    try:
        body = {
            "model": chat_model,
            "temperature": 0.2,
            "max_tokens": 1800,
            "messages": [
                {"role": "system", "content": CARD_SPEC_SYS},
                {"role": "user", "content": f"Title: {title}\nVenue: {venue}\n\nNote:\n{note_md[:9000]}"},
            ],
        }
        if reasoning_effort and ":18089" not in chat_api:
            body["reasoning_effort"] = reasoning_effort
        if cloud_llm.split(chat_model):
            resp = cloud_llm.complete(body, timeout=180)
        else:
            resp = _post_json(f"{chat_api.rstrip('/')}/chat/completions", body, timeout=180, token=token)
        raw = (resp["choices"][0]["message"].get("content") or "").strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        spec = json.loads(m.group(0))
        hero_png = None
        if gcc_url and spec.get("hero_image_prompt"):
            hero_png = _gcc_generate_hero(gcc_url, spec["hero_image_prompt"], token=token)
        html_str = _render_html(spec, venue=venue, title=title, hero_png=hero_png)
        return render_png(html_str)
    except Exception as e:  # noqa: BLE001
        print(f"  .. overview card skip: {str(e)[:90]}")
        return None
