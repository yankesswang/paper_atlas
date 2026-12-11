"""全庫統一大類(papers.category):12 個寬類別,取代各會議不一致的官方 topic 做篩選。

不用 LLM(本地 4B 太慢且常爆 context),三段式:
  1. 官方 topic 明確 → 規則對映
  2. topic 籠統(Deep Learning / Everything Else / Datasets…)或無 topic → 看 tech_tags / llm_related
  3. 仍無法判斷 → embedding kNN,對已分類論文投票

python -m tagging.categorize            # dry-run:印分佈 + 抽樣,寫 tagging/category_preview.json
python -m tagging.categorize --write    # 寫回 papers.category
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import db  # noqa: E402

LLM = "LLM / NLP"
CV = "電腦視覺 CV"
MM = "多模態 Multimodal"
GEN = "生成模型 Generative"
RL = "強化學習 RL"
ROBOT = "機器人 / 具身智慧"
EFF = "高效 ML 與系統"
THEORY = "ML 理論 / 最佳化"
GRAPH = "圖學習 / 結構化資料"
SAFE = "安全、隱私與公平"
SCI = "AI for Science"
OTHER = "其他"
CATEGORIES = [LLM, CV, MM, GEN, RL, ROBOT, EFF, THEORY, GRAPH, SAFE, SCI, OTHER]

# 官方 topic(完整字串)→ 大類;None = 籠統,交給 tag / kNN
TOPIC_MAP: dict[str, str | None] = {
    # CVPR
    "3D Vision": CV, "Autonomous Driving": ROBOT, "Datasets & Benchmarks": None,
    "Efficiency & Model Compression": EFF, "Embodied AI & Robotics": ROBOT,
    "Human Pose, Face & Body": CV, "Image & Video Generation": GEN,
    "Learning Methods & Optimization": None, "Low-level Vision & Image Processing": CV,
    "Medical & Scientific Imaging": SCI, "Multimodal & Vision-Language": MM,
    "Recognition, Detection & Segmentation": CV, "Safety, Privacy & Fairness": SAFE,
    "Video Understanding": CV, "Workshops": None,
    # AKBC
    "Knowledge Base Construction": GRAPH,
    # ICML / NeurIPS / ICLR
    "Applications": None,
    "Applications->Chemistry and Drug Discovery": SCI,
    "Applications->Chemistry, Physics, and Earth Sciences": SCI,
    "Applications->Climate": SCI, "Applications->Energy": SCI,
    "Applications->Computer Vision": CV, "Applications->Everything Else": None,
    "Applications->Genetics, Cell Biology, Health, etc": SCI,
    "Applications->Genetics, Cell Biology, etc": SCI,
    "Applications->Health": SCI, "Applications->Health / Medicine": SCI,
    "Applications->Language, Speech and Dialog": LLM,
    "Applications->Neuroscience, Cognitive Science": SCI,
    "Applications->Physics": SCI, "Applications->Robotics": ROBOT,
    "Applications->Social Sciences": None, "Applications->Time Series": GRAPH,
    "Computer Vision": CV, "Computer Vision->3D Rendering & Reconstruction": CV,
    "Computer Vision->Classification and Understanding": CV,
    "Computer Vision->Everything Else": CV,
    "Computer Vision->Image and Video Generation": GEN,
    "Computer Vision->Segmentation": CV,
    "Computer Vision->Vision Models & Multimodal": MM,
    "Deep Learning": None, "Deep Learning->Algorithms": None,
    "Deep Learning->Attention Mechanisms": None, "Deep Learning->Everything Else": None,
    "Deep Learning->Foundation Models": None,
    "Deep Learning->Generative Models and Autoencoders": GEN,
    "Deep Learning->Graph Neural Networks": GRAPH,
    "Deep Learning->Large Language Models": LLM,
    "Deep Learning->Other Representation Learning": None,
    "Deep Learning->Robustness": SAFE, "Deep Learning->Self-Supervised Learning": None,
    "Deep Learning->Sequential Models, Time series": GRAPH,
    "Deep Learning->Theory": THEORY,
    "General Machine Learning": None,
    "General Machine Learning->Causality": THEORY,
    "General Machine Learning->Clustering": THEORY,
    "General Machine Learning->Hardware and Software": EFF,
    "General Machine Learning->Kernel methods": THEORY,
    "General Machine Learning->Online Learning, Active Learning and Bandits": THEORY,
    "General Machine Learning->Probabilistic Methods": THEORY,
    "General Machine Learning->Scalable Algorithms": EFF,
    "General Machine Learning->Sequential, Network, and Time Series Modeling": GRAPH,
    "General Machine Learning->Unsupervised and Semi-supervised Learning": THEORY,
    "Optimization->Large Scale, Parallel and Distributed": EFF,
    "Theory->Reinforcement Learning and Planning": RL,
    "Theory->Interpretability and Visualization": SAFE,
}
# 上面沒列到的子類,退回 top-level 的對映(Optimization->*、Theory->*…)
TOP_FALLBACK = {"Optimization": THEORY, "Probabilistic Methods": THEORY, "Theory": THEORY,
                "Reinforcement Learning": RL, "Social Aspects": SAFE, "Computer Vision": CV}

# tech_tags → 大類,依優先序(越前面越具體)
TAG_RULES: list[tuple[str, set[str]]] = [
    (SAFE, {"Safety / Red-teaming"}),
    # 強效率訊號:方法本身就是壓縮/加速
    (EFF, {"Quantization", "Pruning / Sparsity", "KV Cache", "Speculative Decoding"}),
    (MM, {"Multimodal / VLM"}),
    (GEN, {"Diffusion Model", "Flow Matching"}),
    (CV, {"3D / NeRF"}),
    (GRAPH, {"Knowledge Graph"}),
    (LLM, {"RAG", "Chain of Thought", "RLHF", "Agent", "Long Context", "In-Context Learning",
           "Hallucination", "Reward Model", "DPO / Preference Optimization", "Code Generation",
           "Test-Time Scaling", "Text Embedding", "Agent Memory", "Agent Memory (Text)",
           "Agent Memory (Multimodal)", "SSM / Mamba", "Data Synthesis"}),
    # 弱效率訊號:LLM 標籤器常濫貼 Efficient Inference,只在沒有更具體 tag 時才算
    (EFF, {"Efficient Inference", "MoE", "LoRA / PEFT", "Federated Learning"}),
]


def by_topic(topic: str | None) -> str | None:
    topic = (topic or "").strip()
    if topic in TOPIC_MAP:
        return TOPIC_MAP[topic]
    return TOP_FALLBACK.get(topic.split("->")[0])


def by_tags(p: dict) -> str | None:
    tags = set(p.get("tech_tags") or [])
    for cat, s in TAG_RULES:
        if tags & s:
            return cat
    if p.get("llm_related") == "yes":
        return LLM
    return None


def categorize(papers: list[dict], emb: np.ndarray, k: int = 15) -> tuple[list[str], list[str]]:
    cats: list[str | None] = []
    src: list[str] = []
    for p in papers:
        c = by_topic(p.get("topic"))
        if c:
            cats.append(c); src.append("topic"); continue
        c = by_tags(p)
        cats.append(c); src.append("tags" if c else "")

    labeled = np.array([i for i, c in enumerate(cats) if c])
    lab_cats = np.array([cats[i] for i in labeled])
    E = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    EL = E[labeled]
    todo = [i for i, c in enumerate(cats) if not c]
    for s in range(0, len(todo), 512):
        idx = todo[s:s + 512]
        top = np.argpartition(-(E[idx] @ EL.T), k, axis=1)[:, :k]
        for row, i in enumerate(idx):
            cats[i] = str(Counter(lab_cats[top[row]]).most_common(1)[0][0])
            src[i] = "knn"
    return cats, src  # type: ignore[return-value]


# 各大類底下的細分子分類（依規則優先序匹配 title + abstract + tech_tags；未命中歸「其他 / 綜合」）
SUBCATEGORY_RULES: dict[str, list[tuple[str, str]]] = {
    LLM: [
        ("Agent / 工具使用", r"\b(agent|agents|agentic|multi-agent|tool[- ]?use|tool[- ]?call|function[- ]?call|computer[- ]?use|web[- ]?agent|gui[- ]?agent|coding[- ]?agent|autonomous|workflow|mcp)\b"),
        ("RAG / 記憶與檢索", r"\b(rag|retrieval[- ]?augmented|retriev|memory|episodic|long[- ]?term memory|working memory|knowledge[- ]?graph|rerank|dense retrieval|in-context retrieval)\b"),
        ("推理與思維鏈", r"\b(reason|chain[- ]?of[- ]?thought|cot\b|math|theorem|proof|code generation|coding|program synthesis|test[- ]?time|verifier|search|planning|tree[- ]?of[- ]?thought|logic)\b"),
        ("後訓練與對齊", r"\b(rlhf|dpo\b|grpo\b|rlvr\b|ppo\b|post[- ]?train|alignment|preference|reward model|instruction[- ]?tun|sft\b|fine[- ]?tun|lora\b|peft\b|distill)\b"),
        ("長上下文與壓縮", r"\b(long[- ]?context|kv[- ]?cache|context compress|sparse attention|window|million[- ]?token|needle|rope\b|positional encoding|speculative decod|token compress)\b"),
        ("評測與基準", r"\b(benchmark|evaluat|llm[- ]?as[- ]?a[- ]?judge|judge|leaderboard|arena|hallucinat|calibrat|factuality|metric)\b"),
        ("多語 / 翻譯與對話", r"\b(multilingual|cross[- ]?lingual|translat|dialogue|conversat|summariz|sentiment|discourse|low[- ]?resource|speech|spoken)\b"),
        ("預訓練與架構", r"\b(pretrain|pre[- ]?train|tokeniz|scaling law|moe\b|mixture[- ]?of[- ]?experts|mamba|state[- ]?space|transformer|attention|data mixture|synthetic data|curriculum)\b"),
    ],
    EFF: [
        ("KV Cache / 稀疏注意力", r"\b(kv[- ]?cache|sparse attention|flashattention|attention|long[- ]?context|prefill|decod)\b"),
        ("量化與剪枝", r"\b(quantiz|prun|sparsity|low[- ]?rank|lora\b|compress|fp4|fp8|int4|int8|bitnet|ternary)\b"),
        ("推論加速與解碼", r"\b(speculative|draft|inference|latency|throughput|serving|batching|caching|kernel|triton|cuda)\b"),
        ("分散式訓練與系統", r"\b(distributed|parallel|pipeline|all[- ]?reduce|communication|federated|memory[- ]?efficient|offload|zero\b|fsdp)\b"),
    ],
    GEN: [
        ("影片與 4D 生成", r"\b(video|4d\b|motion|temporal|animation|talking[- ]?head|world model)\b"),
        ("3D 與幾何生成", r"\b(3d\b|mesh|gaussian splat|nerf|point cloud|shape|cad|texture|geometry)\b"),
        ("擴散與流匹配", r"\b(diffusion|flow[- ]?match|rectified flow|score[- ]?based|consistency model|ode\b|sde\b|sampler|distill)\b"),
        ("影像生成與編輯", r"\b(image|edit|inpaint|style|t2i\b|text[- ]?to[- ]?image|controlnet|personaliz|layout)\b"),
        ("音訊與音樂生成", r"\b(audio|music|speech|tts\b|voice|sound|acoust)\b"),
    ],
    CV: [
        ("3D 視覺與 Gaussian Splatting", r"\b(3d\b|gaussian splat|3dgs|nerf|reconstruction|slam|depth|stereo|point cloud|pose|mesh|novel view)\b"),
        ("偵測與分割", r"\b(detect|segment|sam\b|object|tracking|instance|panoptic|semantic|grounding|referring)\b"),
        ("影片理解", r"\b(video|temporal|action recognition|streaming video|egocentric|event)\b"),
        ("底層視覺與修復", r"\b(restor|super[- ]?resolution|denois|deblur|low[- ]?light|hdr|compression|codec|inpaint|editing|artifact)\b"),
    ],
    MM: [
        ("VLM / 視覺語言理解", r"\b(vlm|vision[- ]?language|mllm|visual question|vqa|ocr|document|chart|caption|grounding|gui)\b"),
        ("語音與音訊多模態", r"\b(speech|audio|voice|asr\b|spoken|omni|sound|music)\b"),
        ("統一多模態生成與理解", r"\b(unified|world model|any[- ]?to[- ]?any|interleaved|multimodal generation|tokeniz)\b"),
    ],
    SAFE: [
        ("越獄與對抗攻擊", r"\b(jailbreak|adversar|red[- ]?team|prompt injection|backdoor|poison|attack|guardrail|defense|robust)\b"),
        ("幻覺與可信度", r"\b(hallucinat|factuality|calibrat|uncertain|conformal|verif|watermark|detect|deepfake|provenance)\b"),
        ("隱私與遺忘（Unlearning）", r"\b(privacy|differential privacy|unlearn|copyright|membership inference|federated|memoriz)\b"),
        ("公平性與可解釋性", r"\b(fairness|bias|interpret|mechanistic|sae\b|sparse autoencoder|circuit|steering|explain|attribution|probe)\b"),
    ],
    RL: [
        ("多智能體與博弈", r"\b(multi[- ]?agent|marl|game|nash|equilibrium|auction|mechanism design|bandit|strategic)\b"),
        ("離線與模型基 RL", r"\b(offline rl|model[- ]?based|world model|imitation|inverse rl|bc\b|preference|reward)\b"),
        ("探索與策略最佳化", r"\b(explor|policy|actor[- ]?critic|q[- ]?learning|ppo|sac|credit assignment|hierarchical|safe rl)\b"),
    ],
    ROBOT: [
        ("操作與 VLA", r"\b(vla\b|vision[- ]?language[- ]?action|manipulat|grasp|dexterous|bimanual|policy|imitation|teleop)\b"),
        ("自動駕駛", r"\b(autonomous driv|self[- ]?driv|lidar|occupancy|trajectory|traffic|vehicle|bev\b)\b"),
        ("導航與世界模型", r"\b(navigat|embodied|world model|locomotion|humanoid|sim[- ]?to[- ]?real|planning|slam)\b"),
    ],
    SCI: [
        ("神經科學與腦影像", r"\b(fmri|eeg|meg|brain|neural coding|neuroscien|cortex|spike|ecog|connectome)\b"),
        ("生物與藥物", r"\b(protein|molecule|drug|dna|rna|genom|cell|single[- ]?cell|bio|chem|crystal|material)\b"),
        ("醫療影像與臨床", r"\b(medical|clinical|pathology|radiology|mri|ct\b|x[- ]?ray|health|patient|diagnos|ehr)\b"),
        ("物理、氣候與數學", r"\b(physics|pde\b|fluid|climate|weather|earth|astronomy|quantum|dynamics|operator|simulation)\b"),
    ],
    GRAPH: [
        ("時間序列", r"\b(time[- ]?series|forecast|temporal|anomaly|periodic|signal|trajectory)\b"),
        ("圖神經網路與知識圖譜", r"\b(graph|gnn|knowledge graph|node|link prediction|molecular graph|hypergraph|network)\b"),
        ("表格與推薦系統", r"\b(tabular|recommend|rec[- ]?sys|click|collaborative|ranking|structured data)\b"),
    ],
    THEORY: [
        ("最佳化演算法", r"\b(optimi|sgd|adam|muon|gradient|convex|non[- ]?convex|saddle|convergence|momentum|minimax|bilevel)\b"),
        ("統計與泛化理論", r"\b(generaliz|sample complexity|pac\b|minimax|regret|bandit|causal|conformal|bayes|posterior|mcmc|variational)\b"),
        ("深度學習與架構理論", r"\b(in[- ]?context|grokking|neural tangent|ntk|implicit bias|expressiv|transformer|attention|scaling|representation)\b"),
    ],
}
_COMPILED_SUB = {
    cat: [(name, re.compile(pat, re.I)) for name, pat in rules]
    for cat, rules in SUBCATEGORY_RULES.items()
}


def subcategorize(meta: list[dict], cats: list[str]) -> list[str]:
    """依大類底下的規則，先比對標題與 tags，再比對摘要，回傳子分類。"""
    subs: list[str] = []
    for m, cat in zip(meta, cats):
        rules = _COMPILED_SUB.get(cat)
        if not rules:
            subs.append("綜合")
            continue
        title_txt = (m.get("title") or "") + " " + " ".join(m.get("tech_tags") or [])
        abs_txt = (m.get("abstract") or "")[:1200]
        # 標題命中優先；都沒有再看摘要命中次數最高者
        hit = next((name for name, rx in rules if rx.search(title_txt)), "")
        if not hit:
            best_n, best_name = 0, ""
            for name, rx in rules:
                n = len(rx.findall(abs_txt))
                if n > best_n:
                    best_n, best_name = n, name
            hit = best_name or "其他 / 綜合"
        subs.append(hit)
    return subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--preview", default="tagging/category_preview.json")
    a = ap.parse_args()

    meta, emb = db.load_meta(with_emb=True)
    cats, src = categorize(meta, emb)
    subs = subcategorize(meta, cats)
    print("來源:", Counter(src))
    print("分佈:")
    for c, n in Counter(cats).most_common():
        sub_c = Counter(s for cc, s in zip(cats, subs) if cc == c).most_common(4)
        print(f"  {n:6d}  {c}  -> {sub_c}")

    random.seed(1)
    rows = [{"key": db.key_of(m["conf"], m["id"]), "title": m["title"], "topic": m.get("topic"),
             "tags": m.get("tech_tags"), "category": c, "subcategory": sub, "src": s}
            for m, c, sub, s in zip(meta, cats, subs, src)]
    Path(a.preview).write_text(json.dumps(random.sample(rows, 300), ensure_ascii=False, indent=1))
    print("preview →", a.preview)

    if a.write:
        db.update_papers({r["key"]: {"category": r["category"], "subcategory": r["subcategory"]} for r in rows})
        print(f"updated {len(rows)} papers")


if __name__ == "__main__":
    main()
