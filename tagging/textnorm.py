"""名稱正規化、語言判定、ID 生成、中英混合 tokenizer。"""
from __future__ import annotations

import os
import re
import time
import unicodedata

try:
    from opencc import OpenCC
    _S2T = OpenCC("s2t")
except Exception:  # noqa: BLE001 — 沒有 opencc 時只是少了簡繁合一
    _S2T = None

_CJK = re.compile(r"[㐀-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
_SEP = re.compile(r"[\s\-_/·・.,:;'\"()\[\]{}（）「」]+")
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_id(prefix: str = "tag") -> str:
    """ULID(48-bit ms 時間 + 80-bit 隨機,Crockford base32),可依時間排序、語言無關。"""
    n = (int(time.time() * 1000) << 80) | int.from_bytes(os.urandom(10), "big")
    s = "".join(_CROCKFORD[(n >> (5 * i)) & 31] for i in range(25, -1, -1))
    return f"{prefix}_{s}"


def to_trad(s: str) -> str:
    return _S2T.convert(s) if _S2T else s


def normalize(name: str) -> str:
    """比對用 key:NFKC → 簡轉繁 → 小寫 → 去分隔符。
    RewardModel / reward-model / Reward Model → rewardmodel;kv-cache壓縮 / KV cache 压缩 → kvcache壓縮。
    不做詞幹化與同義合併 —— 那是 resolver 的事,這裡只處理「確定是同一字串」的差異。"""
    s = unicodedata.normalize("NFKC", name or "").strip()
    s = to_trad(s).lower()
    return _SEP.sub("", s)


def lang_of(s: str) -> str:
    zh, en = bool(_CJK.search(s or "")), bool(_LATIN.search(s or ""))
    return "mixed" if zh and en else "zh" if zh else "en" if en else "other"


def is_acronym(s: str) -> bool:
    """PPO / MMLU / LoRA / GRPO 這類短縮寫(歧義高,不可靠向量自動合併)。"""
    t = re.sub(r"[\s\-_]", "", s or "")
    return 2 <= len(t) <= 8 and sum(c.isupper() for c in t) >= max(2, len(t) // 2) and not _CJK.search(t)


def tokens(s: str) -> list[str]:
    """中英混合 lexical token:英文/數字詞(轉小寫)+ CJK 字元 bigram(單字也保留)。
    用於 tag 名稱的 BM25;tag 名很短,bigram 對中文足夠,不必引入 jieba。"""
    s = to_trad(unicodedata.normalize("NFKC", s or "")).lower()
    out: list[str] = []
    for w in re.findall(r"[a-z0-9]+(?:[+.][a-z0-9]+)*", s):
        out.append(w)
    for run in re.findall(r"[㐀-鿿]+", s):
        if len(run) == 1:
            out.append(run)
        out += [run[i:i + 2] for i in range(len(run) - 1)]
    return out


def evidence_in(span: str, text: str) -> bool:
    """evidence_span 是否真的出自原文(空白/大小寫不敏感,逐字)。"""
    if not span:
        return False
    norm = lambda x: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", x)).strip().lower()  # noqa: E731
    sp, tx = norm(span).strip(" ."), norm(text)
    return bool(sp) and sp in tx


_W = re.compile(r"[a-z0-9]+|[㐀-鿿]")


def _words(s: str) -> list[tuple[str, int]]:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return [(m.group(0), m.start()) for m in _W.finditer(s)]


def fuzzy_find(span: str, text: str, min_cov: float = 0.85) -> int | None:
    """模糊定位:原文中是否有一段(與 span 等長的詞窗)涵蓋 span ≥ min_cov 的詞(含重複)。
    容忍模型抄錄時的標點、冠詞、斷行連字號差異;回傳該段在 text 的字元起點,找不到回 None。
    逐字命中優先(evidence_in)。O(n) 滑動視窗。"""
    from collections import Counter
    sw = [w for w, _ in _words(span)]
    if len(sw) < 4:
        return None
    tw = _words(text)
    need, k = Counter(sw), len(sw)
    win: Counter = Counter()
    best, best_i = 0, None
    for i, (w, _) in enumerate(tw):
        win[w] += 1
        if i >= k:
            old = tw[i - k][0]
            win[old] -= 1
        if i >= k - 1:
            cov = sum(min(c, win[x]) for x, c in need.items())
            if cov > best:
                best, best_i = cov, i - k + 1
    return tw[best_i][1] if best_i is not None and best / k >= min_cov else None


def evidence_ok(span: str, text: str, names: list[str] = ()) -> bool:
    """證據成立的三種方式:span 逐字在原文 / span 模糊命中 / 概念名本身就出現在原文
    (如標題裡的 "LLM Booking Agents"、方法名 "TripScore")。"""
    if evidence_in(span, text) or (span and fuzzy_find(span, text) is not None):
        return True
    t = unicodedata.normalize("NFKC", text).lower()
    return any(len(n) >= 3 and unicodedata.normalize("NFKC", n).lower() in t for n in names if n)
