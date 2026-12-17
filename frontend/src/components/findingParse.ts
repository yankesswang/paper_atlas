/* 重點發現的說明文字 → 可掃讀的結構。
   說明由 LLM 產生,寫法不固定,常見幾種:
     A. 「[[論文|名稱]] 說法；[[論文|名稱]] 說法。三者一致指向…。」
     B. 「問題句。各路線從不同角度攻擊——做法甲([[論文]] 名稱, [[論文]])、做法乙(…)。共同假設是:…」
     C. 「現象 … 驅動 [[論文]] [[論文]]。」
   做法:先去掉連結後重複的名稱,再依句讀(不切到連結與括號裡)拆成子句;
   有連結的子句是「依據」(連結抽出來當來源),第一條依據之前的子句是背景,最後一條依據之後的是結論 / 開放問題。 */

export type FindingItem = { claim: string; srcs: string[] }
export type ParsedFinding = {
  take: { label: string; text: string } | null
  context: string[]
  items: FindingItem[]
}

const HAS_LINK = /\[\[[^\]]+\]\]|\[[^\]]+\]\([^)]+\)/
const LEAD_LINK = /^\s*(\[\[[^\]]+\]\]|\[[^\]]+\]\([^)]+\))\s*/
// 括號裡只有連結(可夾名稱、逗號)的一組:「(…[[a]] A, [[b]] B)」
const PAREN_LINKS = /\s*[（(]\s*((?:\[\[[^\]]+\]\][^（()）[]*?)+)\s*[)）]/g
const TRAILING_LINKS = /((?:\s*\[\[[^\]]+\]\][,，、\s]*)+)[。．.]?\s*$/
const ALL_LINKS = /\[\[[^\]]+\]\]|\[[^\]]+\]\([^)]+\)/g

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/** 「[[x|名稱]] 名稱」「[[x|名稱]] (名稱)」「[[x|名稱]]（名稱）」→ 只留連結 */
export function dedupeLabels(text: string): string {
  const re = /\[\[[^\]|]+\|([^\]]+)\]\]/g
  let out = '', last = 0
  for (let m = re.exec(text); m; m = re.exec(text)) {
    const end = m.index + m[0].length
    out += text.slice(last, end)
    const name = escapeRe(m[1].trim())
    const dup = new RegExp(`^\\s*(?:[（(]\\s*${name}\\s*[)）]|${name}(?![\\w\\u4e00-\\u9fff-]))`).exec(text.slice(end))
    last = dup ? end + dup[0].length : end
    re.lastIndex = last
  }
  return out + text.slice(last)
}

/** 依句讀拆子句;連結 [[…]] 與括號裡的標點不切 */
function splitClauses(text: string): string[] {
  const out: string[] = []
  let buf = '', link = 0, paren = 0
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (text.startsWith('[[', i)) { link++; buf += '[['; i++; continue }
    if (link && text.startsWith(']]', i)) { link--; buf += ']]'; i++; continue }
    buf += ch
    if (link) continue
    if (ch === '（' || ch === '(') paren++
    else if ((ch === '）' || ch === ')') && paren) paren--
    if (paren) continue
    if ('。？！；;'.includes(ch)) { out.push(buf.trim()); buf = '' }
    // 「…，[[論文]] 說法」:逗號後面接新論文 = 新的一條
    else if ((ch === '，' || ch === ',') && /^\s*\[\[/.test(text.slice(i + 1))) { out.push(buf.replace(/[，,]$/, '').trim()); buf = '' }
  }
  if (buf.trim()) out.push(buf.trim())
  // 「導言——做法甲(連結)、做法乙(連結)」:有兩組以上括號連結時拆成多條
  return out.flatMap((c) => {
    if ((c.match(/[（(]\s*\[\[/g) ?? []).length < 2) return [c]
    const dash = c.indexOf('——')
    const head = dash >= 0 ? c.slice(0, dash).trim() : ''
    const body = dash >= 0 ? c.slice(dash + 2) : c
    const parts: string[] = []
    let b = '', lk = 0, pr = 0
    for (let i = 0; i < body.length; i++) {
      const ch = body[i]
      if (body.startsWith('[[', i)) { lk++; b += '[['; i++; continue }
      if (lk && body.startsWith(']]', i)) { lk--; b += ']]'; i++; continue }
      if (!lk && (ch === '（' || ch === '(')) pr++
      if (!lk && (ch === '）' || ch === ')') && pr) pr--
      // 頓號緊接在右括號之後 = 下一個做法
      if (!lk && !pr && ch === '、' && /[)）]\s*$/.test(b)) { parts.push(b.trim()); b = ''; continue }
      b += ch
    }
    if (b.trim()) parts.push(b.trim())
    return [...(head ? [head + '：'] : []), ...parts]
  }).filter(Boolean)
}

const clean = (s: string) => s.replace(/^[，,、：:\s]+/, '').replace(/[，,、；;\s]+$/, '').trim()

function toItem(clause: string): FindingItem {
  let claim = clause
  const srcs: string[] = []
  const lead = LEAD_LINK.exec(claim)
  if (lead) {
    srcs.push(lead[1])
    claim = claim.slice(lead[0].length)
  } else {
    claim = claim.replace(PAREN_LINKS, (_m, inner: string) => {
      srcs.push(...(inner.match(ALL_LINKS) ?? []))
      return ''
    })
    const tail = TRAILING_LINKS.exec(claim)
    if (tail && tail.index > 0) {
      srcs.push(...(tail[1].match(ALL_LINKS) ?? []))
      claim = claim.slice(0, tail.index)
    }
  }
  return { claim: clean(claim.replace(/[。．]$/, '')), srcs }
}

const OPEN_RE = /開放問題|尚未|仍未|未解|無一篇|沒有.*(研究|論文)|缺乏|待驗證|空白/
const TAKE_PREFIX = /^(?:一致表明|共同假設是|這表明|這說明|總結|結論|啟示|意義|合看|綜合來看)[：:]\s*/

export function parseFinding(raw: string): ParsedFinding | null {
  const text = dedupeLabels(raw.trim())
  const clauses = splitClauses(text)
  const isEv = clauses.map((c) => HAS_LINK.test(c))
  const first = isEv.indexOf(true), last = isEv.lastIndexOf(true)
  if (first < 0) return null
  const context = clauses.slice(0, first).map(clean).filter(Boolean)
  const items: FindingItem[] = []
  for (const c of clauses.slice(first, last + 1)) {
    const it = HAS_LINK.test(c) ? toItem(c) : { claim: clean(c.replace(/[。．]$/, '')), srcs: [] }
    // 只有連結、沒有說法的子句:併到上一條的來源
    if (!it.claim && items.length) { items[items.length - 1].srcs.push(...it.srcs); continue }
    if (it.claim || it.srcs.length) items.push(it)
  }
  const after = clauses.slice(last + 1).join('').trim()
  let take: ParsedFinding['take'] = null
  if (after) {
    const labelOpen = /^(?:開放問題|未解問題|待解問題)[：:]/.test(after) || OPEN_RE.test(after)
    take = { label: labelOpen ? '開放問題' : '結論', text: after.replace(/^(?:開放問題|未解問題|待解問題)[：:]\s*/, '').replace(TAKE_PREFIX, '') }
  }
  return { take, context, items }
}

/** 最外層的「；」切開(連結 [[…]] 與括號裡的不切);切不出兩段就回傳原文一段 */
export function splitSemis(text: string): string[] {
  const out: string[] = []
  let buf = '', link = 0, paren = 0
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (text.startsWith('[[', i)) { link++; buf += '[['; i++; continue }
    if (link && text.startsWith(']]', i)) { link--; buf += ']]'; i++; continue }
    if (!link && (ch === '（' || ch === '(')) paren++
    if (!link && (ch === '）' || ch === ')') && paren) paren--
    if (!link && !paren && (ch === '；' || ch === ';')) { if (buf.trim()) out.push(buf.trim()); buf = ''; continue }
    buf += ch
  }
  if (buf.trim()) out.push(buf.trim())
  return out.length >= 2 ? out : [text]
}

/** markdown 裡用分號串起來的段落 → 列點(標題、清單、表格、引用不動) */
export function semisToBullets(md: string): string {
  return md.split(/\n{2,}/).map((para) => {
    if (/^\s*([-*+]|\d+\.|#|\||>)/m.test(para) || para.includes('\n')) return para
    const parts = splitSemis(para)
    return parts.length >= 2 ? parts.map((x) => `- ${x}`).join('\n') : para
  }).join('\n\n')
}
