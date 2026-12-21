import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import MarkdownMath from './MarkdownMath'
import { getNoteIndex } from '../api/client'
import { REL_LABEL } from './knowledge'
import { referencesLast } from './noteReferences'

/* Obsidian 筆記 → 網頁:
   - YAML frontmatter 拆出來,改顯示成 meta 列 + tag 標籤(不再以原始文字出現在正文)
   - ![[檔名]] 嵌圖 → /figs/<檔名>
   - [[wiki 連結]] → 有對應筆記/主題時變成站內連結(點擊走 router),否則純文字
   - > [!warning] 等 callout → 帶類別的 blockquote(由 MarkdownMath 的 callout 後處理上色) */

type Front = Record<string, string | string[]>

export function splitFrontmatter(src: string): { fm: Front; body: string } {
  const m = src.match(/^---\n([\s\S]*?)\n---\n?/)
  if (!m) return { fm: {}, body: src }
  const fm: Front = {}
  let listKey = ''
  for (const ln of m[1].split('\n')) {
    const item = ln.match(/^\s+-\s+(.*)$/)
    if (item && listKey) {
      ;(fm[listKey] as string[]).push(item[1].replace(/^"|"$/g, ''))
      continue
    }
    const kv = ln.match(/^([\w-]+):\s*(.*)$/)
    if (!kv) continue
    listKey = ''
    if (kv[2] === '') {
      listKey = kv[1]
      fm[kv[1]] = []
    } else {
      fm[kv[1]] = kv[2].replace(/^"|"$/g, '')
    }
  }
  return { fm, body: src.slice(m[0].length) }
}

// 表格「關係」欄的英文代碼(same_problem_diff_method…)→ 中文(只換表格儲存格,不動內文與公式)
const REL_CELL = new RegExp(`(\\|\\s*)(${Object.keys(REL_LABEL).join('|')})(?=\\s*\\|)`, 'g')

// 關係表每一列:「| 論文 | 關係代碼 | 說明 | 證據 |」,說明裡的 A = 本篇、B = 該列論文 →
// 直接換成「本篇」與該列論文的簡稱,不用再對照 A / B 是誰
const REL_ROW = new RegExp(`^(\\|\\s*)((?:\\[\\[[^\\]]*\\]\\]|[^|])+?)(\\s*\\|\\s*(?:${Object.keys(REL_LABEL).join('|')})\\s*\\|)(.*)$`, 'gm')
const shortName = (cell: string) => {
  const t = cell.replace(/\[\[[^\]|\\]*(?:\\?\|([^\]]*))?\]\]/g, (m, label?: string) => label ?? m.slice(2, -2))
    .replace(/\s*[（(](?:[A-Za-z]+ ?\d{4}|\d{4})[^）)]*[）)]\s*$/, '').trim()
  const head = t.split(/[:：]/)[0].trim()
  if (head.length <= 28) return head
  const words = head.split(/\s+/)
  return words.length > 4 ? words.slice(0, 4).join(' ') + '…' : head.slice(0, 26) + '…'
}
const AB = /(?<![A-Za-z0-9_])([AB])(?![A-Za-z0-9_])/g
const relRow = (_m: string, pre: string, paper: string, mid: string, rest: string) => {
  const b = shortName(paper)
  return pre + paper + mid + rest.replace(AB, (_x, ab: string) => (ab === 'A' ? '本篇' : `「${b}」`))
    // 原文「A 提供」的空白在換成中文後多餘 → 與中文、中文標點相鄰處去掉
    .replace(/(本篇|」)\s+(?=[\u4e00-\u9fff])/g, '$1')
    .replace(/(?<=[\u4e00-\u9fff，；。、：])\s+(?=本篇|「)/g, '')
}

// 「融合洞見」每一點:**標題**:說明(依據:A, B, C)→ 卡片:標題 / 說明 / 底部依據論文標籤。
// 依據原本黏在長句尾巴、讀到後面眼睛會花;拆出來成一排小標籤,一眼看出由哪幾篇支持
const escHtml = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const INSIGHT_ITEM = /^([ \t]*[-*+]\s+)\*\*(.+?)\*\*\s*[：:]\s*(.+?)\s*(?:[（(]\s*依據\s*[：:]\s*([^（）()]+?)\s*[）)])?\s*[。.]?\s*$/
function insightCards(md: string): string {
  return md.replace(/(^#{2,4}\s*融合洞見[^\n]*\n)([\s\S]*?)(?=^#{1,4}\s|<!--|$(?![\s\S]))/m, (_m, head: string, sec: string) =>
    head + sec.split('\n').map((ln) => {
      const m = ln.match(INSIGHT_ITEM)
      if (!m) return ln
      const [, bullet, title, text, src] = m
      const pad = ' '.repeat(bullet.length)
      const names = (src ?? '').split(/\s*[,，、;；]\s*/).filter(Boolean)
      const chips = names.map((x) => `<span class="ic-chip">${escHtml(x)}</span>`).join('')
      // 說明裡提到的依據論文名稱標色,方便對回底部標籤(長名稱先換,避免被短名稱截斷)
      let body = text
      for (const n of [...names].sort((a, b) => b.length - a.length)) {
        if (n.length < 3) continue
        body = body.replace(new RegExp(n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '(?![^<]*</span>)', 'g'), `<span class="ic-ref">${n}</span>`)
      }
      return `${bullet}<span class="ic-t" role="button" tabindex="0" aria-expanded="false">${escHtml(title)}</span>\n${pad}<span class="ic-b">${body}</span>` +
        (chips ? `\n${pad}<span class="ic-src"><span class="ic-src-h">依據</span>${chips}</span>` : '')
    }).join('\n'))
}

// 「相關論文與關係」表格 → 卡片:論文名稱 + 關係標籤 / 成立條件 / 證據。
// 四欄表格欄寬窄、每格好幾行,讀起來很累;卡片讓每篇關係自成一塊
const splitRow = (ln: string) => {
  const cells: string[] = []
  let cur = '', depth = 0
  const t = ln.trim().replace(/^\|/, '').replace(/\|$/, '')
  for (let i = 0; i < t.length; i++) {
    const c = t[i]
    if (c === '[' && t[i + 1] === '[') { depth++; cur += '[['; i++; continue }
    if (c === ']' && t[i + 1] === ']') { depth = Math.max(0, depth - 1); cur += ']]'; i++; continue }
    if (c === '\\' && t[i + 1] === '|') { cur += '\\|'; i++; continue }
    if (c === '|' && depth === 0) { cells.push(cur.trim()); cur = ''; continue }
    cur += c
  }
  cells.push(cur.trim())
  return cells
}
export type NotePaperRef = { title: string; href: string }
const normT = (t: string) => t.toLowerCase().replace(/[^a-z0-9\u4e00-\u9fff]+/g, '')
// 卡片標題「Think with 3D (CVPR 2026)」→ 對回已知論文(知識網關聯 / 相似論文)的頁面
function findPaper(cell: string, papers: NotePaperRef[]): string | undefined {
  if (/\[\[|\]\(/.test(cell)) return undefined
  const name = normT(cell.replace(/\s*[（(][^（）()]*\d{4}[^（）()]*[）)]\s*$/, ''))
  if (name.length < 3) return undefined
  return papers.find((p) => { const t = normT(p.title); return t.startsWith(name) || (t.length >= 8 && name.startsWith(t)) })?.href
}
function relationCards(md: string, papers: NotePaperRef[] = []): string {
  return md.replace(/(^#{2,4}\s*相關論文與關係[^\n]*\n)([\s\S]*?)(?=^#{1,4}\s|<!--|$(?![\s\S]))/m, (_m, head: string, sec: string) => {
    const lines = sec.split('\n')
    const out: string[] = []
    let inTable = false
    for (const ln of lines) {
      if (!ln.trim().startsWith('|')) { inTable = false; out.push(ln); continue }
      const cells = splitRow(ln)
      if (!inTable) { inTable = true; continue }           // 表頭
      if (cells.every((c) => /^:?-{2,}:?$/.test(c))) continue  // 分隔列
      const [paper = '', rel = '', cond = '', ev = ''] = cells
      // 卡片標題已寫明是哪篇 → 內文的 B 用「該篇」,證據開頭的「B 提出…」直接省略主詞
      const ab = (x: string) => x.replace(AB, (_x, k: string) => (k === 'A' ? '本篇' : '該篇'))
        .replace(/(本篇|該篇)\s+(?=[\u4e00-\u9fff])/g, '$1').replace(/(?<=[\u4e00-\u9fff，；。、：])\s+(?=本篇|該篇)/g, '')
      const evText = (x: string) => ab(x.replace(/^\s*B\s*(?=[\u4e00-\u9fff])/, ''))
      const code = rel.trim()
      const tag = REL_LABEL[code] ? `<span class="rel-tag rel-${code}">${REL_LABEL[code]}</span>` : (code ? `<span class="rel-tag">${escHtml(code)}</span>` : '')
      const href = findPaper(paper, papers)
      const name = href ? `<a href="${href}" title="在新分頁開啟這篇論文">${escHtml(paper)}</a>` : paper
      out.push(`- <span class="rc-h"><span class="rc-name">${name}</span>${tag}</span>`)
      if (cond) out.push(`  <span class="ic-b">${ab(cond)}</span>`)
      if (ev) out.push(`  <span class="rc-ev"><span class="ic-src-h">證據</span><span>${evText(ev)}</span></span>`)
      out.push('')
    }
    return head + out.join('\n')
  })
}

function obsidianToMd(body: string, index: Record<string, string>, papers: NotePaperRef[] = []): string {
  return relationCards(insightCards(referencesLast(body)), papers)
    // Obsidian 連結圖用的「相關論文 / 所屬主題」區段:網頁上只會顯示檔名與空項目,右側欄已有同樣資訊
    .replace(/\n*<!--graph:start-->[\s\S]*?(?:<!--graph:end-->|$)\n*/g, '\n')
    // **粗體** 緊貼中文標點(例:「解中**,98%**」)時 marked 認不出來會露出星號 → 直接轉成 <strong>
    .replace(/\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*/g, '<strong>$1</strong>')
    .replace(REL_ROW, relRow)
    // 內文括號裡的關係代碼,例:「待驗證候選 1 篇:…(complementary)」→ (互補)
    .replace(new RegExp(`[（(](${Object.keys(REL_LABEL).join('|')})[）)]`, 'g'), (_m, code: string) => `（${REL_LABEL[code]}）`)
    // 包成不換行的小標籤,窄欄裡「不同解法」不會被拆成一字一行
    .replace(REL_CELL, (_m, pre: string, code: string) => `${pre}<span class="rel-tag rel-${code}">${REL_LABEL[code]}</span>`)
    .replace(/\[\[([^\]]*?)\\\|([^\]]*)\]\]/g, '[[$1|$2]]')   // 表格內的 [[a\|b]](只在 wikilink 內還原)
    .replace(/!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]/g, (_, name: string) =>
      `![${name}](/figs/${encodeURIComponent(name.trim())})`)
    .replace(/(?<!!)\[\[([^\]|]+)(?:\|([^\]]*))?\]\]/g, (_, target: string, label?: string) => {
      const text = (label || target).replace(/[[\]]/g, '')
      const href = index[target.trim()]
      return href ? `[${text}](${encodeURI(href)})` : text
    })
}

const toggleInsight = (t: HTMLElement) => {
  const li = t.closest('li')
  if (!li) return
  const open = li.classList.toggle('ic-open')
  t.setAttribute('aria-expanded', String(open))
}

const asList = (v: string | string[] | undefined) => (Array.isArray(v) ? v : v ? [v] : [])

/** meta=false:不顯示 frontmatter 資訊列(來源、作者、tags),由外層頁首自己呈現 */
export default function ObsidianNote({ src, meta: showMeta = true, papers }: { src: string; meta?: boolean; papers?: NotePaperRef[] }) {
  const nav = useNavigate()
  const { data: index } = useQuery({ queryKey: ['note-index'], queryFn: getNoteIndex, staleTime: 5 * 60_000 })
  const { fm, body } = splitFrontmatter(src)
  const tags = asList(fm.tags)
  const domains = asList(fm.domains)
  const provisional = fm.tag_status === 'provisional'
  const meta = [fm.source, fm.date, fm.authors, fm.sector].filter(Boolean) as string[]
  return (
    <div className="obs-note" onKeyDown={(e) => {
      if ((e.key === 'Enter' || e.key === ' ') && (e.target as HTMLElement).classList.contains('ic-t')) {
        e.preventDefault(); toggleInsight(e.target as HTMLElement)
      }
    }} onClick={(e) => {
      // 融合洞見卡片:預設只顯示標題,點標題展開 / 收合全文
      const t = (e.target as HTMLElement).closest('.ic-t') as HTMLElement | null
      if (t) { toggleInsight(t); return }
      // 站內 [[wikilink]] 走 SPA router,不整頁重載
      const a = (e.target as HTMLElement).closest('a')
      const href = a?.getAttribute('href') ?? ''
      if (href.startsWith('/') && !href.startsWith('//') && !e.metaKey && !e.ctrlKey) {
        e.preventDefault()
        nav(decodeURI(href))
      }
    }}>
      {showMeta && (meta.length > 0 || tags.length > 0) && (
        <div className="obs-meta">
          {meta.length > 0 && <div className="obs-meta-line">{meta.join(' · ')}</div>}
          {(domains.length > 0 || tags.length > 0) && (
            <div className="obs-tags">
              {domains.map((d) => <span key={`d-${d}`} className="tag tag-acc">{d}</span>)}
              {tags.map((x) => <span key={`t-${x}`} className="tag">#{x}</span>)}
              {provisional && <span className="tag tag-hl" title="tag pool 尚未正式遷移、門檻未校準">暫定 tag</span>}
            </div>
          )}
        </div>
      )}
      <MarkdownMath src={obsidianToMd(body, index ?? {}, papers)} />
    </div>
  )
}
