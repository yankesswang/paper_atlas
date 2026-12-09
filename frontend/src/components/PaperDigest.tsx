import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, CaretRight } from '@phosphor-icons/react'
import type { PaperDigest as Digest, TopicPaper } from '../api/client'
import ObsidianNote from './ObsidianNote'
import { PaperMeta, paperHref } from './PaperCard'

/* 單篇論文的精讀摘要:讓讀者在主題頁就讀懂這篇,不必逐篇點進完整筆記。
   內容全部來自論文筆記的固定章節(一、研究動機 / 2.1 核心概念 / 五、主要發現 / 七、侷限)。 */

/* 從 TL;DR 取一句當摘要:優先「核心主張」那行 */
export function headline(md: string) {
  const lines = md.split('\n').map((l) => l.trim()).filter(Boolean)
  const line = lines.find((l) => l.includes('核心主張')) ?? lines[0] ?? ''
  return line
    .replace(/^[-*]\s*/, '')
    .replace(/\*\*[^*]*核心主張[^*]*\*\*\s*[:：]?\s*/, '')
    .replace(/\*\*|__|`/g, '')
    .replace(/\[([^\]]+)\]/g, '$1')
}

const stripGap = (s: string) => s.replace(/^\*\*Gap\s*\d+\s*[:：]\s*/i, '**').replace(/^\*\*\*\*/, '')

function digestMd(d: Digest): string {
  const out: string[] = []
  if (d.problem.length) out.push('#### 要解決什麼', ...d.problem.map((x) => `- ${stripGap(x)}`), '')
  if (d.idea) out.push('#### 核心想法', d.idea, '')
  if (d.findings.length) {
    out.push('#### 主要發現')
    d.findings.forEach((f, i) => {
      out.push(`${i + 1}. **${f.t}**  `)
      if (f.before) out.push(`   *原以為：${f.before.replace(/\*/g, '')}*  `)
      out.push(`   ${f.before ? '→ ' : ''}${f.after}`, '')
    })
  }
  if (d.limits.length) out.push('#### 限制', ...d.limits.map((x) => `- ${x}`))
  return out.join('\n')
}

export function DigestBody({ d }: { d: Digest }) {
  return <div className="pd-body"><ObsidianNote src={digestMd(d)} /></div>
}

/* 「逐篇精讀」分頁的一篇:標題 + 一句話主張 + 精讀內容(compact 時只顯示前兩者) */
export function PaperDigestCard({ p, tldr, d, compact }: { p: TopicPaper; tldr?: string; d?: Digest; compact: boolean }) {
  const [open, setOpen] = useState(!compact)
  const show = compact ? open : true
  return (
    <article className="pd">
      <header>
        <Link className="pd-title" to={paperHref(p.conf, p.pid)}>{p.title_zh || p.title}</Link>
        {p.title_zh && <div className="pd-en">{p.title}</div>}
        {tldr && <p className="pd-claim">{headline(tldr)}</p>}
      </header>
      {show && d && <DigestBody d={d} />}
      <footer className="pd-foot">
        <PaperMeta venue={p.venue} type={p.type} note={p.has_note} />
        {compact && d && (
          <button className="pnote-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
            <CaretRight size={12} className={open ? 'rot' : ''} />{open ? '收合' : '展開精讀'}
          </button>
        )}
        <Link className="pd-full" to={paperHref(p.conf, p.pid)}>完整筆記 <ArrowRight size={12} /></Link>
      </footer>
    </article>
  )
}

/* 整合筆記「方法路線」裡的一篇:一行說明,點一下在原地展開精讀 */
export function RoutePaperRow({ p, line, tldr, d }: { p: TopicPaper; line: string; tldr?: string; d?: Digest }) {
  const [open, setOpen] = useState(false)
  return (
    <li className={`rp${open ? ' open' : ''}`}>
      <button className="rp-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <CaretRight size={13} className={`rp-caret${open ? ' rot' : ''}`} aria-hidden />
        <span className="rp-text">
          <span className="rp-title">{p.title_zh || p.title}</span>
          {line && <span className="rp-line"><ObsidianNote src={line} /></span>}
        </span>
      </button>
      {open && (
        <div className="rp-body">
          {tldr && <p className="pd-claim">{headline(tldr)}</p>}
          {d ? <DigestBody d={d} /> : <p className="dim">這篇沒有精讀摘要。</p>}
          <Link className="pd-full" to={paperHref(p.conf, p.pid)}>完整筆記 <ArrowRight size={12} /></Link>
        </div>
      )}
    </li>
  )
}
