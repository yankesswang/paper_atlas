import { useEffect, useState, type ReactNode } from 'react'
import { CaretRight } from '@phosphor-icons/react'
import ObsidianNote from './ObsidianNote'
import { RoutePaperRow } from './PaperDigest'
import type { PaperDigest, TopicPaper } from '../api/client'

/* 主題整合筆記 → 分層閱讀版面(取代整篇 markdown 一路往下):
   ① 一句話(大字導言)
   ② 讀完要記住的重點(編號卡片;子主題取「主要發現」、大主題取「跨子主題的趨勢」)
   ③ 方法路線(每條路線一張卡片)
   ④ 其餘章節收合,摘要列顯示點數;「從哪讀起」預設展開
   右側 sticky 目錄(寬螢幕)。筆記不是新格式(舊版寬表格)時退回整篇顯示。 */

export type Section = { title: string; body: string }

export function splitSections(md: string): Section[] {
  const out: Section[] = []
  const pre = md.split(/^## /m)
  for (const chunk of pre.slice(1)) {
    const nl = chunk.indexOf('\n')
    const title = (nl < 0 ? chunk : chunk.slice(0, nl)).trim()
    out.push({ title, body: nl < 0 ? '' : chunk.slice(nl + 1).trim() })
  }
  return out
}

/* 條列 → [{lead, rest}]:lead 是開頭的 **粗體**(可無) */
function bullets(body: string): { lead: string; rest: string }[] {
  const items: string[] = []
  for (const ln of body.split('\n')) {
    if (/^\s*(?:[-*]|\d+\.)\s+/.test(ln)) items.push(ln.replace(/^\s*(?:[-*]|\d+\.)\s+/, ''))
    else if (items.length && ln.trim()) items[items.length - 1] += ' ' + ln.trim()
  }
  return items.map((s) => {
    const m = s.match(/^\*\*(.+?)\*\*\s*[:：]?\s*(.*)$/)
    return m ? { lead: m[1].replace(/[:：]$/, ''), rest: m[2] } : { lead: '', rest: s }
  })
}

const countItems = (body: string) => bullets(body).length

/* 重點句子裡夾的 [[子主題]] 連結會被畫成膠囊,把句子切得斷斷續續 →
   括號裡只有連結的那組整組拿掉、句中其他連結換成純文字名稱,所有連結移到句子下方的「相關子主題」列 */
function splitLinks(md: string): { text: string; links: string[] } {
  const links: string[] = []
  const add = (l: string) => { if (!links.includes(l)) links.push(l) }
  let text = md.replace(/\s*[（(]\s*((?:\[\[[^\]]+\]\][\s、,，;；與和及]*)+)[)）]/g, (_m, inner: string) => {
    (inner.match(/\[\[[^\]]+\]\]/g) ?? []).forEach(add)
    return ''
  })
  // 緊接在句號 / 分號前(或句尾)的一串連結 = 引用,整串移到下方
  text = text.replace(/\s*(?:\[\[[^\]]+\]\][\s、,，與和及]*)+(?=[。；;．]|$)/g, (m) => {
    (m.match(/\[\[[^\]]+\]\]/g) ?? []).forEach(add)
    return ''
  })
  text = text.replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (m, target: string, label?: string) => {
    add(m)
    return label ?? target.split('/').pop()!
  })
  return { text: text.replace(/\s+([。，、；])/g, '$1').trim(), links }
}

const KEY_SECTIONS = ['主要發現', '跨子主題的趨勢', '共同發現']
const OPEN_SECTIONS = ['從哪讀起', '入門路徑', '可驗證的下一步']
const SKIP = ['子主題地圖']  // 大主題頁已用卡片呈現

const slug = (i: number) => `dg-${i}`

export function Toc({ items }: { items: { id: string; label: string }[] }) {
  const [on, setOn] = useState(items[0]?.id)
  useEffect(() => {
    const els = items.map((x) => document.getElementById(x.id)).filter(Boolean) as HTMLElement[]
    const io = new IntersectionObserver((es) => {
      const vis = es.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)
      if (vis[0]) setOn(vis[0].target.id)
    }, { rootMargin: '0px 0px -70% 0px' })
    els.forEach((e) => io.observe(e))
    return () => io.disconnect()
  }, [items])
  return (
    <nav className="dg-toc" aria-label="本頁目錄">
      <div className="dg-toc-h">本頁目錄</div>
      {items.map((x) => (
        <a key={x.id} href={`#${x.id}`} className={x.id === on ? 'on' : ''} aria-current={x.id === on ? 'location' : undefined}
          onClick={(e) => { e.preventDefault(); const el = document.getElementById(x.id); if (el instanceof HTMLDetailsElement) el.open = true; el?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }}>
          {x.label}
        </a>
      ))}
    </nav>
  )
}

function Fold({ id, title, n, open, children }: { id: string; title: string; n: number; open: boolean; children: ReactNode }) {
  return (
    <details id={id} className="dg-fold" open={open}>
      <summary>
        <CaretRight size={14} className="dg-caret" aria-hidden />
        <span className="dg-fold-t">{title}</span>
        {n > 0 && <span className="dg-fold-n">{n} 點</span>}
      </summary>
      <div className="dg-fold-body">{children}</div>
    </details>
  )
}

type Props = {
  md: string; children?: ReactNode
  /** 子主題頁的「總覽」:一句話已在頁首、方法路線另有分頁 → 不重複顯示 */
  omit?: ('lead' | 'routes' | 'findings')[]
  papers?: TopicPaper[]; cards?: Record<string, string>; digests?: Record<string, PaperDigest>
}

export default function TopicDigest({ md, children, omit = [], papers, cards, digests }: Props) {
  const byStem = new Map((papers ?? []).filter((p) => p.stem).map((p) => [p.stem, p]))
  // 路線清單的一行「- [[stem|名]]:說明」→ 可在原地展開精讀的列;對不到論文的行仍以 markdown 顯示
  const routeRows = (list: string) => list.split('\n').filter((l) => l.trim()).map((ln, i) => {
    const m = ln.match(/^\s*[-*]\s+\**\[\[([^\]|\\]+)(?:\\?\|[^\]]*)?\]\]\**\s*[:：]?\s*(.*)$/)
    const p = m && byStem.get(m[1].trim())
    if (!p) return <li key={i} className="rp rp-plain"><ObsidianNote src={ln.replace(/^\s*[-*]\s+/, '')} /></li>
    return <RoutePaperRow key={p.id} p={p} line={m![2]} tldr={cards?.[p.id]} d={digests?.[p.id]} />
  })
  const secs = splitSections(md).filter((s) => !SKIP.includes(s.title))
  if (!secs.some((s) => s.title === '一句話')) {
    return <div className="dg-plain"><ObsidianNote src={md} /></div>  // 舊版筆記
  }
  const leadSec = secs.find((s) => s.title === '一句話')
  const key = secs.find((s) => KEY_SECTIONS.includes(s.title))
  const routesSec = secs.find((s) => s.title === '方法路線')
  // 「依發現」分頁已逐條呈現核心問題 / 分歧 / 洞見 / 未解問題 → 總覽只留其餘章節
  const FINDING_SEC = /核心問題|分歧|矛盾|洞見|尚未解決|未解|一致|共識/
  const rest = secs.filter((s) => s !== leadSec && s !== key && s !== routesSec
    && !(omit.includes('findings') && FINDING_SEC.test(s.title)))
  const lead = omit.includes('lead') ? undefined : leadSec
  const routes = omit.includes('routes') ? undefined : routesSec
  const toc = [
    ...(key ? [{ id: 'dg-key', label: '重點' }] : []),
    ...(children ? [{ id: 'dg-children', label: '子主題' }] : []),
    ...(routes ? [{ id: 'dg-routes', label: '方法路線' }] : []),
    ...rest.map((s, i) => ({ id: slug(i), label: s.title })),
  ]
  const routeBlocks = routes ? routes.body.split(/^### /m).slice(1).map((b) => {
    const nl = b.indexOf('\n')
    const name = b.slice(0, nl < 0 ? undefined : nl).trim()
    const body = nl < 0 ? '' : b.slice(nl + 1)
    const intro = body.split('\n').filter((l) => l.trim() && !/^\s*[-*]\s/.test(l)).join(' ')
    const list = body.split('\n').filter((l) => /^\s*[-*]\s/.test(l)).join('\n')
    return { name, intro, list, n: countItems(list) }
  }) : []

  return (
    <div className="dg-wrap">
      <div className="dg">
        {lead && <div className="dg-lead"><ObsidianNote src={lead.body} /></div>}

        {key && (
          <section id="dg-key" className="dg-sec">
            <h2>讀完要記住的重點</h2>
            <ol className="dg-keys">
              {bullets(key.body).map((b, i) => (
                <li key={i} className="dg-key">
                  <span className="dg-key-n" aria-hidden>{i + 1}</span>
                  {(() => {
                    const { text, links } = splitLinks(b.rest)
                    return (
                      <div>
                        {b.lead && <div className="dg-key-t">{b.lead}</div>}
                        <div className="dg-key-body"><ObsidianNote src={text} /></div>
                        {links.length > 0 && (
                          <div className="dg-key-links">
                            <span className="dg-key-links-h">相關子主題</span>
                            {links.map((l, j) => <ObsidianNote key={j} src={l} />)}
                          </div>
                        )}
                      </div>
                    )
                  })()}
                </li>
              ))}
            </ol>
          </section>
        )}

        {children && <section id="dg-children" className="dg-sec">{children}</section>}

        {routeBlocks.length > 0 && (
          <section id="dg-routes" className="dg-sec">
            <h2>方法路線 <span className="dg-h-n">{routeBlocks.length} 條</span></h2>
            <div className="dg-routes">
              {routeBlocks.map((r) => (
                <div key={r.name} className="dg-route">
                  <div className="dg-route-h"><h3>{r.name}</h3>{r.n > 0 && <span>{r.n} 篇</span>}</div>
                  {r.intro && <p className="dg-route-intro">{r.intro}</p>}
                  {r.list && (byStem.size
                    ? <ul className="dg-route-rows">{routeRows(r.list)}</ul>
                    : <div className="dg-route-list"><ObsidianNote src={r.list} /></div>)}
                </div>
              ))}
            </div>
          </section>
        )}

        {rest.length > 0 && (
          <section className="dg-sec dg-more">
            <h2>延伸細節</h2>
            {rest.map((s, i) => (
              <Fold key={s.title} id={slug(i)} title={s.title} n={countItems(s.body)} open={OPEN_SECTIONS.includes(s.title)}>
                <ObsidianNote src={s.body.replace(/\*\*(\[\[[^\]]+\]\])\*\*/g, '$1')} />
              </Fold>
            ))}
          </section>
        )}
      </div>
      <Toc items={toc} />
    </div>
  )
}

/* 大主題「子主題地圖」:子主題名 → 說明(依筆記中的順序) */
export function topicMap(md: string): { name: string; desc: string }[] {
  const s = splitSections(md).find((x) => x.title === '子主題地圖')
  if (!s) return []
  return bullets(s.body).map((b) => {
    const src = b.lead || b.rest
    const m = src.match(/\[\[([^\]|\\]+)(?:\\?\|([^\]]*))?\]\]/)
    const name = (m?.[1] ?? '').trim()
    const desc = (b.lead ? b.rest : b.rest.replace(/^\*{0,2}\[\[[^\]]*\]\]\*{0,2}\s*(?:（[^）]*）|\([^)]*\))?\s*[:：]?\s*/, ''))
      .replace(/\[\[[^\]|]*\|([^\]]*)\]\]/g, '$1').replace(/\[\[([^\]]*)\]\]/g, '$1').replace(/\*\*/g, '')
    return { name, desc }
  }).filter((x) => x.name)
}
