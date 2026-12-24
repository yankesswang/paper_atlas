import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowLeft, ArrowRight, ArrowUpRight, ListBullets, ShareNetwork, Table, X } from '@phosphor-icons/react'
import type { PaperDigest as Digest, TopicDetail, TopicPaper } from '../api/client'
import { DigestBody, headline } from './PaperDigest'
import { FindingBody, findingTitle } from './TopicNoteInline'
import { PaperMeta, paperHref } from './PaperCard'
import MarkdownMath from './MarkdownMath'
import ObsidianNote from './ObsidianNote'
import './TopicGraphStudio.css'

type Lens = 'findings' | 'routes'
type StageView = 'list' | 'matrix'

type GraphItem = {
  id: string
  lens: Lens
  kind: string
  kindLabel: string
  color: string
  title: string
  bodyMd?: string
  isFinding?: boolean
  papers: TopicPaper[]
}

const FINDING_META: Record<string, { label: string; color: string }> = {
  core: { label: '核心問題', color: '#3b69a8' },
  consensus: { label: '多篇一致', color: '#2f7d57' },
  conflict: { label: '看似矛盾', color: '#d95d39' },
  insight: { label: '合看洞見', color: '#8a56ac' },
  open: { label: '尚未解決', color: '#c27803' },
}

const ROUTE_COLORS = ['#0e7490', '#3b69a8', '#2f7d57', '#d95d39', '#8a56ac', '#c27803', '#be185d', '#4f46e5']

const GENERIC_HEADING_RE = /^(?:第[一二三四五六七八九十\d]+[條個項]?\s*)?(?:核心問題|多篇一致|看似矛盾|合看洞見|尚未解決|關鍵發現|發現|問題|結論)\s*[\d一二三四五六七八九十]*$/

function smartFindingTitle(rawTitle: string, text: string): string {
  const base = findingTitle(rawTitle, text).trim()
  if (base && !GENERIC_HEADING_RE.test(base)) return base
  const clean = (text || '')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\[\[[^|\]]+\|([^\]]+)\]\]/g, '$1')
    .replace(/\[\[([^\]]+)\]\]/g, '$1')
    .replace(/^[-•*#>\s]+/gm, '')
    .trim()
  const firstLine = clean
    .split(/\n+/)
    .map((l) => l.replace(/^(?:結論|主張|核心|重點|原因|問題)\s*[:：]\s*/, '').trim())
    .find((l) => l.length >= 8 && !GENERIC_HEADING_RE.test(l))
  if (!firstLine) return base || '關鍵發現'
  const firstSent = firstLine.split(/[。！？]/)[0]?.trim() || firstLine
  return firstSent.length > 52 ? `${firstSent.slice(0, 52)}…` : firstSent
}

// Digests can contain Markdown tables with their line breaks already collapsed.
function tableSummary(text: string): string {
  const divider = /\|(?:\s*:?-{3,}:?\s*\|){2,}/.exec(text)
  if (!divider) return text
  const count = divider[0].split('|').length - 2
  const head = text.slice(0, divider.index).trimEnd().split('|')
  if (head[head.length - 1] === '') head.pop()
  const headers = head.slice(-count).map(cell => cell.trim())
  const prefix = head.slice(0, -count).join('|').trim()
  const column = headers.indexOf('論文發現')
  if (column < 0) return prefix
  const rows = text.slice(divider.index + divider[0].length).trim().replace(/^\|/, '')
  const findings = rows.split(/\|\s*\|/).map(row => row.split('|')[column]?.trim()).filter(Boolean)
  return [prefix, ...findings].filter(Boolean).join('；')
}

function matrixPreview(md: string, maxLen: number, title = '') {
  const s = (md || '')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\[\[[^|\]]+\|([^\]]+)\]\]/g, '$1')
    .replace(/\[\[([^\]]+)\]\]/g, '$1')
    .replace(/^Gap\s*\d+\s*[:：]\s*/i, '')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\s+/g, ' ')
    .trim()
  const summary = [title, tableSummary(s)].filter(Boolean).join('：')
  let end = maxLen
  for (const match of summary.matchAll(/\$\$[^$]+\$\$|\$[^$]+\$|\\\(.*?\\\)|\\\[.*?\\\]/g)) {
    const start = match.index!
    if (start < end && start + match[0].length > end) {
      end = start || match[0].length
      break
    }
  }
  const preview = summary.length > end ? summary.slice(0, end).trimEnd() + '…' : summary
  if (!preview) return '—'
  return /\$|\\[([]/.test(preview) ? <MarkdownMath safe src={preview} className="tgs-preview" /> : preview
}

function firstProblem(d?: Digest) {
  if (!d?.problem?.length) return '—'
  return matrixPreview(d.problem[0], 92)
}

function firstFinding(d?: Digest) {
  if (!d?.findings?.length) return '—'
  const f = d.findings[0]
  return matrixPreview(f.after, 96, f.t.replace(/\*\*/g, ''))
}

function firstLimit(d?: Digest) {
  if (!d?.limits?.length) return '—'
  return matrixPreview(d.limits[0], 84)
}

export default function TopicGraphStudio({
  data,
  lead,
}: {
  data: TopicDetail
  lead?: string
}) {
  const paperById = useMemo(() => new Map(data.papers.map((p) => [p.id, p])), [data.papers])

  const findingItems = useMemo<GraphItem[]>(() => {
    return (data.findings ?? []).map((f, idx) => {
      const meta = FINDING_META[f.kind] ?? { label: '關鍵發現', color: '#3b69a8' }
      const papers = f.papers.map((pid) => paperById.get(pid)).filter(Boolean) as TopicPaper[]
      return {
        id: `finding:${idx}`,
        lens: 'findings',
        kind: f.kind,
        kindLabel: meta.label,
        color: meta.color,
        title: smartFindingTitle(f.title, f.text),
        bodyMd: f.text,
        isFinding: true,
        papers,
      }
    })
  }, [data.findings, paperById])

  const routeItems = useMemo<GraphItem[]>(() => {
    const inRoute = new Set<string>()
    const items: GraphItem[] = (data.routes ?? []).map((r, idx) => {
      const ids = [...r.papers, ...r.auto]
      ids.forEach((id) => inRoute.add(id))
      const papers = ids.map((pid) => paperById.get(pid)).filter(Boolean) as TopicPaper[]
      return {
        id: `route:${idx}`,
        lens: 'routes',
        kind: 'route',
        kindLabel: `方法路線 ${idx + 1}`,
        color: ROUTE_COLORS[idx % ROUTE_COLORS.length],
        title: r.name,
        bodyMd: r.intro,
        papers,
      }
    })
    const rest = data.papers.filter((p) => !inRoute.has(p.id))
    if (rest.length > 0 && items.length > 0) {
      items.push({
        id: 'route:other',
        lens: 'routes',
        kind: 'route',
        kindLabel: '其他論文',
        color: '#64748b',
        title: '其餘未歸類論文',
        bodyMd: '',
        papers: rest,
      })
    }
    return items
  }, [data.routes, data.papers, paperById])

  const defaultLens: Lens = findingItems.length > 0 ? 'findings' : 'routes'
  const [lens, setLens] = useState<Lens>(defaultLens)
  const [mapExpanded, setMapExpanded] = useState(true)
  const [stageView, setStageView] = useState<StageView>('list')
  const [selectedId, setSelectedId] = useState<string>('center')
  const [drawerPaperId, setDrawerPaperId] = useState<string | null>(null)

  useEffect(() => {
    const nextLens: Lens = findingItems.length > 0 ? 'findings' : 'routes'
    setLens(nextLens)
    const firstItems = nextLens === 'findings' ? findingItems : routeItems
    setSelectedId(firstItems.length > 0 ? firstItems[0].id : 'center')
    setDrawerPaperId(null)
  }, [data.id, findingItems, routeItems])

  // Close drawer with Escape
  useEffect(() => {
    if (!drawerPaperId) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerPaperId(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [drawerPaperId])

  const activeItems = lens === 'findings' ? findingItems : routeItems
  const selectedItem = activeItems.find((it) => it.id === selectedId) ?? null

  const visiblePapers = useMemo(() => {
    if (selectedItem && selectedItem.papers.length > 0) return selectedItem.papers
    return data.papers
  }, [selectedItem, data.papers])

  const drawerPaper = drawerPaperId ? (paperById.get(drawerPaperId) ?? null) : null
  const drawerIndex = drawerPaper ? visiblePapers.findIndex((p) => p.id === drawerPaper.id) : -1

  const drawerLinks = useMemo(() => {
    if (!drawerPaper) return []
    return [...findingItems, ...routeItems].filter((it) => it.papers.some((p) => p.id === drawerPaper.id))
  }, [drawerPaper, findingItems, routeItems])

  const presentKinds = useMemo(() => {
    if (lens !== 'findings') return []
    const seen = new Set<string>()
    return findingItems
      .filter((it) => {
        if (seen.has(it.kind)) return false
        seen.add(it.kind)
        return true
      })
      .map((it) => ({ kind: it.kind, label: it.kindLabel, color: it.color }))
  }, [lens, findingItems])

  const handleSelectItem = (item: GraphItem | null) => {
    if (!item) {
      setSelectedId('center')
      return
    }
    if (item.lens !== lens) setLens(item.lens)
    setSelectedId(item.id)
  }

  const handleSwitchLens = (next: Lens) => {
    setLens(next)
    const list = next === 'findings' ? findingItems : routeItems
    setSelectedId(list.length > 0 ? list[0].id : 'center')
  }

  const drawerDigest = drawerPaper ? data.digests[drawerPaper.id] : undefined
  const drawerCardMd = drawerPaper ? data.cards[drawerPaper.id] : undefined

  return (
    <div className="tgs-studio">
      {/* 1. Top Full-Width Interactive Branch Map */}
      {activeItems.length > 0 && (
        <section className="tgs-map-shell" aria-label="子主題知識分支圖譜">
          <div className="tgs-map-bar">
            <div className="tgs-bar-left">
              <ShareNetwork size={16} weight="duotone" aria-hidden />
              <span className="tgs-bar-title">子主題知識分支</span>
              <span className="tgs-bar-hint">點選分支切換下方論點與論文，點擊任一篇論文滑出精讀抽屜</span>
            </div>
            <div className="tgs-bar-right">
              {findingItems.length > 0 && routeItems.length > 0 && (
                <div className="tgs-seg-group" role="group" aria-label="分支視角">
                  <button
                    type="button"
                    className={`tgs-seg-btn${lens === 'findings' ? ' is-on' : ''}`}
                    onClick={() => handleSwitchLens('findings')}
                  >
                    核心發現 ({findingItems.length})
                  </button>
                  <button
                    type="button"
                    className={`tgs-seg-btn${lens === 'routes' ? ' is-on' : ''}`}
                    onClick={() => handleSwitchLens('routes')}
                  >
                    方法路線 ({routeItems.length})
                  </button>
                </div>
              )}
              <button
                type="button"
                className="tgs-toggle-btn"
                onClick={() => setMapExpanded((v) => !v)}
              >
                {mapExpanded ? '收合分支' : `展開分支 (${activeItems.length})`}
              </button>
            </div>
          </div>

          {mapExpanded && (
            <div className="tgs-map-stage">
              <div className="tgs-hub-row">
                <button
                  type="button"
                  className={`tgs-hub-btn${selectedId === 'center' ? ' is-on' : ''}`}
                  onClick={() => handleSelectItem(null)}
                >
                  <span>{data.name}</span>
                  <span className="tgs-hub-meta">全部 {data.papers.length} 篇</span>
                </button>
                {presentKinds.length > 0 && (
                  <div className="tgs-legend" aria-label="圖例">
                    {presentKinds.map((k) => (
                      <span key={k.kind} className="tgs-legend-item">
                        <span className="tgs-dot" style={{ backgroundColor: k.color }} />
                        {k.label}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="tgs-branch-grid">
                {activeItems.map((item) => {
                  const isSel = selectedId === item.id
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`tgs-branch-card${isSel ? ' is-on' : ''}`}
                      style={{ borderLeftColor: item.color }}
                      aria-pressed={isSel}
                      onClick={() => handleSelectItem(item)}
                    >
                      <div className="tgs-branch-top">
                        <span style={{ color: item.color }}>{item.kindLabel}</span>
                        <span className="tgs-branch-count">{item.papers.length} 篇</span>
                      </div>
                      <div className="tgs-branch-title">{item.title}</div>
                    </button>
                  )
                })}
              </div>
            </div>
          )}
        </section>
      )}

      {/* 2. Clean Frameless Single-Column Stage (Style 2 List + Style 3 Matrix Switcher) */}
      <section className="tgs-stage" aria-label="論點與論文證據">
        <div className="tgs-verdict">
          <div className="tgs-verdict-top">
            <span
              className="tgs-verdict-kicker"
              style={{ color: selectedItem ? selectedItem.color : 'var(--acc)' }}
            >
              <span
                className="tgs-dot"
                style={{ backgroundColor: selectedItem ? selectedItem.color : 'var(--acc)' }}
              />
              {selectedItem ? selectedItem.kindLabel : '子主題核心總覽'}
            </span>
            <span className="tgs-bar-hint">
              依據 {visiblePapers.length} 篇論文
            </span>
          </div>

          <h2 className="tgs-verdict-title">{selectedItem ? selectedItem.title : data.name}</h2>

          {selectedItem ? (
            selectedItem.bodyMd && (
              <div className="tgs-verdict-body">
                {selectedItem.isFinding ? (
                  <FindingBody text={selectedItem.bodyMd} />
                ) : (
                  <ObsidianNote src={selectedItem.bodyMd} />
                )}
              </div>
            )
          ) : (
            <div className="tgs-verdict-body">
              {lead ? (
                <ObsidianNote src={lead} />
              ) : (
                <p>{data.summary || '點選上方分支卡或下方論文列即可深入檢視證據。'}</p>
              )}
            </div>
          )}
        </div>

        {/* Style 2 / Style 3 Switcher Bar */}
        <div className="tgs-stage-toolbar">
          <div className="tgs-stage-count">
            <strong>{selectedItem ? '此分支依據論文' : '本子主題全部論文'}</strong>（{visiblePapers.length} 篇）
            {selectedItem && (
              <button type="button" className="tgs-reset-btn" onClick={() => handleSelectItem(null)}>
                顯示全部 {data.papers.length} 篇
              </button>
            )}
          </div>

          <div className="tgs-seg-group" role="group" aria-label="論文呈現方式">
            <button
              type="button"
              className={`tgs-seg-btn${stageView === 'list' ? ' is-on' : ''}`}
              aria-pressed={stageView === 'list'}
              onClick={() => setStageView('list')}
            >
              <ListBullets size={14} aria-hidden />
              清單閱讀
            </button>
            <button
              type="button"
              className={`tgs-seg-btn${stageView === 'matrix' ? ' is-on' : ''}`}
              aria-pressed={stageView === 'matrix'}
              onClick={() => setStageView('matrix')}
            >
              <Table size={14} aria-hidden />
              橫向對比表
            </button>
          </div>
        </div>

        {/* Style 2: Clean Hairline-Divided Paper List */}
        {stageView === 'list' && (
          <div className="tgs-list">
            {visiblePapers.map((p) => {
              const claim = data.cards[p.id] ? headline(data.cards[p.id]) : ''
              const isAct = drawerPaper?.id === p.id
              return (
                <button
                  key={p.id}
                  type="button"
                  className={`tgs-list-row${isAct ? ' is-active' : ''}`}
                  onClick={() => setDrawerPaperId(p.id)}
                >
                  <div className="tgs-list-main">
                    <div className="tgs-list-head">
                      <span className="tgs-list-venue">{p.venue || p.conf}</span>
                      <span className="tgs-list-title">{p.title_zh || p.title}</span>
                    </div>
                    {claim && <div className="tgs-list-claim">{claim}</div>}
                  </div>
                  <span className="tgs-list-action">
                    精讀 <ArrowRight size={13} aria-hidden />
                  </span>
                </button>
              )
            })}
          </div>
        )}

        {/* Style 3: Horizontal Comparison Matrix */}
        {stageView === 'matrix' && (
          <div className="tgs-matrix-wrap">
            <table className="tgs-matrix">
              <thead>
                <tr>
                  <th>論文</th>
                  <th>要解決什麼</th>
                  <th>核心想法</th>
                  <th>主要發現</th>
                  <th>限制</th>
                </tr>
              </thead>
              <tbody>
                {visiblePapers.map((p) => {
                  const d = data.digests[p.id]
                  const claim = data.cards[p.id] ? headline(data.cards[p.id]) : ''
                  const isAct = drawerPaper?.id === p.id
                  return (
                    <tr
                      key={p.id}
                      className={isAct ? 'is-active' : undefined}
                      onClick={() => setDrawerPaperId(p.id)}
                    >
                      <td>
                        <div className="tgs-matrix-venue">{p.venue || p.conf}</div>
                        <div className="tgs-matrix-paper">{p.title_zh || p.title}</div>
                      </td>
                      <td>{firstProblem(d)}</td>
                      <td>{d?.idea ? matrixPreview(d.idea, 92) : claim ? matrixPreview(claim, 92) : '—'}</td>
                      <td className="tgs-matrix-finding">{firstFinding(d)}</td>
                      <td className="tgs-matrix-muted">{firstLimit(d)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 3. Slide-Over Frameless Side-Peek Drawer (Opens only on click) */}
      {drawerPaper && (
        <>
          <div className="tgs-backdrop" onClick={() => setDrawerPaperId(null)} aria-hidden="true" />
          <aside className="tgs-drawer" role="dialog" aria-modal="true" aria-label="論文精讀抽屜">
            <div className="tgs-drawer-head">
              <span className="tgs-drawer-kicker">
                {drawerPaper.venue || drawerPaper.conf} · 第 {drawerIndex >= 0 ? drawerIndex + 1 : 1} / {visiblePapers.length} 篇
              </span>
              <div className="tgs-drawer-actions">
                {visiblePapers.length > 1 && (
                  <>
                    <button
                      type="button"
                      className="tgs-drawer-btn"
                      aria-label="上一篇論文"
                      disabled={drawerIndex <= 0}
                      onClick={() => {
                        if (drawerIndex > 0) setDrawerPaperId(visiblePapers[drawerIndex - 1].id)
                      }}
                    >
                      <ArrowLeft size={13} />
                    </button>
                    <button
                      type="button"
                      className="tgs-drawer-btn"
                      aria-label="下一篇論文"
                      disabled={drawerIndex < 0 || drawerIndex >= visiblePapers.length - 1}
                      onClick={() => {
                        if (drawerIndex >= 0 && drawerIndex < visiblePapers.length - 1) {
                          setDrawerPaperId(visiblePapers[drawerIndex + 1].id)
                        }
                      }}
                    >
                      <ArrowRight size={13} />
                    </button>
                  </>
                )}
                <button
                  type="button"
                  className="tgs-drawer-btn"
                  aria-label="關閉精讀抽屜"
                  onClick={() => setDrawerPaperId(null)}
                >
                  <X size={13} /> 關閉
                </button>
              </div>
            </div>

            <div className="tgs-drawer-body">
              <div>
                <PaperMeta venue={drawerPaper.venue} type={drawerPaper.type} note={drawerPaper.has_note} />
                <h3 className="tgs-drawer-title">{drawerPaper.title_zh || drawerPaper.title}</h3>
                {drawerPaper.title_zh && <div className="tgs-drawer-en">{drawerPaper.title}</div>}
              </div>

              {drawerCardMd && <p className="tgs-drawer-claim">{headline(drawerCardMd)}</p>}

              {drawerDigest ? (
                <DigestBody d={drawerDigest} />
              ) : (
                <p className="dim" style={{ fontSize: 13.5 }}>
                  這篇論文尚無結構化精讀摘要，可點下方開啟完整論文筆記。
                </p>
              )}

              {drawerLinks.length > 0 && (
                <div className="tgs-drawer-links">
                  <div className="tgs-drawer-links-h">本主題關聯分支（{drawerLinks.length}）</div>
                  {drawerLinks.slice(0, 6).map((lk) => (
                    <button
                      key={lk.id}
                      type="button"
                      className="tgs-drawer-link-btn"
                      onClick={() => {
                        handleSelectItem(lk)
                        setDrawerPaperId(null)
                      }}
                    >
                      <span>
                        <strong style={{ color: lk.color, marginRight: 6 }}>{lk.kindLabel}</strong>
                        {lk.title.length > 28 ? `${lk.title.slice(0, 28)}…` : lk.title}
                      </span>
                      <ArrowUpRight size={13} />
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="tgs-drawer-foot">
              <span className="tgs-bar-hint">按 Esc 關閉</span>
              <Link className="pd-full" to={paperHref(drawerPaper.conf, drawerPaper.pid)}>
                開啟完整筆記 <ArrowRight size={12} />
              </Link>
            </div>
          </aside>
        </>
      )}
    </div>
  )
}
