import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { CaretDown, CaretRight, Graph } from '@phosphor-icons/react'
import type { TopicDetail } from '../api/client'
import type { RelationKind } from '../types'

const REL_META: Record<RelationKind, { label: string; color: string }> = {
  consensus: { label: '一致', color: 'var(--ok)' },
  complementary: { label: '互補', color: 'var(--acc)' },
  condition_diff: { label: '條件差', color: 'var(--hl)' },
  conflict: { label: '衝突', color: 'var(--danger)' },
  terminology_diff: { label: '用語差', color: 'var(--txt-3)' },
  gap: { label: '缺口', color: 'var(--txt-3)' },
}

type EdgeSpec = { id: string; from: string; to: string; color?: string }
type CurveSpec = { id: string; d: string; from: string; to: string; color: string }

function getLineageSet(focusId: string | null, edges: EdgeSpec[]): Set<string> | null {
  if (!focusId) return null
  const out = new Set<string>([focusId])
  let frontier = [focusId]
  while (frontier.length) {
    const next: string[] = []
    for (const id of frontier) {
      for (const e of edges) {
        if (e.from === id && !out.has(e.to)) {
          out.add(e.to)
          next.push(e.to)
        }
      }
    }
    frontier = next
  }
  frontier = [focusId]
  while (frontier.length) {
    const next: string[] = []
    for (const id of frontier) {
      for (const e of edges) {
        if (e.to === id && !out.has(e.from)) {
          out.add(e.from)
          next.push(e.from)
        }
      }
    }
    frontier = next
  }
  return out
}

export default function SynthesisMap({
  data,
  newlyAddedIds,
  activeRelationId,
  onOpenConcept,
  onOpenPaper,
  onSelectRelation,
}: {
  data: TopicDetail
  newlyAddedIds: Set<string>
  activeRelationId: string | null
  onOpenConcept: (slug: string, title: string) => void
  onOpenPaper: (paperId: string) => void
  onSelectRelation: (relId: string) => void
}) {
  const [depth, setDepth] = useState<1 | 2 | 3>(3)
  const [collapsed, setCollapsed] = useState(false)
  const [hoverId, setHoverId] = useState<string | null>(null)
  const [pinnedId, setPinnedId] = useState<string | null>(null)

  const stageRef = useRef<HTMLDivElement>(null)
  const nodeRefs = useRef<Record<string, HTMLElement | null>>({})
  const [curves, setCurves] = useState<CurveSpec[]>([])
  const [svgSize, setSvgSize] = useState<{ w: number; h: number }>({ w: 800, h: 300 })

  const concepts = data.concepts ?? []
  const relations = data.relations ?? []
  const papers = data.papers ?? []

  const qNodeId = 'q:root'

  const edges = useMemo<EdgeSpec[]>(() => {
    const list: EdgeSpec[] = []
    const conceptSources = new Map<string, Set<string>>()
    for (const c of concepts) {
      const cid = `c:${c.slug}`
      list.push({ id: `${qNodeId}->${cid}`, from: qNodeId, to: cid, color: 'var(--acc-line)' })
      conceptSources.set(cid, new Set((c.angles ?? []).map((a) => a.source_id)))
    }

    if (depth >= 2) {
      for (const r of relations) {
        const rid = `r:${r.id}`
        const rSet = new Set(r.source_ids ?? [])
        let linkedConcept = false
        for (const c of concepts) {
          const cid = `c:${c.slug}`
          const cSet = conceptSources.get(cid)
          if (cSet && [...rSet].some((sid) => cSet.has(sid))) {
            list.push({ id: `${cid}->${rid}`, from: cid, to: rid, color: REL_META[r.kind]?.color ?? 'var(--line-strong)' })
            linkedConcept = true
          }
        }
        if (!linkedConcept && concepts.length > 0) {
          // Connect to first concept or directly from question so no relation floats disconnected
          const fallback = `c:${concepts[0].slug}`
          list.push({ id: `${fallback}->${rid}`, from: fallback, to: rid, color: REL_META[r.kind]?.color ?? 'var(--line-strong)' })
        } else if (concepts.length === 0) {
          list.push({ id: `${qNodeId}->${rid}`, from: qNodeId, to: rid, color: REL_META[r.kind]?.color ?? 'var(--line-strong)' })
        }

        if (depth >= 3) {
          for (const pid of r.source_ids ?? []) {
            list.push({ id: `${rid}->p:${pid}`, from: rid, to: `p:${pid}`, color: REL_META[r.kind]?.color ?? 'var(--line-strong)' })
          }
        }
      }
    }
    return list
  }, [concepts, relations, depth])

  const focusId = hoverId || pinnedId || (activeRelationId ? `r:${activeRelationId}` : null)
  const lineage = useMemo(() => getLineageSet(focusId, edges), [focusId, edges])

  const measure = useCallback(() => {
    const stage = stageRef.current
    if (!stage || collapsed) return
    const sr = stage.getBoundingClientRect()
    const nextCurves: CurveSpec[] = []
    for (const e of edges) {
      const fromEl = nodeRefs.current[e.from]
      const toEl = nodeRefs.current[e.to]
      if (!fromEl || !toEl) continue
      const fr = fromEl.getBoundingClientRect()
      const tr = toEl.getBoundingClientRect()
      const x1 = fr.right - sr.left
      const y1 = fr.top + fr.height / 2 - sr.top
      const x2 = tr.left - sr.left
      const y2 = tr.top + tr.height / 2 - sr.top
      const dx = Math.max(24, (x2 - x1) * 0.48)
      const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`
      nextCurves.push({ id: e.id, d, from: e.from, to: e.to, color: e.color || 'var(--line-strong)' })
    }
    setSvgSize({ w: stage.scrollWidth, h: stage.scrollHeight })
    setCurves(nextCurves)
  }, [edges, collapsed])

  useLayoutEffect(() => {
    measure()
  }, [measure, data.id, depth, collapsed])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage) return
    const ro = new ResizeObserver(() => measure())
    ro.observe(stage)
    window.addEventListener('resize', measure)
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [measure])

  const setRef = (id: string) => (el: HTMLElement | null) => {
    nodeRefs.current[id] = el
  }

  const nodeStateClass = (id: string) => {
    if (!lineage) return ''
    return lineage.has(id) ? ' is-lit' : ' is-dim'
  }

  return (
    <section className="panel syn-map-card" aria-label="四層知識關係地圖">
      <header className="syn-map-head">
        <div className="syn-map-title">
          <button
            type="button"
            className="syn-map-toggle"
            aria-expanded={!collapsed}
            onClick={() => setCollapsed((c) => !c)}
          >
            {collapsed ? <CaretRight size={15} /> : <CaretDown size={15} />}
            <Graph size={16} />
            <strong>四層知識關係地圖</strong>
          </button>
          <span className="dim">懸停或點擊節點高亮上下游證據血緣，點概念 / 論文直接於右側剝開</span>
        </div>
        {!collapsed && (
          <div className="seg syn-depth-seg" role="tablist" aria-label="圖譜顯示層深">
            <button type="button" role="tab" aria-selected={depth === 1} className={depth === 1 ? 'on' : ''} onClick={() => setDepth(1)}>
              極簡：問題 + 概念
            </button>
            <button type="button" role="tab" aria-selected={depth === 2} className={depth === 2 ? 'on' : ''} onClick={() => setDepth(2)}>
              中層：+ 論證
            </button>
            <button type="button" role="tab" aria-selected={depth === 3} className={depth === 3 ? 'on' : ''} onClick={() => setDepth(3)}>
              全層：+ 論文
            </button>
          </div>
        )}
      </header>

      {!collapsed && (
        <div
          ref={stageRef}
          className={`syn-map-stage depth-${depth}`}
          onMouseLeave={() => setHoverId(null)}
        >
          <svg
            className="syn-map-svg"
            width={svgSize.w}
            height={svgSize.h}
            viewBox={`0 0 ${svgSize.w} ${svgSize.h}`}
            aria-hidden="true"
          >
            {curves.map((c) => {
              const lit = lineage ? lineage.has(c.from) && lineage.has(c.to) : false
              const dim = lineage ? !lit : false
              return (
                <path
                  key={c.id}
                  d={c.d}
                  fill="none"
                  stroke={lit ? c.color : 'var(--line-strong)'}
                  strokeWidth={lit ? 2.2 : 1.3}
                  strokeOpacity={dim ? 0.16 : lit ? 0.95 : 0.55}
                />
              )
            })}
          </svg>

          {/* Column 0: Question */}
          <div className="syn-map-col">
            <div className="syn-map-col-label">1. 研究問題</div>
            <button
              ref={setRef(qNodeId)}
              type="button"
              className={`syn-map-node node-q${nodeStateClass(qNodeId)}`}
              onMouseEnter={() => setHoverId(qNodeId)}
              onClick={() => setPinnedId((p) => (p === qNodeId ? null : qNodeId))}
            >
              <span className="syn-map-k">問題 · v{data.revision ?? 1}</span>
              <strong>{data.question || data.name}</strong>
            </button>
          </div>

          {/* Column 1: Authority Concepts */}
          <div className="syn-map-col">
            <div className="syn-map-col-label">2. 權威概念（{concepts.length}）</div>
            <div className="syn-map-stack">
              {concepts.map((c) => {
                const nid = `c:${c.slug}`
                return (
                  <button
                    key={c.slug}
                    ref={setRef(nid)}
                    type="button"
                    className={`syn-map-node node-c${nodeStateClass(nid)}`}
                    onMouseEnter={() => setHoverId(nid)}
                    onClick={() => {
                      setPinnedId(nid)
                      onOpenConcept(c.slug, c.canonical_zh)
                    }}
                  >
                    <span className="syn-map-k">概念 · {c.source_count} 篇</span>
                    <strong>{c.canonical_zh}</strong>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Column 2: 6-way Argument Relations */}
          {depth >= 2 && (
            <div className="syn-map-col">
              <div className="syn-map-col-label">3. 論證關係（{relations.length}）</div>
              <div className="syn-map-stack">
                {relations.map((r) => {
                  const nid = `r:${r.id}`
                  const rm = REL_META[r.kind] ?? REL_META.complementary
                  return (
                    <button
                      key={r.id}
                      ref={setRef(nid)}
                      type="button"
                      className={`syn-map-node node-r${nodeStateClass(nid)}`}
                      onMouseEnter={() => setHoverId(nid)}
                      onClick={() => {
                        setPinnedId(nid)
                        onSelectRelation(r.id)
                      }}
                    >
                      <span className="syn-map-k" style={{ color: rm.color }}>
                        {rm.label} · {r.source_ids.length} 篇
                      </span>
                      <strong>{r.title}</strong>
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          {/* Column 3: Source Papers */}
          {depth >= 3 && (
            <div className="syn-map-col">
              <div className="syn-map-col-label">4. 來源論文（{papers.length}）</div>
              <div className="syn-map-stack">
                {papers.map((p) => {
                  const nid = `p:${p.id}`
                  const isNew = newlyAddedIds.has(p.id)
                  return (
                    <button
                      key={p.id}
                      ref={setRef(nid)}
                      type="button"
                      className={`syn-map-node node-p${nodeStateClass(nid)}`}
                      onMouseEnter={() => setHoverId(nid)}
                      onClick={() => {
                        setPinnedId(nid)
                        onOpenPaper(p.id)
                      }}
                    >
                      <div className="syn-map-k-row">
                        <span className="syn-map-k">{p.venue || p.conf}</span>
                        {isNew && <span className="syn-new-badge">NEW</span>}
                      </div>
                      <strong>{p.title_zh || p.title}</strong>
                    </button>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
