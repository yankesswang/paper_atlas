import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  ArrowRight, ArrowsLeftRight, CaretRight, CheckCircle, Copy, Flask, GitBranch,
  Lightbulb, List, Plus, Sparkle,
} from '@phosphor-icons/react'
import { appendTopicNote, patchHypothesis, type TopicDetail } from '../api/client'
import type { HypothesisStatus, RelationKind, SynthesisHypothesis, SynthesisRelation } from '../types'
import ObsidianNote from './ObsidianNote'
import Crumbs from './Crumbs'
import PeelDrawer, { type DrillFrame } from './PeelDrawer'
import SynthesisMap from './SynthesisMap'
import FusionUpdates from './FusionUpdates'
import TopicCompare from './TopicCompare'

type SynTab = 'overview' | 'matrix' | 'raw' | 'compare'

const REL_META: Record<RelationKind, { label: string; tone: string }> = {
  consensus: { label: '一致共識', tone: 'ok' },
  complementary: { label: '互補拼圖', tone: 'acc' },
  condition_diff: { label: '條件差異', tone: 'hl' },
  conflict: { label: '真正衝突', tone: 'danger' },
  terminology_diff: { label: '用語差異', tone: 'muted' },
  gap: { label: '資訊缺口', tone: 'muted' },
}

const HYP_STATUS_META: Record<HypothesisStatus, { label: string; tone: string }> = {
  open: { label: '待驗證', tone: 'muted' },
  testing: { label: '實驗中', tone: 'hl' },
  confirmed: { label: '已證實', tone: 'ok' },
  refuted: { label: '已推翻', tone: 'danger' },
}

function splitToBullets(text: string): string[] {
  const raw = (text || '').split(/\n+/).map((x) => x.replace(/^[-•*]\s*/, '').trim()).filter(Boolean)
  const out: string[] = []
  for (const line of raw) {
    if (line.length > 56 && /[。；]/.test(line)) {
      const parts = line.split(/(?<=[。；])/).map((p) => p.trim()).filter(Boolean)
      out.push(...parts)
    } else {
      out.push(line)
    }
  }
  return out
}

function HypothesisTrackerCard({
  hyp,
  idx,
  onSave,
  saving,
}: {
  hyp: SynthesisHypothesis
  idx: number
  onSave: (idx: number, status: HypothesisStatus, note: string) => void
  saving: boolean
}) {
  const status: HypothesisStatus = hyp.status || 'open'
  const [noteDraft, setNoteDraft] = useState(hyp.result_note || '')
  const [editingNote, setEditingNote] = useState(false)

  useEffect(() => {
    setNoteDraft(hyp.result_note || '')
  }, [hyp.result_note])

  const meta = HYP_STATUS_META[status] ?? HYP_STATUS_META.open

  return (
    <div className={`syn-hyp-track tone-${meta.tone}`}>
      <div className="syn-hyp-top">
        <span className="syn-hyp-num">假說 {idx + 1}</span>
        <div className="syn-hyp-statuses" role="group" aria-label={`假說 ${idx + 1} 驗證狀態`}>
          {(Object.keys(HYP_STATUS_META) as HypothesisStatus[]).map((st) => (
            <button
              key={st}
              type="button"
              disabled={saving}
              className={`syn-st-btn tone-${HYP_STATUS_META[st].tone}${status === st ? ' is-on' : ''}`}
              onClick={() => onSave(idx, st, noteDraft)}
            >
              {HYP_STATUS_META[st].label}
            </button>
          ))}
        </div>
      </div>
      <p className="syn-hyp-t">{hyp.hypothesis}</p>
      <p className="syn-hyp-exp">下一步：{hyp.next_experiment}</p>

      {hyp.result_note && !editingNote && (
        <div className="syn-hyp-note">
          <span>實測紀錄：{hyp.result_note}</span>
          <button type="button" className="btn btn-quiet btn-sm" onClick={() => setEditingNote(true)}>編輯</button>
        </div>
      )}

      {(editingNote || !hyp.result_note) && (
        <form
          className="syn-append-form"
          onSubmit={(e) => {
            e.preventDefault()
            if (!noteDraft.trim() && !hyp.result_note) return
            onSave(idx, status, noteDraft.trim())
            setEditingNote(false)
          }}
        >
          <input
            type="text"
            value={noteDraft}
            onChange={(e) => setNoteDraft(e.target.value)}
            placeholder="+ 寫下實測結果或排除理由（Enter 儲存）…"
          />
          <button type="submit" disabled={saving || (!noteDraft.trim() && noteDraft === (hyp.result_note || ''))}>
            儲存
          </button>
        </form>
      )}
    </div>
  )
}

export default function SynthesisView({
  data,
  onAugment,
  railCollapsed,
  onToggleRail,
}: {
  data: TopicDetail
  onAugment: (addIds?: string[]) => void
  railCollapsed?: boolean
  onToggleRail?: () => void
}) {
  const qc = useQueryClient()
  const [sp] = useSearchParams()
  const [tab, setTab] = useState<SynTab>(() => (sp.get('tab') === 'compare' ? 'compare' : 'overview'))
  const [stack, setStack] = useState<DrillFrame[]>([])

  // Track & evolution state
  const revisions = data.revisions ?? []
  const [selectedRev, setSelectedRev] = useState<number>(() => revisions[revisions.length - 1]?.revision ?? data.revision ?? 1)
  useEffect(() => {
    setSelectedRev(revisions[revisions.length - 1]?.revision ?? data.revision ?? 1)
    setStack([])
    setTab(sp.get('tab') === 'compare' ? 'compare' : 'overview')
  }, [data.id, data.revision, revisions.length]) // eslint-disable-line react-hooks/exhaustive-deps

  // Relations state
  const relations = data.relations ?? []
  const [relFilter, setRelFilter] = useState<RelationKind | 'all'>('all')
  const [openRels, setOpenRels] = useState<Record<string, boolean>>(() =>
    relations.length ? { [relations[0].id]: true } : {},
  )
  const [activeRelId, setActiveRelId] = useState<string | null>(null)
  const [relDrafts, setRelDrafts] = useState<Record<string, string>>({})
  const [pageNoteText, setPageNoteText] = useState('')

  // Matrix state: default first 3 dimensions for clean non-clipped viewing
  const matrix = data.matrix ?? { dimensions: [], rows: [] }
  const [visibleDims, setVisibleDims] = useState<string[]>(() =>
    matrix.dimensions.slice(0, 3).map((d) => d.key),
  )
  const [transpose, setTranspose] = useState(false)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    setVisibleDims(matrix.dimensions.slice(0, 3).map((d) => d.key))
  }, [data.id, matrix.dimensions])

  useEffect(() => {
    if (relations.length) setOpenRels({ [relations[0].id]: true })
  }, [data.id, relations.length])

  const paperMap = useMemo(() => new Map(data.papers.map((p) => [p.id, p])), [data.papers])
  const claimsBySource = data.claims_by_source ?? {}
  const concepts = data.concepts ?? []
  const synthesis = data.synthesis
  const ver = data.verification

  const newlyAddedIds = useMemo(() => {
    if ((data.revision ?? 1) <= 1 || revisions.length < 2) return new Set<string>()
    return new Set(revisions[revisions.length - 1]?.added_papers ?? [])
  }, [data.revision, revisions])

  const activeRevObj = revisions.find((r) => r.revision === selectedRev) ?? revisions[revisions.length - 1]

  const openConcept = (slug: string, title: string) => setStack([{ kind: 'concept', slug, title }])
  const openPaper = (paperId: string, highlightSection?: string) => {
    const p = paperMap.get(paperId)
    setStack([{ kind: 'paper', paperId, title: p?.title_zh || p?.title || paperId, highlightSection }])
  }
  const selectRelationFromMap = (relId: string) => {
    setTab('overview')
    setRelFilter('all')
    setActiveRelId(relId)
    setOpenRels((prev) => ({ ...prev, [relId]: true }))
    setTimeout(() => {
      document.getElementById(`rel-card-${relId}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }, 60)
  }

  const noteM = useMutation({
    mutationFn: ({ text, relId }: { text: string; relId?: string }) => appendTopicNote(data.id, text, relId),
    onSuccess: (_, vars) => {
      if (vars.relId) setRelDrafts((p) => ({ ...p, [vars.relId!]: '' }))
      else setPageNoteText('')
      qc.invalidateQueries({ queryKey: ['topic', data.id] })
    },
  })

  const hypM = useMutation({
    mutationFn: ({ idx, status, note }: { idx: number; status: HypothesisStatus; note: string }) =>
      patchHypothesis(data.id, idx, { status, result_note: note }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['topic', data.id] })
    },
  })

  const relCounts = useMemo(() => {
    const c: Record<string, number> = { all: relations.length }
    for (const r of relations) c[r.kind] = (c[r.kind] ?? 0) + 1
    return c
  }, [relations])

  const shownRelations = useMemo(
    () => (relFilter === 'all' ? relations : relations.filter((r) => r.kind === relFilter)),
    [relations, relFilter],
  )

  const activeDimensions = useMemo(() => {
    const picked = matrix.dimensions.filter((d) => visibleDims.includes(d.key))
    return picked.length ? picked : matrix.dimensions.slice(0, 3)
  }, [matrix.dimensions, visibleDims])

  const toggleDim = (key: string) => {
    setVisibleDims((prev) => {
      if (prev.includes(key)) {
        return prev.length > 1 ? prev.filter((k) => k !== key) : prev
      }
      return [...prev, key]
    })
  }

  const copyMd = async () => {
    await navigator.clipboard.writeText(data.md)
    setCopied(true)
    setTimeout(() => setCopied(false), 1800)
  }

  return (
    <div className="syn-workspace">
      <article className="topic-read fade-in">
        <header className="topic-read-head syn-head">
          <Crumbs items={[
            { label: '問題融合', to: '/fusions' },
            { label: data.name },
          ]} />
          <div className="syn-head-top">
            <div className="syn-head-left">
              {onToggleRail && (
                <button type="button" className="btn btn-ghost btn-sm" onClick={onToggleRail}>
                  <List size={15} />{railCollapsed ? '展開主題清單' : '收合目錄'}
                </button>
              )}
              <div className="syn-q-badge">
                <Sparkle size={14} weight="fill" />
                <span>研究問題 · v{data.revision ?? 1}</span>
              </div>
              {ver && (
                <span className={`tag ${ver.unsupported_after === 0 ? 'tag-agent' : ''}`}>
                  數字核對 {ver.numbers_checked} 處（未佐證 {ver.unsupported_before}→{ver.unsupported_after}）
                </span>
              )}
            </div>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => onAugment()}>
              <Plus size={15} />增量加入新筆記
            </button>
          </div>

          <FusionUpdates tid={data.id} onAdd={(ids) => onAugment(ids)} />
          {data.question && <div className="syn-question">{data.question}</div>}
          <h1>{data.name}</h1>

          {/* Core answer + Decision rules + Belief shift evolution track */}
          <div className="panel syn-track-box">
            <p className="syn-track-answer">{synthesis?.summary || data.summary}</p>
            {(synthesis?.decision_rules ?? []).length > 0 && (
              <div className="syn-rules">
                <div className="syn-rules-lbl">實戰怎麼選（速查規則）</div>
                <div className="syn-rules-grid">
                  {synthesis!.decision_rules!.map((dr, i) => (
                    <div key={i} className="syn-rule-item">
                      <div className="syn-rule-top">
                        <span className="syn-rule-when">若 {dr.when}</span>
                        <ArrowRight size={13} weight="bold" />
                        <strong className="syn-rule-do">{dr.do}</strong>
                      </div>
                      {dr.why && <div className="syn-rule-why">{dr.why}</div>}
                    </div>
                  ))}
                </div>
              </div>
            )}
            {revisions.length > 0 && (
              <div className="syn-track-rev">
                <div className="syn-rev-pills">
                  <span className="syn-track-lbl"><GitBranch size={14} /> 演進軌跡</span>
                  {revisions.map((rv) => (
                    <button
                      key={rv.revision}
                      type="button"
                      className={`syn-rev-pill${selectedRev === rv.revision ? ' is-on' : ''}`}
                      onClick={() => setSelectedRev(rv.revision)}
                    >
                      v{rv.revision} ({rv.paper_count} 篇)
                    </button>
                  ))}
                </div>
                {activeRevObj && (
                  <div className="syn-rev-shift">
                    <strong>{activeRevObj.change_summary}</strong>
                    <p>{activeRevObj.belief_shift}</p>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Source Recipe Bar (click any source to peel open drawer) */}
          <div className="syn-recipe">
            <span className="syn-recipe-lbl">融合來源（點擊原地剝開主張與原筆記）</span>
            <div className="syn-recipe-chips">
              {data.papers.map((p) => {
                const cnt = (claimsBySource[p.id] ?? []).length
                const isNew = newlyAddedIds.has(p.id)
                return (
                  <button key={p.id} type="button" className="syn-recipe-chip" onClick={() => openPaper(p.id)}>
                    {isNew && <span className="syn-new-badge">NEW</span>}
                    <span className="syn-recipe-t">{p.title_zh || p.title}</span>
                    {cnt > 0 && <span className="num dim">{cnt}</span>}
                  </button>
                )
              })}
            </div>
          </div>
        </header>

        <div className="seg topic-tabs" role="tablist">
          <button role="tab" aria-selected={tab === 'overview'} className={tab === 'overview' ? 'on' : ''} onClick={() => setTab('overview')}>
            脈絡總覽
          </button>
          <button role="tab" aria-selected={tab === 'matrix'} className={tab === 'matrix' ? 'on' : ''} onClick={() => setTab('matrix')}>
            對照矩陣 <span className="num">{matrix.rows.length}</span>
          </button>
          <button role="tab" aria-selected={tab === 'raw'} className={tab === 'raw' ? 'on' : ''} onClick={() => setTab('raw')}>
            Obsidian 原文
          </button>
          {((data.snapshot_count ?? 0) > 0 || revisions.length > 1) && (
            <button role="tab" aria-selected={tab === 'compare'} className={tab === 'compare' ? 'on' : ''} onClick={() => setTab('compare')}>
              前後對比{(data.snapshot_count ?? 0) > 1 && <span className="num">{data.snapshot_count}</span>}
            </button>
          )}
        </div>

        {tab === 'overview' && (
          <div className="syn-overview">
            <SynthesisMap
              data={data}
              newlyAddedIds={newlyAddedIds}
              activeRelationId={activeRelId}
              onOpenConcept={openConcept}
              onOpenPaper={(pid) => openPaper(pid)}
              onSelectRelation={selectRelationFromMap}
            />

            {/* Peelable Argument Relations */}
            <section className="syn-sec">
              <div className="syn-sec-head">
                <div>
                  <h2>跨來源論證核心（點擊展開與剝開原筆記）</h2>
                  <p className="dim">每條關係拆為短句並區分一致 / 互補 / 條件差異 / 用語差異 / 衝突 / 缺口，底部可直接寫入批註。</p>
                </div>
                <div className="mchips" style={{ marginBottom: 0 }}>
                  <button type="button" className={`chip-btn${relFilter === 'all' ? ' on' : ''}`} onClick={() => setRelFilter('all')}>
                    全部 <span className="num">{relCounts.all ?? 0}</span>
                  </button>
                  {(Object.keys(REL_META) as RelationKind[]).map((k) => (
                    <button
                      key={k}
                      type="button"
                      className={`chip-btn${relFilter === k ? ' on' : ''}`}
                      onClick={() => setRelFilter(k)}
                    >
                      {REL_META[k].label} <span className="num">{relCounts[k] ?? 0}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="peel-rel-list">
                {shownRelations.map((rel: SynthesisRelation, idx: number) => {
                  const meta = REL_META[rel.kind] ?? REL_META.complementary
                  const isOpen = Boolean(openRels[rel.id])
                  const bullets = splitToBullets(rel.summary)
                  return (
                    <div
                      key={rel.id}
                      id={`rel-card-${rel.id}`}
                      className={`panel peel-rel-card tone-${meta.tone}${isOpen ? ' is-open' : ''}${activeRelId === rel.id ? ' is-active' : ''}`}
                    >
                      <button
                        type="button"
                        className="peel-rel-head"
                        onClick={() => setOpenRels((p) => ({ ...p, [rel.id]: !p[rel.id] }))}
                      >
                        <span className="peel-rel-num">{String(idx + 1).padStart(2, '0')}</span>
                        <div className="peel-rel-titlewrap">
                          <div className="peel-rel-meta">
                            <span className={`syn-rel-badge tone-${meta.tone}`}>{meta.label}</span>
                            <span className="dim">{rel.source_ids.length} 篇佐證</span>
                            {rel.conditions_compared && <span className="dim">· {rel.conditions_compared}</span>}
                          </div>
                          <strong>{rel.title}</strong>
                          {rel.plain_takeaway && (
                            <div className="peel-rel-takeaway">
                              <span>白話結論：</span>{rel.plain_takeaway}
                            </div>
                          )}
                          <ul className="peel-bullet-list">
                            {bullets.map((b, bi) => <li key={bi}>{b}</li>)}
                          </ul>
                          {rel.so_what && (
                            <div className="peel-rel-sowhat">
                              <strong>實戰啟示：</strong>{rel.so_what}
                            </div>
                          )}
                        </div>
                        <CaretRight size={16} className={`peel-rel-chev${isOpen ? ' rot' : ''}`} />
                      </button>

                      {isOpen && (
                        <div className="peel-rel-body">
                          <div className="peel-rel-ev-list">
                            {rel.source_ids.map((sid) => {
                              const p = paperMap.get(sid)
                              const firstClaim = (claimsBySource[sid] ?? [])[0]
                              const secHint = firstClaim?.location?.section
                              return (
                                <div key={sid} className="peel-rel-ev">
                                  <div className="peel-rel-ev-top">
                                    <strong>{p?.title_zh || p?.title || sid}</strong>
                                    {firstClaim?.metric_or_number && (
                                      <span className="tag">{firstClaim.metric_or_number}</span>
                                    )}
                                  </div>
                                  {firstClaim && <p>{firstClaim.claim}</p>}
                                  <button
                                    type="button"
                                    className="peel-drill-btn"
                                    onClick={() => openPaper(sid, secHint)}
                                  >
                                    剝開原筆記{secHint ? `（${secHint}）` : ''} <ArrowRight size={12} />
                                  </button>
                                </div>
                              )
                            })}
                          </div>

                          {(rel.user_notes ?? []).length > 0 && (
                            <div className="syn-notes-box">
                              {rel.user_notes.map((n) => (
                                <div key={n.id} className="syn-note-item">
                                  <span className="num dim">{n.created_at.slice(0, 10)}</span>
                                  <span>{n.text}</span>
                                </div>
                              ))}
                            </div>
                          )}

                          <form
                            className="syn-append-form"
                            onSubmit={(e) => {
                              e.preventDefault()
                              const val = (relDrafts[rel.id] || '').trim()
                              if (!val || noteM.isPending) return
                              noteM.mutate({ text: val, relId: rel.id })
                            }}
                          >
                            <input
                              type="text"
                              value={relDrafts[rel.id] || ''}
                              onChange={(e) => setRelDrafts((p) => ({ ...p, [rel.id]: e.target.value }))}
                              placeholder="+ 追加一條實測或判斷列點（Enter 立即寫入）…"
                            />
                            <button type="submit" disabled={!(relDrafts[rel.id] || '').trim() || noteM.isPending}>
                              Append
                            </button>
                          </form>
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </section>

            {/* Two-column split: Inferences vs Hypothesis Verification Tracker */}
            <section className="syn-two-col">
              <div className="panel syn-block syn-block-inf">
                <h2><Lightbulb size={18} />跨來源推論與證據支撐</h2>
                <p className="dim" style={{ marginBottom: 10 }}>明確區分「原文證據共識」與「跨篇綜合推論」，點擊論文可原地核對。</p>
                <ul className="syn-list">
                  {(synthesis?.inferences ?? []).map((inf, i) => (
                    <li key={i}>
                      <div className="syn-inf-row">
                        <span className={`tag ${inf.confidence === 'high' ? 'tag-agent' : ''}`}>
                          {inf.confidence === 'high' ? '高信心推論' : '待補強推論'}
                        </span>
                        <p>{inf.text}</p>
                      </div>
                      <div className="syn-pills">
                        {inf.basis_sources.map((sid) => {
                          const p = paperMap.get(sid)
                          return (
                            <button key={sid} type="button" className="syn-pill" onClick={() => openPaper(sid)}>
                              {p?.title_zh || p?.title || sid}
                            </button>
                          )
                        })}
                      </div>
                    </li>
                  ))}
                  {(synthesis?.current_understanding ?? []).map((u, i) => (
                    <li key={`u-${i}`}>
                      <div className="syn-inf-row">
                        <span className="tag"><CheckCircle size={12} /> 證據共識</span>
                        <p>{u.text}</p>
                      </div>
                      <div className="syn-pills">
                        {u.source_ids.map((sid) => {
                          const p = paperMap.get(sid)
                          return (
                            <button key={sid} type="button" className="syn-pill" onClick={() => openPaper(sid)}>
                              {p?.title_zh || p?.title || sid}
                            </button>
                          )
                        })}
                      </div>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="panel syn-block syn-block-hyp">
                <h2><Flask size={18} />假說驗證追蹤板</h2>
                <p className="dim" style={{ marginBottom: 10 }}>點擊狀態切換追蹤進度（待驗證 / 實驗中 / 已證實 / 已推翻），同步寫回筆記。</p>
                <div className="syn-hyps">
                  {(synthesis?.hypotheses ?? []).map((h, i) => (
                    <HypothesisTrackerCard
                      key={i}
                      hyp={h}
                      idx={i}
                      saving={hypM.isPending}
                      onSave={(idx, status, note) => hypM.mutate({ idx, status, note })}
                    />
                  ))}
                </div>
              </div>
            </section>

            {/* Bottom: Reading order + Whole-page notes */}
            <section className="syn-two-col">
              {(synthesis?.reading_order ?? []).length > 0 && (
                <div className="panel syn-block">
                  <h2>建議閱讀順序</h2>
                  <ol className="syn-order">
                    {synthesis!.reading_order.map((ro, i) => {
                      const p = paperMap.get(ro.source_id)
                      return (
                        <li key={i}>
                          <button type="button" className="syn-inline-link" onClick={() => openPaper(ro.source_id)}>
                            {p?.title_zh || p?.title || ro.source_id}
                          </button>
                          <span> — {ro.why}</span>
                        </li>
                      )
                    })}
                  </ol>
                </div>
              )}

              <div className="panel syn-block">
                <h2>整頁研究筆記與權威概念</h2>
                {concepts.length > 0 && (
                  <div className="syn-pills" style={{ marginBottom: 12 }}>
                    {concepts.map((c) => (
                      <button
                        key={c.slug}
                        type="button"
                        className="syn-pill"
                        onClick={() => openConcept(c.slug, c.canonical_zh)}
                      >
                        {c.canonical_zh}（{c.source_count}）
                      </button>
                    ))}
                  </div>
                )}
                {(data.user_notes ?? []).length > 0 && (
                  <div className="syn-notes-box" style={{ marginBottom: 10 }}>
                    {data.user_notes!.map((n) => (
                      <div key={n.id} className="syn-note-item">
                        <span className="num dim">{n.created_at.slice(0, 10)}</span>
                        {n.relation_id && <span className="tag">{n.relation_id}</span>}
                        <span>{n.text}</span>
                      </div>
                    ))}
                  </div>
                )}
                <form
                  className="syn-append-form"
                  onSubmit={(e) => {
                    e.preventDefault()
                    if (!pageNoteText.trim() || noteM.isPending) return
                    noteM.mutate({ text: pageNoteText.trim() })
                  }}
                >
                  <input
                    type="text"
                    value={pageNoteText}
                    onChange={(e) => setPageNoteText(e.target.value)}
                    placeholder="+ 新增整頁研究判斷或待辦（Enter 立即寫入）…"
                  />
                  <button type="submit" disabled={!pageNoteText.trim() || noteM.isPending}>
                    Append
                  </button>
                </form>
              </div>
            </section>
          </div>
        )}

        {tab === 'matrix' && (
          <section className="syn-sec">
            <div className="syn-bar">
              <div className="mchips" style={{ marginBottom: 0 }}>
                {matrix.dimensions.map((d) => (
                  <button
                    key={d.key}
                    type="button"
                    className={`chip-btn${visibleDims.includes(d.key) ? ' on' : ''}`}
                    onClick={() => toggleDim(d.key)}
                  >
                    {d.label}
                  </button>
                ))}
                <button
                  type="button"
                  className="btn btn-quiet btn-sm"
                  onClick={() => setVisibleDims(matrix.dimensions.map((d) => d.key))}
                >
                  全部維度 ({matrix.dimensions.length})
                </button>
              </div>
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setTranspose((v) => !v)}>
                <ArrowsLeftRight size={14} />{transpose ? '切換為「論文為列」' : '切換為「維度為列」'}
              </button>
            </div>

            {!transpose ? (
              <div className="syn-table-wrap">
                <table className="syn-table">
                  <thead>
                    <tr>
                      <th>來源論文（點擊右側剝開）</th>
                      {activeDimensions.map((d) => (
                        <th key={d.key} title={d.description}>{d.label}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {matrix.rows.map((r) => {
                      const claims = claimsBySource[r.source_id] ?? []
                      return (
                        <tr key={r.source_id}>
                          <td className="syn-src-cell">
                            <button
                              type="button"
                              className="syn-src-btn"
                              onClick={() => openPaper(r.source_id)}
                            >
                              <strong>{r.source_title}</strong>
                              <span className="dim">
                                {r.location_hint} · {claims.length} 條主張 · 剝開原筆記 →
                              </span>
                            </button>
                          </td>
                          {activeDimensions.map((d) => (
                            <td key={d.key}>{r.cells[d.key] || '—'}</td>
                          ))}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="syn-table-wrap">
                <table className="syn-table">
                  <thead>
                    <tr>
                      <th>比較維度</th>
                      {matrix.rows.map((r) => (
                        <th key={r.source_id}>
                          <button type="button" className="syn-inline-link" onClick={() => openPaper(r.source_id)}>
                            {r.source_title}
                          </button>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeDimensions.map((d) => (
                      <tr key={d.key}>
                        <td className="syn-src-cell">
                          <strong>{d.label}</strong>
                          <span className="dim">{d.description}</span>
                        </td>
                        {matrix.rows.map((r) => (
                          <td key={r.source_id}>{r.cells[d.key] || '—'}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {tab === 'raw' && (
          <section className="syn-sec">
            <div className="syn-bar">
              <span className="dim">已同步寫入 Obsidian Vault Markdown（表格 wikilink 已自動跳脫）。</span>
              <button type="button" className="btn btn-ghost btn-sm" onClick={copyMd}>
                <Copy size={14} />{copied ? '已複製' : '複製 Markdown'}
              </button>
            </div>
            <div className="panel" style={{ padding: 20 }}>
              <ObsidianNote src={data.md} />
            </div>
          </section>
        )}

        {tab === 'compare' && <TopicCompare topicId={data.id} />}
      </article>

      <PeelDrawer
        stack={stack}
        papersById={paperMap}
        claimsBySource={claimsBySource}
        onPop={() => setStack((p) => p.slice(0, -1))}
        onJumpTo={(idx) => setStack((p) => p.slice(0, idx + 1))}
        onPush={(frame) => setStack((p) => [...p, frame])}
        onClose={() => setStack([])}
      />
    </div>
  )
}
