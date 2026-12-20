import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import {
  ArrowLeft, ArrowRight, ArrowSquareOut, ArrowsOutSimple, BookOpen, CaretRight,
  Check, CheckCircle, Prohibit, Sparkle, Stack, Warning, X,
} from '@phosphor-icons/react'
import { getConceptPage, getPaperSections, type TopicPaper } from '../api/client'
import { locateClaims } from '../api/writing'
import type { FusionClaim } from '../types'
import ObsidianNote from './ObsidianNote'
import { paperHref } from './PaperCard'
import { parseScopeBoundary, splitStepLabel, toBullets } from './textBullets'
import { TextSkeleton } from './ui'

export type DrillFrame =
  | { kind: 'concept'; slug: string; title: string }
  | { kind: 'paper'; paperId: string; title: string; highlightSection?: string }

const EV_LABEL: Record<string, string> = {
  experiment: '實證實驗',
  ablation: '消融驗證',
  theory: '理論推導',
  observation: '現象觀察',
  speculation: '作者推測',
}

function sectionMatches(secTitle: string, targetHint?: string): boolean {
  if (!targetHint) return false
  const cleanSec = secTitle.replace(/\s+/g, '').toLowerCase()
  const parts = targetHint
    .split(/[/|｜,，]+/)
    .map((p) => p.replace(/\s+/g, '').toLowerCase())
    .filter((p) => p.length >= 2)
  return parts.some((p) => cleanSec.includes(p) || p.includes(cleanSec))
}

function ConceptLayer({
  slug,
  onPush,
}: {
  slug: string
  onPush: (frame: DrillFrame) => void
}) {
  const q = useQuery({ queryKey: ['concept-page', slug], queryFn: () => getConceptPage(slug) })
  if (q.isLoading) return <TextSkeleton lines={8} />
  if (q.error || !q.data) return <p className="dim">載入概念頁失敗。</p>
  const d = q.data

  const scope = parseScopeBoundary(d.scope_note || '')
  const defBullets = toBullets(d.definition || '')
  const mechBullets = toBullets(d.mechanism || '')

  return (
    <div className="peel-body">
      <div className="peel-head-block">
        <div className="meta" style={{ marginBottom: 6 }}>
          <span className="tag tag-agent">權威概念 v{d.revision}</span>
          <span className="tag">{d.relative_index.length} 條相對索引</span>
        </div>
        <h3>{d.canonical_zh}</h3>
        {d.canonical_en && <div className="dim" style={{ fontSize: 13 }}>{d.canonical_en}</div>}
        {d.aliases.length > 0 && (
          <div className="cp-alias-inline">
            <span>見：</span>
            {d.aliases.map((a) => <span key={a} className="cp-alias-tag">{a}</span>)}
          </div>
        )}
      </div>

      {(d.plain_summary || d.why_it_matters || d.concrete_example) && (
        <div className="cp-plain-hero">
          {d.plain_summary && (
            <div className="cp-plain-lead">
              <span className="cp-plain-badge">一句白話</span>
              <p>{d.plain_summary}</p>
            </div>
          )}
          {(d.why_it_matters || d.concrete_example) && (
            <div className="cp-plain-meta">
              {d.why_it_matters && (
                <div className="cp-plain-row">
                  <strong>解決痛點</strong>
                  <span>{d.why_it_matters}</span>
                </div>
              )}
              {d.concrete_example && (
                <div className="cp-plain-row">
                  <strong>舉個例子</strong>
                  <span>{d.concrete_example}</span>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {(scope.includes.length > 0 || scope.excludes.length > 0) && (
        <div className="cp-summary-card cp-scope-card">
          <h4>範圍界定</h4>
          {scope.includes.length > 0 && (
            <div className="cp-scope-group is-in">
              <div className="cp-scope-lbl"><Check size={13} weight="bold" /> 涵蓋範圍</div>
              <ul className="cp-bullet-list">{scope.includes.map((b, i) => <li key={i}>{b}</li>)}</ul>
            </div>
          )}
          {scope.excludes.length > 0 && (
            <div className="cp-scope-group is-out">
              <div className="cp-scope-lbl"><Prohibit size={13} weight="bold" /> 邊界排除 / 區別</div>
              <ul className="cp-bullet-list">{scope.excludes.map((b, i) => <li key={i}>{b}</li>)}</ul>
            </div>
          )}
        </div>
      )}

      {defBullets.length > 0 && (
        <div className="peel-sec">
          <h4>核心定義</h4>
          <ul className="cp-bullet-list">{defBullets.map((b, i) => <li key={i}>{b}</li>)}</ul>
        </div>
      )}

      {mechBullets.length > 0 && (
        <div className="peel-sec">
          <h4>運作機制</h4>
          <ol className="cp-step-list">
            {mechBullets.map((b, i) => {
              const part = splitStepLabel(b)
              return (
                <li key={i}>
                  <span className="cp-step-n">{String(i + 1).padStart(2, '0')}</span>
                  <span>
                    {part.label && <strong className="cp-step-lbl">{part.label}：</strong>}
                    {part.body}
                  </span>
                </li>
              )
            })}
          </ol>
        </div>
      )}

      {(d.broader.length > 0 || d.narrower.length > 0 || d.related.length > 0) && (
        <div className="peel-sec">
          <h4>SKOS 關聯（點擊繼續剝開）</h4>
          <div className="cp-skos">
            {d.broader.length > 0 && (
              <div><span className="dim">BT 上位：</span>{d.broader.map((p) => (
                <button key={p.slug} type="button" className="syn-pill" onClick={() => onPush({ kind: 'concept', slug: p.slug, title: p.canonical_zh || p.slug })}>
                  {p.canonical_zh || p.slug}
                </button>
              ))}</div>
            )}
            {d.narrower.length > 0 && (
              <div><span className="dim">NT 下位：</span>{d.narrower.map((p) => (
                <button key={p.slug} type="button" className="syn-pill" onClick={() => onPush({ kind: 'concept', slug: p.slug, title: p.canonical_zh || p.slug })}>
                  {p.canonical_zh || p.slug}
                </button>
              ))}</div>
            )}
            {d.related.length > 0 && (
              <div><span className="dim">RT 相關：</span>{d.related.map((p) => (
                <button key={p.slug} type="button" className="syn-pill" onClick={() => onPush({ kind: 'concept', slug: p.slug, title: p.canonical_zh || p.slug })}>
                  {p.canonical_zh || p.slug}
                </button>
              ))}</div>
            )}
          </div>
        </div>
      )}

      {d.relative_index.length > 0 && (
        <div className="peel-sec">
          <h4>相對索引（不同來源下的切入角度）</h4>
          <div className="peel-ri-list">
            {d.relative_index.map((ri, idx) => (
              <div key={idx} className="peel-ri-card">
                <div className="peel-ri-top">
                  <strong>{ri.angle}</strong>
                  {ri.domain_path && <span className="dim">{ri.domain_path}</span>}
                </div>
                <ul className="cp-bullet-list">
                  {toBullets(ri.note || '').map((b, bi) => <li key={bi}>{b}</li>)}
                </ul>
                <button
                  type="button"
                  className="peel-drill-btn"
                  onClick={() => onPush({
                    kind: 'paper',
                    paperId: ri.source_id,
                    title: ri.paper?.title_zh || ri.paper?.title || ri.source_title || ri.source_id,
                    highlightSection: ri.location,
                  })}
                >
                  剝開原筆記：{ri.paper?.title_zh || ri.source_title || ri.source_id}
                  {ri.location ? `（${ri.location}）` : ''} <ArrowRight size={12} />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {d.failure_modes.length > 0 && (
        <div className="peel-sec">
          <h4>常見失敗條件</h4>
          <ul className="cp-ul">{d.failure_modes.map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
      )}

      <div className="peel-foot">
        <Link to={`/concepts/${encodeURIComponent(slug)}`} className="btn btn-ghost btn-sm">
          前往概念詞表管理別名 <ArrowSquareOut size={14} />
        </Link>
      </div>
    </div>
  )
}

function PaperLayer({
  paperId,
  paper,
  claims,
  highlightSection,
}: {
  paperId: string
  paper?: TopicPaper
  claims: FusionClaim[]
  highlightSection?: string
}) {
  const [tab, setTab] = useState<'claims' | 'sections'>(highlightSection ? 'sections' : 'claims')
  const [activeHint, setActiveHint] = useState<string | undefined>(highlightSection)
  const hitRef = useRef<HTMLDivElement | null>(null)
  // 主張 → 原文頁碼：按需比對（首次要下載並索引 PDF，所以不自動跑）
  const locateM = useMutation({ mutationFn: () => locateClaims(paperId) })
  const located = locateM.data?.paper_id === paperId ? locateM.data.locations : {}

  useEffect(() => {
    setActiveHint(highlightSection)
    setTab(highlightSection || claims.length === 0 ? 'sections' : 'claims')
  }, [paperId, highlightSection, claims.length])

  const [conf, ...rest] = paperId.split(':')
  const pid = paper?.pid || rest.join(':')
  const pConf = paper?.conf || conf

  const secQ = useQuery({
    queryKey: ['paper-sections', pConf, pid],
    queryFn: () => getPaperSections(pConf, pid),
    staleTime: 5 * 60_000,
  })

  const matchedIndex = useMemo(() => {
    const secs = secQ.data?.sections ?? []
    if (!activeHint) return -1
    return secs.findIndex((s) => sectionMatches(s.title, activeHint))
  }, [secQ.data, activeHint])

  useEffect(() => {
    if (tab !== 'sections' || matchedIndex < 0) return
    const t = setTimeout(() => {
      hitRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }, 80)
    return () => clearTimeout(t)
  }, [tab, matchedIndex, secQ.data])

  return (
    <div className="peel-body">
      <div className="peel-head-block">
        <div className="meta" style={{ marginBottom: 6 }}>
          <span className="tag">{paper?.venue || pConf}</span>
          <span className="tag">{claims.length} 條帶條件主張</span>
        </div>
        <h3>{paper?.title_zh || secQ.data?.title_zh || paper?.title || paperId}</h3>
        {(paper?.title_zh || secQ.data?.title_zh) && (
          <div className="dim" style={{ fontSize: 12.5 }}>{paper?.title || secQ.data?.title}</div>
        )}
      </div>

      <div className="seg" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'claims'}
          className={tab === 'claims' ? 'on' : ''}
          onClick={() => setTab('claims')}
        >
          <Sparkle size={14} /> 帶條件主張 ({claims.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'sections'}
          className={tab === 'sections' ? 'on' : ''}
          onClick={() => setTab('sections')}
        >
          <BookOpen size={14} /> 原筆記章節 ({secQ.data?.sections.length ?? '…'})
        </button>
      </div>

      {tab === 'claims' ? (
        <div className="peel-claims-list">
          {claims.length > 0 && claims.some((c) => !c.pdf && !located[c.id]) && (
            <div className="peel-locate">
              <button type="button" className="btn btn-sm" disabled={locateM.isPending} onClick={() => locateM.mutate()}>
                {locateM.isPending ? '正在比對原文…' : '在原文 PDF 中定位這些主張'}
              </button>
              {locateM.data && <span className="dim">找到 {locateM.data.found} / {locateM.data.total} 條的頁碼</span>}
              {locateM.isError && <span className="dim">讀不到這篇的原文 PDF，請改看筆記章節。</span>}
            </div>
          )}
          {claims.length === 0 ? (
            <p className="dim">尚未抽取結構化主張，請切到「原筆記章節」閱讀全文。</p>
          ) : (
            claims.map((c) => {
              const conds = [
                c.conditions?.model && `模型: ${c.conditions.model}`,
                c.conditions?.dataset && `資料集: ${c.conditions.dataset}`,
                c.conditions?.task && `任務: ${c.conditions.task}`,
                c.conditions?.budget_or_setting && `設定: ${c.conditions.budget_or_setting}`,
              ].filter(Boolean)
              return (
                <div key={c.id} className="syn-claim">
                  <div className="syn-claim-head">
                    <span className="syn-ev-badge">{EV_LABEL[c.evidence_type] ?? c.evidence_type}</span>
                    {c.location?.section && (
                      <button
                        type="button"
                        className="peel-sec-jump"
                        onClick={() => {
                          setActiveHint(c.location.section)
                          setTab('sections')
                        }}
                      >
                        定位至：{c.location.section} →
                      </button>
                    )}
                    {(() => {
                      const loc = c.pdf ?? (located[c.id]?.found ? { page: located[c.id].page!, url: located[c.id].url } : null)
                      return loc && (
                        <a className="peel-pdf" href={loc.url} target="_blank" rel="noreferrer">
                          原文第 {loc.page} 頁<ArrowSquareOut size={12} />
                        </a>
                      )
                    })()}
                    {c.verified ? (
                      <span className="syn-ver ok"><CheckCircle size={13} />核對通過</span>
                    ) : (
                      <span className="syn-ver warn"><Warning size={13} />待複核</span>
                    )}
                  </div>
                  <p className="syn-claim-txt">{c.claim}</p>
                  {c.metric_or_number && <div className="syn-claim-num">關鍵數據：{c.metric_or_number}</div>}
                  {conds.length > 0 && (
                    <div className="syn-conds">{conds.map((x) => <span key={x} className="tag">{x}</span>)}</div>
                  )}
                  {c.location?.quote && <blockquote className="syn-quote">「{c.location.quote}」</blockquote>}
                </div>
              )
            })
          )}
        </div>
      ) : (
        <div className="peel-sections">
          {secQ.isLoading && <TextSkeleton lines={10} />}
          {secQ.error && <p className="dim">無法讀取原筆記章節。</p>}
          {secQ.data?.sections.map((sec, idx) => {
            const isHit = idx === matchedIndex
            return (
              <div
                key={sec.id}
                ref={isHit ? hitRef : undefined}
                className={`peel-section${isHit ? ' is-hit' : ''}`}
              >
                <div className="peel-section-head">
                  <strong>{sec.title}</strong>
                  {isHit && <span className="syn-new-badge">佐證章節</span>}
                </div>
                <ObsidianNote src={sec.body} />
              </div>
            )
          })}
        </div>
      )}

      <div className="peel-foot">
        <Link to={paperHref(pConf, pid)} className="btn btn-ghost btn-sm">
          另開完整論文頁 <ArrowSquareOut size={14} />
        </Link>
      </div>
    </div>
  )
}

export default function PeelDrawer({
  stack,
  papersById,
  claimsBySource,
  onPop,
  onJumpTo,
  onPush,
  onClose,
}: {
  stack: DrillFrame[]
  papersById: Map<string, TopicPaper>
  claimsBySource: Record<string, FusionClaim[]>
  onPop: () => void
  onJumpTo: (idx: number) => void
  onPush: (frame: DrillFrame) => void
  onClose: () => void
}) {
  const [wide, setWide] = useState(false)
  const current = stack[stack.length - 1] ?? null

  useEffect(() => {
    if (!current) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [current, onClose])

  if (!current) return null

  return (
    <aside className={`panel peel-drawer${wide ? ' is-wide' : ''} fade-in`} aria-label="逐層溯源剝開面板">
      <header className="peel-header">
        <div className="peel-nav">
          {stack.length > 1 && (
            <button type="button" className="icon-btn" onClick={onPop} title="回到上一層" aria-label="回到上一層">
              <ArrowLeft size={16} />
            </button>
          )}
          <span className="peel-depth-tag">
            <Stack size={14} /> 第 {stack.length} 層 · {current.kind === 'concept' ? '權威概念' : '原始論文筆記'}
          </span>
        </div>
        <div className="peel-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={() => setWide((w) => !w)}
            title={wide ? '縮小面板' : '放大閱讀模式'}
            aria-label={wide ? '縮小面板' : '放大閱讀模式'}
          >
            <ArrowsOutSimple size={16} />
          </button>
          <button type="button" className="icon-btn" onClick={onClose} title="關閉抽屜" aria-label="關閉抽屜">
            <X size={16} />
          </button>
        </div>
      </header>

      {stack.length > 1 && (
        <nav className="peel-crumbs" aria-label="剝層麵包屑">
          {stack.map((f, idx) => (
            <span key={`${f.kind}-${idx}`} className="peel-crumb">
              {idx > 0 && <CaretRight size={11} />}
              <button
                type="button"
                disabled={idx === stack.length - 1}
                onClick={() => onJumpTo(idx)}
              >
                {f.title}
              </button>
            </span>
          ))}
        </nav>
      )}

      <div className="peel-scroll">
        {current.kind === 'concept' ? (
          <ConceptLayer slug={current.slug} onPush={onPush} />
        ) : (
          <PaperLayer
            paperId={current.paperId}
            paper={papersById.get(current.paperId)}
            claims={claimsBySource[current.paperId] ?? []}
            highlightSection={current.highlightSection}
          />
        )}
      </div>
    </aside>
  )
}
