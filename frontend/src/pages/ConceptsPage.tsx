import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Lightbulb, MagnifyingGlass, PencilSimple, Plus, Prohibit, Tag, Warning, X } from '@phosphor-icons/react'
import {
  appendConceptNote, getConceptPage, getConceptPages, getConcepts, patchConceptPage, topicHref,
} from '../api/client'
import { paperHref } from '../components/PaperCard'
import { parseScopeBoundary, splitStepLabel, toBullets } from '../components/textBullets'
import { Empty, ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'
import type { ConceptSummary } from '../types'

const STEP = 40

function LegacyConceptCard({ c }: { c: ConceptSummary }) {
  const [expanded, setExpanded] = useState(false)
  const long = (c.key_insight?.length ?? 0) > 110
  const segs = c.path ? c.path.split(' / ').filter((s) => s && s !== '(general)') : []
  return (
    <article className="panel concept">
      <div className="concept-head">
        <h3>{c.name}</h3>
        <span className="size">{fmt(Number(c.size))} 篇</span>
      </div>
      {segs.length > 1 && <div className="path">{segs.slice(0, -1).join(' › ')}</div>}
      {c.key_insight && <p className={expanded ? '' : 'clamp'}>{c.key_insight}</p>}
      {long && (
        <button className="more" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? '收合' : '展開全文'}
        </button>
      )}
    </article>
  )
}

function AuthorityConceptDetail({ slug }: { slug: string }) {
  const qc = useQueryClient()
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['concept-page', slug],
    queryFn: () => getConceptPage(slug),
  })
  const [newAlias, setNewAlias] = useState('')
  const [editing, setEditing] = useState(false)
  const [plainDraft, setPlainDraft] = useState('')
  const [scopeDraft, setScopeDraft] = useState('')
  const [defDraft, setDefDraft] = useState('')
  const [noteText, setNoteText] = useState('')

  useEffect(() => {
    if (data) {
      setPlainDraft(data.plain_summary || '')
      setScopeDraft(data.scope_note)
      setDefDraft(data.definition)
      setEditing(false)
    }
  }, [data])

  const patchM = useMutation({
    mutationFn: (body: Parameters<typeof patchConceptPage>[1]) => patchConceptPage(slug, body),
    onSuccess: (updated) => {
      qc.setQueryData(['concept-page', slug], updated)
      qc.invalidateQueries({ queryKey: ['concept-pages'] })
      setEditing(false)
    },
  })

  const noteM = useMutation({
    mutationFn: (text: string) => appendConceptNote(slug, text),
    onSuccess: () => {
      setNoteText('')
      qc.invalidateQueries({ queryKey: ['concept-page', slug] })
    },
  })

  if (isLoading) return <TextSkeleton lines={10} />
  if (error) return <ErrorState error={error} onRetry={() => refetch()} />
  if (!data) return null

  const addAlias = () => {
    const a = newAlias.trim()
    if (!a) return
    setNewAlias('')
    patchM.mutate({ aliases: [...data.aliases, a] })
  }

  const removeAlias = (target: string) => {
    patchM.mutate({ aliases: data.aliases.filter((x) => x !== target) })
  }

  const scope = parseScopeBoundary(data.scope_note || '')
  const defBullets = toBullets(data.definition || '')
  const mechBullets = toBullets(data.mechanism || '')

  return (
    <div className="panel cp-detail fade-in">
      <header className="cp-detail-head">
        <div className="cp-head-main">
          <div className="meta" style={{ marginBottom: 6 }}>
            <span className="tag tag-agent">v{data.revision}</span>
            <span className="tag">{data.relative_index.length} 個相對索引定位</span>
            <span className="tag">{data.syntheses.length} 篇引用融合</span>
          </div>
          <h2>{data.canonical_zh}</h2>
          {data.canonical_en && <div className="dim">{data.canonical_en} · <code>{data.slug}</code></div>}
          {data.aliases.length > 0 && !editing && (
            <div className="cp-alias-inline">
              <Tag size={13} />
              <span>見：</span>
              {data.aliases.map((a) => (
                <span key={a} className="cp-alias-tag">{a}</span>
              ))}
            </div>
          )}
        </div>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => setEditing((v) => !v)}>
          <PencilSimple size={14} />{editing ? '完成編輯' : '編輯詞表'}
        </button>
      </header>

      {editing && (
        <section className="panel cp-editor-box fade-in">
          <h3>編輯詞表與權威別名</h3>
          <div className="cp-aliases">
            {data.aliases.map((a) => (
              <span key={a} className="sel-chip">
                <span>{a}</span>
                <button type="button" aria-label={`移除別名 ${a}`} onClick={() => removeAlias(a)}>
                  <X size={12} />
                </button>
              </span>
            ))}
            <form
              className="cp-alias-add"
              onSubmit={(e) => { e.preventDefault(); addAlias() }}
            >
              <input
                className="input"
                value={newAlias}
                onChange={(e) => setNewAlias(e.target.value)}
                placeholder="新增別名或縮寫…"
              />
              <button type="submit" className="btn btn-ghost btn-sm" disabled={!newAlias.trim() || patchM.isPending}>
                <Plus size={14} />加入
              </button>
            </form>
          </div>
          <label className="field">
            <span>一句白話（3 秒看懂）</span>
            <input className="input" value={plainDraft} onChange={(e) => setPlainDraft(e.target.value)} placeholder="一句大白話說清楚這是什麼…" />
          </label>
          <label className="field">
            <span>範圍說明（包含什麼 / 不包含什麼）</span>
            <input className="input" value={scopeDraft} onChange={(e) => setScopeDraft(e.target.value)} />
          </label>
          <label className="field">
            <span>核心定義</span>
            <textarea className="input fusion-textarea" rows={3} value={defDraft} onChange={(e) => setDefDraft(e.target.value)} />
          </label>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={patchM.isPending}
              onClick={() => patchM.mutate({ plain_summary: plainDraft, scope_note: scopeDraft, definition: defDraft })}
            >
              儲存詞表修訂
            </button>
          </div>
        </section>
      )}

      {/* 3 秒看懂：一句白話 + 解決痛點 + 具體例子 */}
      {(data.plain_summary || data.why_it_matters || data.concrete_example) && (
        <section className="cp-plain-hero">
          {data.plain_summary && (
            <div className="cp-plain-lead">
              <span className="cp-plain-badge">一句白話</span>
              <p>{data.plain_summary}</p>
            </div>
          )}
          {(data.why_it_matters || data.concrete_example) && (
            <div className="cp-plain-meta">
              {data.why_it_matters && (
                <div className="cp-plain-row">
                  <strong>解決痛點</strong>
                  <span>{data.why_it_matters}</span>
                </div>
              )}
              {data.concrete_example && (
                <div className="cp-plain-row">
                  <strong>舉個例子</strong>
                  <span>{data.concrete_example}</span>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* 核心速覽雙欄條列卡：左定義、右範圍界定 */}
      {(defBullets.length > 0 || scope.includes.length > 0 || scope.excludes.length > 0) && (
        <section className="cp-hero-grid">
          {defBullets.length > 0 && (
            <div className="cp-summary-card">
              <h3>核心定義</h3>
              <ul className="cp-bullet-list">
                {defBullets.map((b, i) => <li key={i}>{b}</li>)}
              </ul>
            </div>
          )}
          {(scope.includes.length > 0 || scope.excludes.length > 0) && (
            <div className="cp-summary-card cp-scope-card">
              <h3>範圍界定</h3>
              {scope.includes.length > 0 && (
                <div className="cp-scope-group is-in">
                  <div className="cp-scope-lbl"><Check size={13} weight="bold" /> 涵蓋範圍</div>
                  <ul className="cp-bullet-list">
                    {scope.includes.map((b, i) => <li key={i}>{b}</li>)}
                  </ul>
                </div>
              )}
              {scope.excludes.length > 0 && (
                <div className="cp-scope-group is-out">
                  <div className="cp-scope-lbl"><Prohibit size={13} weight="bold" /> 邊界排除 / 區別</div>
                  <ul className="cp-bullet-list">
                    {scope.excludes.map((b, i) => <li key={i}>{b}</li>)}
                  </ul>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* 運作機制編號條列 */}
      {mechBullets.length > 0 && (
        <section className="cp-sec">
          <h3>運作機制與做法重點</h3>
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
        </section>
      )}

      {(data.broader.length > 0 || data.narrower.length > 0 || data.related.length > 0) && (
        <section className="cp-sec">
          <h3>SKOS 概念關係（另見）</h3>
          <div className="cp-skos">
            {data.broader.length > 0 && (
              <div><span className="dim">上位詞 (BT)：</span>{data.broader.map((p) => (
                <Link key={p.slug} to={`/concepts/${encodeURIComponent(p.slug)}`} className="syn-pill">{p.canonical_zh || p.slug}</Link>
              ))}</div>
            )}
            {data.narrower.length > 0 && (
              <div><span className="dim">下位詞 (NT)：</span>{data.narrower.map((p) => (
                <Link key={p.slug} to={`/concepts/${encodeURIComponent(p.slug)}`} className="syn-pill">{p.canonical_zh || p.slug}</Link>
              ))}</div>
            )}
            {data.related.length > 0 && (
              <div><span className="dim">相關詞 (RT)：</span>{data.related.map((p) => (
                <Link key={p.slug} to={`/concepts/${encodeURIComponent(p.slug)}`} className="syn-pill">{p.canonical_zh || p.slug}</Link>
              ))}</div>
            )}
          </div>
        </section>
      )}

      {/* 相對索引：條列卡片 */}
      <section className="cp-sec">
        <h3>相對索引（跨來源查找角度與定位）</h3>
        {data.relative_index.length === 0 ? (
          <p className="dim">尚無相對索引條目。</p>
        ) : (
          <div className="cp-ri-cards">
            {data.relative_index.map((ri, idx) => {
              const noteBullets = toBullets(ri.note || '')
              return (
                <article key={idx} className="cp-ri-item">
                  <div className="cp-ri-head">
                    <strong>{ri.angle}</strong>
                    {ri.domain_path && <span className="tag">{ri.domain_path}</span>}
                  </div>
                  {noteBullets.length > 0 && (
                    <ul className="cp-bullet-list">
                      {noteBullets.map((b, bi) => <li key={bi}>{b}</li>)}
                    </ul>
                  )}
                  <div className="cp-ri-foot">
                    {ri.paper ? (
                      <Link to={paperHref(ri.paper.conf, ri.paper.pid)} className="syn-pill">
                        {ri.paper.title_zh || ri.paper.title}
                      </Link>
                    ) : (
                      <span className="tag">{ri.source_title || ri.source_id}</span>
                    )}
                    {ri.location && <span className="dim" style={{ fontSize: 12 }}>定位：{ri.location}</span>}
                  </div>
                </article>
              )
            })}
          </div>
        )}
      </section>

      {(data.failure_modes.length > 0 || data.open_questions.length > 0) && (
        <section className="cp-sec cp-two">
          {data.failure_modes.length > 0 && (
            <div className="cp-callout cp-callout-warn">
              <h3><Warning size={15} />常見失敗條件</h3>
              <ul className="cp-bullet-list">{data.failure_modes.map((x, i) => <li key={i}>{x}</li>)}</ul>
            </div>
          )}
          {data.open_questions.length > 0 && (
            <div className="cp-callout cp-callout-q">
              <h3><Lightbulb size={15} />尚待回答的問題</h3>
              <ul className="cp-bullet-list">{data.open_questions.map((x, i) => <li key={i}>{x}</li>)}</ul>
            </div>
          )}
        </section>
      )}

      {data.claims.length > 0 && (
        <section className="cp-sec">
          <h3>關聯帶條件主張（Claims · {data.claims.length}）</h3>
          <div className="syn-claims-grid">
            {data.claims.map((c) => (
              <div key={c.id} className="syn-claim">
                <div className="syn-claim-head">
                  <span className="syn-ev-badge">{c.evidence_type}</span>
                  <span className="dim" style={{ fontSize: 12 }}>{c.source_title}</span>
                </div>
                <p className="syn-claim-txt">{c.claim}</p>
                {c.metric_or_number && <div className="syn-claim-num">{c.metric_or_number}</div>}
              </div>
            ))}
          </div>
        </section>
      )}

      {data.syntheses.length > 0 && (
        <section className="cp-sec">
          <h3>引用此概念的問題融合頁</h3>
          <div className="syn-pills">
            {data.syntheses.map((s) => (
              <Link key={s.id} to={topicHref(s.id)} className="syn-pill">
                {s.name}（{s.paper_count} 篇）
              </Link>
            ))}
          </div>
        </section>
      )}

      <section className="cp-sec">
        <h3>個人批註</h3>
        {data.user_notes.length > 0 && (
          <div className="syn-notes-box" style={{ marginBottom: 10 }}>
            {data.user_notes.map((n) => (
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
            if (!noteText.trim() || noteM.isPending) return
            noteM.mutate(noteText.trim())
          }}
        >
          <input
            type="text"
            value={noteText}
            onChange={(e) => setNoteText(e.target.value)}
            placeholder="+ 新增定義補充或實測筆記（Enter 立即寫入）…"
          />
          <button type="submit" disabled={!noteText.trim() || noteM.isPending}>
            Append
          </button>
        </form>
      </section>
    </div>
  )
}

export default function ConceptsPage() {
  const { slug } = useParams()
  const nav = useNavigate()
  const [mode, setMode] = useState<'authority' | 'legacy'>('authority')
  const [filter, setFilter] = useState('')
  const [limit, setLimit] = useState(STEP)
  const term = useDeferredValue(filter.trim().toLowerCase())

  useEffect(() => {
    if (slug) setMode('authority')
  }, [slug])

  const authQ = useQuery({
    queryKey: ['concept-pages', term],
    queryFn: () => getConceptPages(term),
    enabled: mode === 'authority',
    staleTime: 30_000,
  })

  const legacyQ = useQuery({
    queryKey: ['concepts'],
    queryFn: getConcepts,
    enabled: mode === 'legacy',
    staleTime: 10 * 60_000,
  })

  const activeSlug = slug || authQ.data?.items[0]?.slug || ''

  const legacyRows = useMemo(() => {
    if (!legacyQ.data) return []
    const list = [...legacyQ.data].sort((a, b) => Number(b.size) - Number(a.size))
    if (!term) return list
    return list.filter((c) => `${c.name} ${c.path} ${c.key_insight}`.toLowerCase().includes(term))
  }, [legacyQ.data, term])

  return (
    <div className="page">
      <PageHead title="概念整合">
        權威概念詞表（SKOS 別名控制 × BT/NT/RT 關係 × 相對索引查找角度），並保留舊版自動概念簇檢索。
      </PageHead>

      <div className="toolbar">
        <div className="seg" role="tablist">
          <button
            role="tab"
            aria-selected={mode === 'authority'}
            className={mode === 'authority' ? 'on' : ''}
            onClick={() => setMode('authority')}
          >
            權威概念與相對索引 {authQ.data ? <span className="num">({authQ.data.total})</span> : null}
          </button>
          <button
            role="tab"
            aria-selected={mode === 'legacy'}
            className={mode === 'legacy' ? 'on' : ''}
            onClick={() => setMode('legacy')}
          >
            自動概念簇（舊版）
          </button>
        </div>

        <div className="input-icon" style={{ minWidth: 260, flex: 1, maxWidth: 420 }}>
          <MagnifyingGlass size={16} />
          <input
            className="input"
            type="search"
            value={filter}
            aria-label="篩選概念"
            placeholder={mode === 'authority' ? '搜尋概念名、別名（見）或查找角度…' : '搜尋舊版概念簇…'}
            onChange={(e) => { setFilter(e.target.value); setLimit(STEP) }}
          />
        </div>
      </div>

      {mode === 'authority' ? (
        authQ.isLoading ? (
          <TextSkeleton lines={8} />
        ) : authQ.error ? (
          <ErrorState error={authQ.error} onRetry={() => authQ.refetch()} />
        ) : !authQ.data?.items.length ? (
          <Empty icon={<Lightbulb size={22} />} title="尚無權威概念頁">
            到「主題整合」新建一個問題導向融合後，系統會自動依 SKOS 詞表對齊並建立權威概念與相對索引；若已有概念，請調整搜尋字詞。
          </Empty>
        ) : (
          <div className="cp-layout">
            <aside className="panel cp-rail" aria-label="權威概念清單">
              {authQ.data.items.map((item) => (
                <button
                  key={item.slug}
                  type="button"
                  className={`cp-rail-item${item.slug === activeSlug ? ' on' : ''}`}
                  onClick={() => nav(`/concepts/${encodeURIComponent(item.slug)}`)}
                >
                  <div className="cp-rail-head">
                    <strong>{item.canonical_zh}</strong>
                    <span className="num dim">{item.source_count} 篇</span>
                  </div>
                  {item.plain_summary ? (
                    <div className="cp-rail-plain">{item.plain_summary}</div>
                  ) : (
                    item.canonical_en && <div className="dim" style={{ fontSize: 12 }}>{item.canonical_en}</div>
                  )}
                  {item.aliases.length > 0 && (
                    <div className="cp-rail-alias">見：{item.aliases.slice(0, 3).join(' / ')}</div>
                  )}
                </button>
              ))}
            </aside>
            <div className="cp-main">
              {activeSlug && <AuthorityConceptDetail slug={activeSlug} />}
            </div>
          </div>
        )
      ) : (
        <>
          {legacyQ.isLoading && (
            <div className="concept-grid">
              {Array.from({ length: 6 }, (_, i) => <div key={i} className="panel concept"><TextSkeleton lines={4} /></div>)}
            </div>
          )}
          {legacyQ.error && <ErrorState error={legacyQ.error} onRetry={() => legacyQ.refetch()} />}
          {legacyQ.data && legacyRows.length === 0 && (
            <Empty icon={<Lightbulb size={22} />} title={`沒有符合「${filter}」的概念`}>
              試試更短的關鍵字，或用英文術語搜尋。
            </Empty>
          )}
          {legacyRows.length > 0 && (
            <>
              <div className="concept-grid">
                {legacyRows.slice(0, limit).map((c) => <LegacyConceptCard key={c.node_id} c={c} />)}
              </div>
              {legacyRows.length > limit && (
                <div className="load-more">
                  <button className="btn btn-ghost" onClick={() => setLimit(limit + STEP)}>
                    再顯示 {Math.min(STEP, legacyRows.length - limit)} 個（剩 {fmt(legacyRows.length - limit)}）
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}
    </div>
  )
}
