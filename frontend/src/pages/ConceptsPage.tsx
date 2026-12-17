import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Lightbulb, MagnifyingGlass, PencilSimple, Plus, Prohibit, Tag, Warning, X } from '@phosphor-icons/react'
import {
  appendConceptNote, getConceptPage, getConceptPages, getConcepts, patchConceptPage, topicHref,
} from '../api/client'
import { paperHref } from '../components/PaperCard'
import { parseScopeBoundary, splitStepLabel, toBullets } from '../components/textBullets'
import { Empty, ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'
import Crumbs from '../components/Crumbs'
import type { ConceptPageDetail, ConceptSummary } from '../types'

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

  // 出處:依論文分組,合併同一篇裡說法重複的條目
  const sources = groupSources(data.relative_index)
  // 論文證據:依論文分組,關鍵數字放前面
  const claimGroups = groupClaims(data.claims)
  const hasRelations = data.broader.length + data.narrower.length + data.related.length > 0

  return (
    <article className="panel cpa fade-in">
      <header className="cpa-head">
        <div className="cpa-eyebrow">
          概念 · 出現在 {sources.length} 篇論文{data.syntheses.length > 0 && ` · ${data.syntheses.length} 個問題融合引用`}
        </div>
        <div className="cpa-title-row">
          <h2>{data.canonical_zh}</h2>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setEditing((v) => !v)}>
            <PencilSimple size={14} />{editing ? '完成編輯' : '編輯'}
          </button>
        </div>
        {data.canonical_en && <div className="cpa-en">{data.canonical_en}</div>}
      </header>

      {editing && (
        <section className="cp-editor-box fade-in">
          <h3>編輯概念</h3>
          <div className="cp-aliases">
            {data.aliases.map((a) => (
              <span key={a} className="sel-chip">
                <span>{a}</span>
                <button type="button" aria-label={`移除別名 ${a}`} onClick={() => removeAlias(a)}>
                  <X size={12} />
                </button>
              </span>
            ))}
            <form className="cp-alias-add" onSubmit={(e) => { e.preventDefault(); addAlias() }}>
              <input className="input" value={newAlias} onChange={(e) => setNewAlias(e.target.value)} placeholder="新增別名或縮寫…" />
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
          <div>
            <button type="button" className="btn btn-primary btn-sm" disabled={patchM.isPending}
              onClick={() => patchM.mutate({ plain_summary: plainDraft, scope_note: scopeDraft, definition: defDraft })}>
              儲存
            </button>
          </div>
        </section>
      )}

      {data.plain_summary && <p className="cpa-lead">{data.plain_summary}</p>}
      {(data.why_it_matters || data.concrete_example) && (
        <dl className="cpa-facts">
          {data.why_it_matters && (<><dt>為什麼需要它</dt><dd>{data.why_it_matters}</dd></>)}
          {data.concrete_example && (<><dt>舉個例子</dt><dd>{data.concrete_example}</dd></>)}
        </dl>
      )}

      {(defBullets.length > 0 || scope.includes.length > 0 || scope.excludes.length > 0) && (
        <section className="cpa-sec">
          <h3>它是什麼</h3>
          {defBullets.map((b, i) => <p key={i}>{b}</p>)}
          {(scope.includes.length > 0 || scope.excludes.length > 0) && (
            <ul className="cpa-scope">
              {scope.includes.map((b, i) => (
                <li key={`i${i}`} className="is-in"><Check size={14} weight="bold" aria-hidden /><span><b>包含</b>{b.replace(/^包含[:：]\s*/, '')}</span></li>
              ))}
              {scope.excludes.map((b, i) => (
                <li key={`e${i}`} className="is-out"><Prohibit size={14} weight="bold" aria-hidden /><span><b>不包含</b>{b.replace(/^不包含[:：]\s*/, '')}</span></li>
              ))}
            </ul>
          )}
        </section>
      )}

      {mechBullets.length > 0 && (
        <section className="cpa-sec">
          <h3>怎麼運作</h3>
          <ol className="cpa-steps">
            {mechBullets.map((b, i) => {
              const part = splitStepLabel(b)
              return (
                <li key={i}>
                  {part.label && <b>{part.label}</b>}
                  <span>{part.body}</span>
                </li>
              )
            })}
          </ol>
        </section>
      )}

      {claimGroups.length > 0 && (
        <section className="cpa-sec">
          <h3>論文證據 <span className="cpa-count">{data.claims.length} 條</span></h3>
          {claimGroups.map((g) => (
            <div key={g.key} className="cpa-evgroup">
              <div className="cpa-evsrc">
                {g.href ? <Link to={g.href}>{g.title}</Link> : g.title}
              </div>
              <ul className="cpa-claims">
                {g.claims.map((c) => (
                  <li key={c.id}>
                    {c.metric_or_number && <span className="cpa-metric">{c.metric_or_number}</span>}
                    <span className="cpa-claim">{c.claim}</span>
                    <span className="cpa-evtype">{EV_LABEL[c.evidence_type] ?? c.evidence_type}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </section>
      )}

      {(data.failure_modes.length > 0 || data.open_questions.length > 0) && (
        <section className="cpa-sec">
          <h3>限制與待解問題</h3>
          {data.failure_modes.length > 0 && (
            <>
              <h4><Warning size={15} aria-hidden />容易失敗的情況</h4>
              <ul className="cpa-list">{data.failure_modes.map((x, i) => <li key={i}>{x}</li>)}</ul>
            </>
          )}
          {data.open_questions.length > 0 && (
            <>
              <h4><Lightbulb size={15} aria-hidden />還沒有答案的問題</h4>
              <ul className="cpa-list">{data.open_questions.map((x, i) => <li key={i}>{x}</li>)}</ul>
            </>
          )}
        </section>
      )}

      {hasRelations && (
        <section className="cpa-sec">
          <h3>相關概念</h3>
          <dl className="cpa-rel">
            {data.broader.length > 0 && (<><dt>更廣的概念</dt><dd>{data.broader.map((p) => <ConceptLink key={p.slug} p={p} />)}</dd></>)}
            {data.narrower.length > 0 && (<><dt>更細的概念</dt><dd>{data.narrower.map((p) => <ConceptLink key={p.slug} p={p} />)}</dd></>)}
            {data.related.length > 0 && (<><dt>相關概念</dt><dd>{data.related.map((p) => <ConceptLink key={p.slug} p={p} />)}</dd></>)}
          </dl>
        </section>
      )}

      <section className="cpa-sec cpa-ref">
        {sources.length > 0 && (
          <details>
            <summary>在論文中的出處（{sources.length} 篇）</summary>
            {sources.map((g) => (
              <div key={g.key} className="cpa-srcgroup">
                <div className="cpa-evsrc">{g.href ? <Link to={g.href}>{g.title}</Link> : g.title}</div>
                <ul className="cpa-list">
                  {g.entries.map((ri, i) => (
                    <li key={i}>{ri.angle}{ri.location && <span className="cpa-loc">（{ri.location}）</span>}</li>
                  ))}
                </ul>
              </div>
            ))}
          </details>
        )}
        {data.syntheses.length > 0 && (
          <p className="cpa-meta">
            被這些問題融合引用：{data.syntheses.map((s, i) => (
              <span key={s.id}>{i > 0 && '、'}<Link to={topicHref(s.id)}>{s.name}</Link></span>
            ))}
          </p>
        )}
        {data.aliases.length > 0 && <p className="cpa-meta"><Tag size={13} aria-hidden /> 也稱作：{data.aliases.join('、')}</p>}
        <p className="cpa-meta">第 {data.revision} 版 · <code>{data.slug}</code></p>
      </section>

      <section className="cpa-sec">
        <h3>我的筆記</h3>
        {data.user_notes.length > 0 && (
          <ul className="cpa-notes">
            {data.user_notes.map((n) => (
              <li key={n.id}><span className="num">{n.created_at.slice(0, 10)}</span>{n.text}</li>
            ))}
          </ul>
        )}
        <form className="cpa-noteform" onSubmit={(e) => {
          e.preventDefault()
          if (!noteText.trim() || noteM.isPending) return
          noteM.mutate(noteText.trim())
        }}>
          <label className="sr-only" htmlFor="cpa-note">新增筆記</label>
          <input id="cpa-note" className="input" type="text" value={noteText} onChange={(e) => setNoteText(e.target.value)}
            placeholder="補充定義或實測心得，按 Enter 儲存" />
          <button type="submit" className="btn btn-ghost btn-sm" disabled={!noteText.trim() || noteM.isPending}>儲存</button>
        </form>
      </section>
    </article>
  )
}

const EV_LABEL: Record<string, string> = {
  experiment: '實驗', ablation: '消融實驗', theory: '理論', observation: '觀察', speculation: '推測',
}

function ConceptLink({ p }: { p: { slug: string; canonical_zh: string } }) {
  return <Link to={`/concepts/${encodeURIComponent(p.slug)}`} className="cpa-chip">{p.canonical_zh || p.slug}</Link>
}

const hrefOfSource = (id?: string) => {
  if (!id || !id.includes(':')) return null
  const i = id.indexOf(':')
  return paperHref(id.slice(0, i), id.slice(i + 1))
}

function groupSources(entries: ConceptPageDetail['relative_index']) {
  const out = new Map<string, { key: string; title: string; href: string | null; entries: ConceptPageDetail['relative_index'] }>()
  for (const ri of entries) {
    const key = ri.paper?.id || ri.source_id
    const g = out.get(key) ?? {
      key, title: ri.paper ? (ri.paper.title_zh || ri.paper.title) : (ri.source_title || ri.source_id),
      href: ri.paper ? paperHref(ri.paper.conf, ri.paper.pid) : hrefOfSource(ri.source_id), entries: [],
    }
    // 同一篇裡角度說法前 18 字相同或定位相同且內容幾乎一樣,視為重複
    const norm = (x: string) => x.replace(/\s|[（）()、,，。:：]/g, '').slice(0, 18)
    if (!g.entries.some((e) => norm(e.angle) === norm(ri.angle))) g.entries.push(ri)
    out.set(key, g)
  }
  return [...out.values()]
}

function groupClaims(claims: ConceptPageDetail['claims']) {
  const out = new Map<string, { key: string; title: string; href: string | null; claims: ConceptPageDetail['claims'] }>()
  for (const c of claims) {
    const key = c.source_id || c.source_title || '其他'
    const g = out.get(key) ?? { key, title: c.source_title || c.source_id || '其他來源', href: hrefOfSource(c.source_id), claims: [] }
    g.claims.push(c)
    out.set(key, g)
  }
  return [...out.values()]
}


export default function ConceptsPage() {
  const { slug } = useParams()
  const nav = useNavigate()
  const [mode, setMode] = useState<'authority' | 'legacy'>('authority')
  const [filter, setFilter] = useState('')
  const [limit, setLimit] = useState(STEP)
  const term = useDeferredValue(filter.trim().toLowerCase())

  // 換概念、或點麵包屑「概念整合」(同網址也會產生新的 location.key)→ 回到概念分頁
  const loc = useLocation()
  useEffect(() => {
    setMode('authority')
  }, [slug, loc.key])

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
  // 麵包屑要用到概念名稱與「更廣的概念」→ 與右側詳情共用同一份快取,不會多打一次 API
  const activeQ = useQuery({
    queryKey: ['concept-page', activeSlug],
    queryFn: () => getConceptPage(activeSlug),
    enabled: mode === 'authority' && !!activeSlug,
  })
  const conceptHref = (x: string) => `/concepts/${encodeURIComponent(x)}`
  const crumbs = mode === 'legacy'
    ? [{ label: '概念整合', to: '/concepts' }, { label: '自動概念簇（舊版）' }]
    : [
        { label: '概念整合', to: '/concepts' },
        ...(activeQ.data?.broader[0] ? [{ label: activeQ.data.broader[0].canonical_zh || activeQ.data.broader[0].slug, to: conceptHref(activeQ.data.broader[0].slug) }] : []),
        ...(activeQ.data ? [{ label: activeQ.data.canonical_zh || activeQ.data.slug }] : []),
      ]

  const legacyRows = useMemo(() => {
    if (!legacyQ.data) return []
    const list = [...legacyQ.data].sort((a, b) => Number(b.size) - Number(a.size))
    if (!term) return list
    return list.filter((c) => `${c.name} ${c.path} ${c.key_insight}`.toLowerCase().includes(term))
  }, [legacyQ.data, term])

  return (
    <div className="page">
      {/* 完整路徑:研究脈絡 › 概念整合 ›(更廣的概念)› 目前概念 */}
      <Crumbs items={crumbs} />
      <PageHead title="概念整合" crumbs={false}>
        從論文中整理出的關鍵概念：每個概念用白話說明它是什麼、怎麼運作、有哪些論文證據，以及和其他概念的關係。
      </PageHead>

      <div className="toolbar">
        <div className="seg" role="tablist">
          <button
            role="tab"
            aria-selected={mode === 'authority'}
            className={mode === 'authority' ? 'on' : ''}
            onClick={() => setMode('authority')}
          >
            概念 {authQ.data ? <span className="num">({authQ.data.total})</span> : null}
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
            placeholder={mode === 'authority' ? '搜尋概念名稱或別名…' : '搜尋舊版概念簇…'}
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
            到「主題整合」新建一個問題融合後，系統會自動整理出其中的關鍵概念；若已有概念，請換個搜尋字詞。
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
