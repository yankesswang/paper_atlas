import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useQuery, keepPreviousData } from '@tanstack/react-query'
import { CaretDown, CaretLeft, CaretRight, FadersHorizontal, MagnifyingGlass, X } from '@phosphor-icons/react'
import { browse, getFacets } from '../api/client'
import PaperCard from '../components/PaperCard'
import { CardSkeleton, Empty, ErrorState, PageHead, Spinner, fmt } from '../components/ui'
import type { BrowseParams, FacetValue, SubFacetValue } from '../types'

const PAGE = 40
const SORTS = [
  { v: 'conf', label: '依會議' },
  { v: 'year', label: '依年度' },
  { v: 'type', label: '依形式' },
  { v: 'title', label: '依標題' },
]
const NOTE_STATUS = [['', '全部'], ['noted', '有深度筆記'], ['insight', '有洞見'], ['abstract', '僅摘要']] as const
const LIST_KEYS = ['confs', 'types', 'topics', 'subtopics', 'tech_tags', 'benchmarks'] as const
type ListKey = typeof LIST_KEYS[number]
const LIST_LABEL: Record<ListKey, string> = {
  confs: '會議', types: '發表形式', topics: '大類與子分類', subtopics: '子分類', tech_tags: '技術標籤', benchmarks: '評測基準',
}

function FacetGroup({ title, items, selected, onToggle, initial = 8, defaultOpen = true }: {
  title: string; items: FacetValue[]; selected: string[]; onToggle: (v: string) => void
  initial?: number; defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(defaultOpen || selected.length > 0)
  const [all, setAll] = useState(false)
  if (!items.length) return null
  // 依計數排序後,已勾選的項目可能掉到後面;摺疊時仍要顯示,才能取消勾選
  const shown = all ? items : items.filter((it, i) => i < initial || selected.includes(it.v))
  return (
    <div className="fgroup">
      <button className="fgroup-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        {title}{selected.length > 0 && <span className="tag tag-acc" style={{ marginLeft: 8 }}>{selected.length}</span>}
        <CaretDown size={14} style={{ marginLeft: 'auto' }} />
      </button>
      {open && (
        <div>
          {shown.map((it) => (
            <label key={it.v} className={`fopt ${it.n === 0 && !selected.includes(it.v) ? 'fopt-zero' : ''}`}>
              <input type="checkbox" checked={selected.includes(it.v)} onChange={() => onToggle(it.v)} />
              <span className="lbl" title={it.v}>{it.v}</span>
              <span className="cnt">{fmt(it.n)}</span>
            </label>
          ))}
          {items.length > initial && (
            <button className="fmore" onClick={() => setAll(!all)}>
              {all ? '收合' : `顯示全部 ${items.length} 項`}
            </button>
          )}
        </div>
      )}
    </div>
  )
}

function TopicTreeFacet({
  title, items, subByTopic, selectedTopics, selectedSubs, onToggleTopic, onToggleSub,
}: {
  title: string
  items: FacetValue[]
  subByTopic: Record<string, SubFacetValue[]>
  selectedTopics: string[]
  selectedSubs: string[]
  onToggleTopic: (v: string) => void
  onToggleSub: (v: string) => void
}) {
  const [open, setOpen] = useState(true)
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  if (!items.length) return null
  const selCount = selectedTopics.length + selectedSubs.length
  return (
    <div className="fgroup">
      <button className="fgroup-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        {title}{selCount > 0 && <span className="tag tag-acc" style={{ marginLeft: 8 }}>{selCount}</span>}
        <CaretDown size={14} style={{ marginLeft: 'auto' }} />
      </button>
      {open && (
        <div>
          {items.map((it) => {
            const subs = subByTopic[it.v] ?? []
            const hasSelSub = subs.some((s) => selectedSubs.includes(s.v))
            const isExp = expanded[it.v] ?? (selectedTopics.includes(it.v) || hasSelSub)
            return (
              <div key={it.v}>
                <div className="fopt-row">
                  <label className={`fopt ${it.n === 0 && !selectedTopics.includes(it.v) ? 'fopt-zero' : ''}`} style={{ flex: 1, minWidth: 0 }}>
                    <input type="checkbox" checked={selectedTopics.includes(it.v)} onChange={() => onToggleTopic(it.v)} />
                    <span className="lbl" title={it.v}>{it.v}</span>
                    <span className="cnt">{fmt(it.n)}</span>
                  </label>
                  {subs.length > 0 && (
                    <button type="button" className="fsub-toggle" aria-label={`展開 ${it.v} 子分類`} aria-expanded={isExp}
                      onClick={() => setExpanded((e) => ({ ...e, [it.v]: !isExp }))}>
                      {isExp ? <CaretDown size={12} /> : <CaretRight size={12} />}
                    </button>
                  )}
                </div>
                {isExp && subs.length > 0 && (
                  <div className="fsub-list">
                    {subs.map((s) => (
                      <label key={s.v} className={`fopt fopt-sub ${s.n === 0 && !selectedSubs.includes(s.v) ? 'fopt-zero' : ''}`}>
                        <input type="checkbox" checked={selectedSubs.includes(s.v)} onChange={() => onToggleSub(s.v)} />
                        <span className="lbl" title={s.label}>{s.label}</span>
                        <span className="cnt">{fmt(s.n)}</span>
                      </label>
                    ))}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default function BrowsePage() {
  const [sp, setSp] = useSearchParams()
  const [showFilters, setShowFilters] = useState(false)

  const list = (k: ListKey) => (sp.get(k) ?? '').split(',').filter(Boolean)
  const llmOnly = sp.get('llm') === '1'
  const noteStatus = sp.get('note') ?? ''
  const sort = sp.get('sort') ?? 'conf'
  const offset = Number(sp.get('offset') ?? 0) || 0
  const kwParam = sp.get('kw') ?? ''

  const update = (patch: Record<string, string | null>, replace = false) => {
    const next = new URLSearchParams(sp)
    for (const [k, v] of Object.entries(patch)) {
      if (v == null || v === '') next.delete(k); else next.set(k, v)
    }
    if (!('offset' in patch)) next.delete('offset')
    setSp(next, { replace })
  }
  const toggle = (k: ListKey, v: string) => {
    const cur = list(k)
    update({ [k]: (cur.includes(v) ? cur.filter((x) => x !== v) : [...cur, v]).join(',') })
  }

  // 關鍵字輸入去抖，避免每個按鍵都查詢
  const [kw, setKw] = useState(kwParam)
  useEffect(() => setKw(kwParam), [kwParam])
  useEffect(() => {
    if (kw === kwParam) return
    const t = setTimeout(() => update({ kw }, true), 300)
    return () => clearTimeout(t)
  }, [kw]) // eslint-disable-line react-hooks/exhaustive-deps

  const filters: BrowseParams = {
    confs: list('confs'), types: list('types'), topics: list('topics'),
    subtopics: list('subtopics'),
    tech_tags: list('tech_tags'), benchmarks: list('benchmarks'),
    llm_only: llmOnly, note_status: noteStatus, kw: kwParam,
  }
  const facetsQ = useQuery({
    queryKey: ['facets', filters], queryFn: () => getFacets(filters),
    staleTime: 10 * 60_000, placeholderData: keepPreviousData,
  })
  const params: BrowseParams = { ...filters, sort, offset, limit: PAGE }
  const browseQ = useQuery({
    queryKey: ['browse', params], queryFn: () => browse(params), placeholderData: keepPreviousData,
  })

  const f = facetsQ.data
  const data = browseQ.data
  const total = data?.total ?? 0

  const chips: { label: string; clear: () => void }[] = [
    ...LIST_KEYS.flatMap((k) => list(k).map((v) => ({
      label: k === 'subtopics' && v.includes('::') ? v.split('::', 2)[1] : v,
      clear: () => toggle(k, v),
    }))),
    ...(llmOnly ? [{ label: '僅 LLM 相關', clear: () => update({ llm: null }) }] : []),
    ...(noteStatus ? [{ label: NOTE_STATUS.find((n) => n[0] === noteStatus)?.[1] ?? noteStatus, clear: () => update({ note: null }) }] : []),
    ...(kwParam ? [{ label: `「${kwParam}」`, clear: () => { setKw(''); update({ kw: null }) } }] : []),
  ]
  const clearAll = () => { setKw(''); setSp({ sort }) }

  return (
    <div className="split">
      <aside className={`side ${showFilters ? 'open' : ''}`} aria-label="篩選條件">
        {facetsQ.isLoading && <div style={{ padding: 12 }}><Spinner /></div>}
        {facetsQ.error && <ErrorState error={facetsQ.error} onRetry={() => facetsQ.refetch()} />}
        {f && (
          <>
            <div className="fgroup">
              <label className="fopt">
                <input type="checkbox" checked={llmOnly} onChange={() => update({ llm: llmOnly ? null : '1' })} />
                <span className="lbl">僅 LLM 相關</span><span className="cnt">{fmt(f.llm)}</span>
              </label>
            </div>
            <FacetGroup title={LIST_LABEL.confs} items={f.confs} selected={list('confs')} onToggle={(v) => toggle('confs', v)} />
            <FacetGroup title={LIST_LABEL.types} items={f.types} selected={list('types')} onToggle={(v) => toggle('types', v)} />
            <div className="fgroup">
              <div className="fgroup-head">筆記狀態</div>
              {NOTE_STATUS.map(([v, label]) => (
                <label key={v} className="fopt">
                  <input type="radio" name="note" checked={noteStatus === v} onChange={() => update({ note: v || null })} />
                  <span className="lbl">{label}</span>
                  <span className="cnt">
                    {fmt(v ? f.note_status[v] : f.note_status.noted + f.note_status.insight + f.note_status.abstract)}
                  </span>
                </label>
              ))}
            </div>
            <TopicTreeFacet
              title={LIST_LABEL.topics}
              items={f.topics}
              subByTopic={f.subtopics_by_topic ?? {}}
              selectedTopics={list('topics')}
              selectedSubs={list('subtopics')}
              onToggleTopic={(v) => toggle('topics', v)}
              onToggleSub={(v) => toggle('subtopics', v)}
            />
            <FacetGroup title={`${LIST_LABEL.tech_tags}（多選＝同時具備）`} items={f.tech_tags} selected={list('tech_tags')} onToggle={(v) => toggle('tech_tags', v)} defaultOpen />
            <FacetGroup title={LIST_LABEL.benchmarks} items={f.benchmarks} selected={list('benchmarks')} onToggle={(v) => toggle('benchmarks', v)} defaultOpen={false} />
          </>
        )}
      </aside>

      <div style={{ minWidth: 0 }}>
        <PageHead title="篩選瀏覽" />
        <div className="toolbar">
          <div className="input-icon">
            <MagnifyingGlass size={16} />
            <input className="input" type="search" placeholder="在標題與摘要中搜尋…" value={kw}
              onChange={(e) => setKw(e.target.value)} aria-label="關鍵字" />
          </div>
          <select className="input" value={sort} onChange={(e) => update({ sort: e.target.value })} aria-label="排序">
            {SORTS.map((s) => <option key={s.v} value={s.v}>{s.label}</option>)}
          </select>
          <button className="btn btn-ghost filter-toggle" aria-expanded={showFilters}
            onClick={() => setShowFilters(!showFilters)}>
            <FadersHorizontal size={16} />篩選{chips.length > 0 && ` (${chips.length})`}
          </button>
        </div>

        <div className="active-filters">
          <span className="result-count" aria-live="polite">
            {browseQ.isFetching ? <Spinner label="查詢中…" /> : <>共 <b>{fmt(total)}</b> 篇</>}
          </span>
          {chips.map((c) => (
            <span key={c.label} className="chip">
              {c.label}
              <button onClick={c.clear} aria-label={`移除篩選 ${c.label}`}><X size={12} weight="bold" /></button>
            </span>
          ))}
          {chips.length > 1 && <button className="btn btn-quiet btn-sm" onClick={clearAll}>全部清除</button>}
        </div>

        {browseQ.isLoading && <CardSkeleton count={6} />}
        {browseQ.error && <ErrorState error={browseQ.error} onRetry={() => browseQ.refetch()} />}
        {data && data.results.length === 0 && (
          <Empty title="沒有符合條件的論文"
            action={chips.length > 0 && <button className="btn btn-ghost btn-sm" onClick={clearAll}>清除所有篩選</button>}>
            目前的條件組合沒有結果，試著移除一些篩選。
          </Empty>
        )}

        {data && data.results.length > 0 && (
          <div style={{ opacity: browseQ.isPlaceholderData ? 0.6 : 1, transition: 'opacity .15s' }}>
            <div className="plist">
              {data.results.map((p, i) => <PaperCard key={`${p.conf}:${p.id}:${i}`} p={p} />)}
            </div>
            <nav className="pager" aria-label="分頁">
              <button className="btn btn-ghost btn-sm" disabled={offset === 0}
                onClick={() => { update({ offset: String(Math.max(0, offset - PAGE)) }); window.scrollTo(0, 0) }}>
                <CaretLeft size={14} />上一頁
              </button>
              <span className="pinfo">{fmt(offset + 1)}-{fmt(Math.min(offset + PAGE, total))} / {fmt(total)}</span>
              <button className="btn btn-ghost btn-sm" disabled={offset + PAGE >= total}
                onClick={() => { update({ offset: String(offset + PAGE) }); window.scrollTo(0, 0) }}>
                下一頁<CaretRight size={14} />
              </button>
            </nav>
          </div>
        )}
      </div>
    </div>
  )
}
