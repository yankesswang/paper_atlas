import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowRight, CaretRight, TreeStructure } from '@phosphor-icons/react'
import { browse, getTree } from '../api/client'
import { AtlasLanesMindMap, AtlasRadialMindMap, type MindMapGroup } from '../components/AtlasMindMaps'
import PaperCard from '../components/PaperCard'
import { CardSkeleton, Empty, ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'
import type { Paper, TreeNode } from '../types'
import './TreePage.css'

const PAGE_SIZE = 30

function pct(notes: number, total: number) {
  if (!total) return 0
  return Math.round((notes / total) * 100)
}

export default function TreePage() {
  const [sp, setSp] = useSearchParams()
  const selCat = sp.get('cat') ?? ''
  const selSub = sp.get('sub') ?? ''
  const hasSel = Boolean(selCat)

  const [treeFilter, setTreeFilter] = useState('')
  const [noteOnly, setNoteOnly] = useState(false)
  const [venue, setVenue] = useState('')
  const [kw, setKw] = useState('')
  const [debouncedKw, setDebouncedKw] = useState('')
  const [open, setOpen] = useState<Set<string>>(() => new Set(selCat ? [selCat] : []))
  const [overviewMode, setOverviewMode] = useState<'radial' | 'lanes' | 'cards'>(() => {
    try {
      const saved = localStorage.getItem('pa.treeOverview')
      return saved === 'lanes' || saved === 'cards' ? saved : 'radial'
    } catch { return 'radial' }
  })
  const switchOverview = (m: 'radial' | 'lanes' | 'cards') => {
    setOverviewMode(m)
    try { localStorage.setItem('pa.treeOverview', m) } catch { /* ignore */ }
  }
  const [extra, setExtra] = useState<Paper[]>([])
  const [loadingMore, setLoadingMore] = useState(false)

  useEffect(() => {
    const id = window.setTimeout(() => setDebouncedKw(kw.trim()), 250)
    return () => window.clearTimeout(id)
  }, [kw])

  useEffect(() => {
    if (selCat) {
      setOpen((prev) => (prev.has(selCat) ? prev : new Set([...prev, selCat])))
    }
  }, [selCat])

  const filterKey = `${selCat}|${selSub}|${noteOnly}|${venue}|${debouncedKw}`
  useEffect(() => { setExtra([]) }, [filterKey])

  const treeQ = useQuery({ queryKey: ['tree'], queryFn: getTree, staleTime: 5 * 60_000 })

  const papersQ = useQuery({
    queryKey: ['tree-papers', selCat, selSub, noteOnly, venue, debouncedKw],
    queryFn: () => browse({
      topics: [selCat],
      subtopics: selSub ? [`${selCat}::${selSub}`] : undefined,
      confs: venue ? [venue] : undefined,
      note_only: noteOnly,
      kw: debouncedKw || undefined,
      sort: 'conf',
      offset: 0,
      limit: PAGE_SIZE,
    }),
    enabled: hasSel,
    staleTime: 60_000,
  })

  const resultsRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (hasSel && window.innerWidth <= 900) resultsRef.current?.scrollIntoView({ block: 'start' })
  }, [hasSel, selCat, selSub])

  const tree = treeQ.data?.tree ?? []
  const filteredTree = useMemo(() => {
    const q = treeFilter.trim().toLowerCase()
    if (!q) return tree
    const out: TreeNode[] = []
    for (const c of tree) {
      const catHit = c.name.toLowerCase().includes(q)
      const kids = (c.children ?? []).filter((s) => s.name.toLowerCase().includes(q))
      if (catHit || kids.length > 0) {
        out.push({ ...c, children: catHit ? c.children : kids })
      }
    }
    return out
  }, [tree, treeFilter])

  const activeCat = useMemo(() => tree.find((c) => c.name === selCat), [tree, selCat])
  const activeSub = useMemo(() => activeCat?.children?.find((s) => s.name === selSub), [activeCat, selSub])
  const activeNode = activeSub ?? activeCat

  const pick = (cat: string, sub = '') => {
    const next = new URLSearchParams()
    if (cat) next.set('cat', cat)
    if (sub) next.set('sub', sub)
    setSp(next)
  }

  const toggle = (cat: string) => setOpen((s) => {
    const n = new Set(s)
    if (n.has(cat)) n.delete(cat)
    else n.add(cat)
    return n
  })

  const papers = useMemo(() => [...(papersQ.data?.results ?? []), ...extra], [papersQ.data?.results, extra])
  const totalMatched = papersQ.data?.total ?? 0
  const hasMore = totalMatched > papers.length

  const loadMore = async () => {
    if (loadingMore || !hasMore) return
    setLoadingMore(true)
    try {
      const res = await browse({
        topics: [selCat],
        subtopics: selSub ? [`${selCat}::${selSub}`] : undefined,
        confs: venue ? [venue] : undefined,
        note_only: noteOnly,
        kw: debouncedKw || undefined,
        sort: 'conf',
        offset: papers.length,
        limit: PAGE_SIZE,
      })
      setExtra((prev) => [...prev, ...res.results])
    } finally {
      setLoadingMore(false)
    }
  }

  const countOf = (n: TreeNode) => (noteOnly ? (n.note_count ?? 0) : n.count)
  const mindMapGroups = useMemo<MindMapGroup[]>(() => (
    tree.map((cat) => ({
      id: cat.id,
      title: cat.name,
      countLabel: `${fmt(countOf(cat))} 篇`,
      onClick: () => pick(cat.name),
      items: (cat.children ?? []).map((sub) => ({
        id: sub.id,
        title: sub.name,
        countLabel: `${fmt(countOf(sub))}`,
        meta: sub.note_count ? `筆記 ${fmt(sub.note_count)}` : undefined,
        onClick: () => pick(cat.name, sub.name),
      })),
    }))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  ), [tree, noteOnly])
  const knowledgeLink = selSub
    ? `/knowledge?category=${encodeURIComponent(selCat)}&subcategory=${encodeURIComponent(selSub)}`
    : `/knowledge?category=${encodeURIComponent(selCat)}`

  return (
    <div className="split">
      <aside className="side" style={{ display: 'block' }} aria-label="論文分類樹">
        <div className="section-title" style={{ marginTop: 6 }}>論文分類樹</div>
        <div className="tside-tools">
          <input
            type="search"
            className="input"
            style={{ width: '100%', padding: '5px 9px', fontSize: 12.5 }}
            placeholder="搜尋分類或子分類…"
            value={treeFilter}
            onChange={(e) => setTreeFilter(e.target.value)}
          />
          <label className="chk" style={{ fontSize: 12.5 }}>
            <input type="checkbox" checked={noteOnly} onChange={(e) => setNoteOnly(e.target.checked)} />
            只看有筆記的論文
          </label>
        </div>

        {treeQ.isLoading && <TextSkeleton lines={12} />}
        {treeQ.error && <ErrorState error={treeQ.error} onRetry={() => treeQ.refetch()} />}
        {treeQ.data && (
          <ul role="tree" className="tree" style={{ listStyle: 'none' }}>
            {filteredTree.map((cat) => {
              const kids = cat.children ?? []
              const isOpen = Boolean(treeFilter.trim()) || open.has(cat.name)
              const isSelected = selCat === cat.name && !selSub
              return (
                <li key={cat.id} role="treeitem" aria-expanded={kids.length ? isOpen : undefined} aria-selected={isSelected}>
                  <button
                    className={`tnode-row ${isSelected ? 'on' : ''}`}
                    onClick={() => { toggle(cat.name); pick(cat.name) }}
                  >
                    <span className={`caret ${isOpen ? 'open' : ''}`} aria-hidden>
                      {kids.length > 0 && <CaretRight size={12} weight="bold" />}
                    </span>
                    <span className="name" title={cat.name}>{cat.name}</span>
                    <span className="tnode-meta">{fmt(countOf(cat))}</span>
                  </button>
                  {kids.length > 0 && isOpen && (
                    <ul role="group" className="tkids" style={{ listStyle: 'none' }}>
                      {kids.map((sub) => {
                        const subSel = selCat === cat.name && selSub === sub.name
                        return (
                          <li key={sub.id} role="treeitem" aria-selected={subSel}>
                            <button
                              className={`tnode-row ${subSel ? 'on' : ''}`}
                              onClick={() => pick(cat.name, sub.name)}
                            >
                              <span className="caret" aria-hidden />
                              <span className="name" title={sub.name}>{sub.name}</span>
                              <span className="tnode-meta">{fmt(countOf(sub))}</span>
                            </button>
                          </li>
                        )
                      })}
                    </ul>
                  )}
                </li>
              )
            })}
          </ul>
        )}
      </aside>

      <div style={{ minWidth: 0, scrollMarginTop: 16 }} ref={resultsRef}>
        {!hasSel && (
          <>
            <PageHead
              title="分類樹"
              actions={
                <div className="seg" role="tablist" aria-label="總覽檢視方式">
                  <button role="tab" aria-selected={overviewMode === 'radial'} className={overviewMode === 'radial' ? 'on' : ''} onClick={() => switchOverview('radial')}>放射心智圖</button>
                  <button role="tab" aria-selected={overviewMode === 'lanes'} className={overviewMode === 'lanes' ? 'on' : ''} onClick={() => switchOverview('lanes')}>架構泳道</button>
                  <button role="tab" aria-selected={overviewMode === 'cards'} className={overviewMode === 'cards' ? 'on' : ''} onClick={() => switchOverview('cards')}>分類卡片</button>
                </div>
              }
            >
              {treeQ.data && (
                <><b>{fmt(treeQ.data.total)}</b> 篇論文 · <b>{fmt(treeQ.data.total_notes)}</b> 篇筆記（{pct(treeQ.data.total_notes, treeQ.data.total)}%）</>
              )}
            </PageHead>
            {treeQ.isLoading && <CardSkeleton count={6} />}
            {treeQ.error && <ErrorState error={treeQ.error} onRetry={() => treeQ.refetch()} />}
            {tree.length > 0 && overviewMode === 'radial' && (
              <AtlasRadialMindMap
                kicker="PAPER ATLAS"
                centerValue={fmt(treeQ.data?.total ?? 0)}
                centerSub={`${tree.length} 領域 · ${tree.reduce((s, c) => s + (c.children?.length ?? 0), 0)} 子題`}
                groups={mindMapGroups}
                forceExpandAll={Boolean(treeFilter.trim())}
              />
            )}
            {tree.length > 0 && overviewMode === 'lanes' && (
              <AtlasLanesMindMap groups={mindMapGroups} />
            )}
            {tree.length > 0 && overviewMode === 'cards' && (
              <div className="tgrid">
                {tree.map((cat) => {
                  const notes = cat.note_count ?? 0
                  const rate = pct(notes, cat.count)
                  const topSubs = (cat.children ?? []).filter((s) => s.name !== '其他 / 綜合').slice(0, 5)
                  return (
                    <article key={cat.id} className="tcard">
                      <button type="button" className="tcard-head" onClick={() => pick(cat.name)}>
                        <h3>{cat.name}</h3>
                        <span className="tcard-cnt">{fmt(countOf(cat))} 篇</span>
                      </button>
                      <div className="tcard-cov">
                        <span>已寫筆記 {fmt(notes)} / {fmt(cat.count)} 篇（{rate}%）</span>
                        <div className="tbar-track"><div className="tbar-fill" style={{ width: `${rate}%` }} /></div>
                      </div>
                      {topSubs.length > 0 && (
                        <div className="tcard-subs">
                          {topSubs.map((sub) => (
                            <button key={sub.id} type="button" className="tsub-pill" onClick={() => pick(cat.name, sub.name)}>
                              {sub.name} <span>{fmt(countOf(sub))}</span>
                            </button>
                          ))}
                        </div>
                      )}
                    </article>
                  )
                })}
              </div>
            )}
          </>
        )}

        {hasSel && (
          <>
            <header className="page-head">
              <nav className="crumbs" aria-label="路徑">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  <button className="fmore" style={{ color: 'inherit', padding: 0 }} onClick={() => pick('')}>全部分類</button>
                  <CaretRight size={10} />
                </span>
                {selSub && (
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <button className="fmore" style={{ color: 'inherit', padding: 0 }} onClick={() => pick(selCat)}>{selCat}</button>
                    <CaretRight size={10} />
                  </span>
                )}
                <span>{selSub || selCat}</span>
              </nav>
              <div className="thead-row">
                <div>
                  <h1>{selSub || selCat}</h1>
                  {activeNode && (
                    <p>
                      <span className="num">{fmt(activeNode.count)}</span> 篇論文 · 已寫筆記{' '}
                      <span className="num">{fmt(activeNode.note_count ?? 0)}</span> 篇（{pct(activeNode.note_count ?? 0, activeNode.count)}%）
                    </p>
                  )}
                </div>
                <Link to={knowledgeLink} className="btn btn-sm" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  在知識網看洞見 <ArrowRight size={13} />
                </Link>
              </div>
            </header>

            {activeCat && (activeCat.children?.length ?? 0) > 1 && (
              <div className="tsub-strip" role="group" aria-label="子分類">
                <button type="button" className={`tsub-pill ${!selSub ? 'on' : ''}`} onClick={() => pick(selCat)}>
                  全部 <span>{fmt(countOf(activeCat))}</span>
                </button>
                {activeCat.children!.map((sub) => (
                  <button
                    key={sub.id}
                    type="button"
                    className={`tsub-pill ${selSub === sub.name ? 'on' : ''}`}
                    onClick={() => pick(selCat, sub.name)}
                  >
                    {sub.name} <span>{fmt(countOf(sub))}</span>
                  </button>
                ))}
              </div>
            )}

            <div className="toolbar">
              <input
                type="search"
                className="input"
                style={{ flex: '1 1 220px', maxWidth: 320, padding: '5px 10px', fontSize: 13 }}
                placeholder="在此分類內搜尋標題或摘要…"
                value={kw}
                onChange={(e) => setKw(e.target.value)}
              />
              {(treeQ.data?.venues?.length ?? 0) > 1 && (
                <select
                  className="input"
                  aria-label="篩選會議"
                  style={{ width: 155, padding: '5px 8px', fontSize: 13 }}
                  value={venue}
                  onChange={(e) => setVenue(e.target.value)}
                >
                  <option value="">全部會議</option>
                  {treeQ.data!.venues.map((v) => <option key={v} value={v}>{v}</option>)}
                </select>
              )}
              <label className="chk">
                <input type="checkbox" checked={noteOnly} onChange={(e) => setNoteOnly(e.target.checked)} />
                只看有筆記
              </label>
              {papersQ.data && (
                <span className="result-count" style={{ marginLeft: 'auto' }}>
                  符合 <b>{fmt(totalMatched)}</b> 篇
                </span>
              )}
            </div>

            {papersQ.isLoading && <CardSkeleton count={5} />}
            {papersQ.error && <ErrorState error={papersQ.error} onRetry={() => papersQ.refetch()} />}
            {papersQ.data && papers.length === 0 && (
              <Empty icon={<TreeStructure size={22} />} title="這個條件下沒有論文" />
            )}
            {papers.length > 0 && (
              <>
                <div className="plist fade-in">
                  {papers.map((p, i) => <PaperCard key={`${p.conf}:${p.id}:${i}`} p={p} />)}
                </div>
                {hasMore && (
                  <div style={{ display: 'flex', justifyContent: 'center', margin: '20px 0 8px' }}>
                    <button type="button" className="btn" disabled={loadingMore} onClick={loadMore}>
                      {loadingMore ? '載入中…' : `載入更多（已顯示 ${fmt(papers.length)} / ${fmt(totalMatched)}）`}
                    </button>
                  </div>
                )}
              </>
            )}
          </>
        )}
      </div>
    </div>
  )
}
