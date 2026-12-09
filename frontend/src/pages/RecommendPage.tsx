import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { Sparkle } from '@phosphor-icons/react'
import { getRecommend, getRecommendConfs, type RecItem } from '../api/client'
import { Empty, ErrorState, PageHead, CardSkeleton, fmt } from '../components/ui'

const STEP = 50
const FOLDER = (f: string) => f.replace(/^\d+_/, '')

function Row({ r }: { r: RecItem }) {
  return (
    <Link className="pcard" to={`/paper/${encodeURIComponent(r.conf)}/${encodeURIComponent(r.id)}`}>
      <span className="pcard-idx">{r.rank}</span>
      <div className="pcard-title">{r.title_zh || r.title}</div>
      {r.title_zh && <div className="pcard-en">{r.title}</div>}
      <div className="meta">
        <span className="tag tag-venue">{r.venue}</span>
        <span className="tag">{r.type}</span>
        {r.tech_tags.map((t) => <span key={t} className="tag tag-cat">{t}</span>)}
        <span className="tag tag-acc" title={`knn ${r.knn.toFixed(3)} · tagsim ${r.tagsim?.toFixed(3) ?? '—'}`}>
          興趣 {(r.score * 100).toFixed(1)}
        </span>
        {r.note === 'v2' && <span className="tag tag-ok">新版筆記</span>}
        {r.note === 'v1' && <span className="tag tag-hl">舊版筆記</span>}
      </div>
      <div className="pcard-body dim">
        最像你的筆記：<b>{r.nearest_note}</b>（{FOLDER(r.nearest_folder)}）
      </div>
      {r.matched.length > 0 && (
        <div className="meta">{r.matched.map((t) => <span key={t} className="tag tag-hl">{t}</span>)}</div>
      )}
      {r.tags.length > 0 && <div className="pcard-tags">{r.tags.map((t) => <span key={t}>{t}</span>)}</div>}
    </Link>
  )
}

export default function RecommendPage() {
  const [conf, setConf] = useState('emnlp2026')
  const confsQ = useQuery({ queryKey: ['recommend-confs'], queryFn: getRecommendConfs, staleTime: 60_000 })
  const venueName = confsQ.data?.find((c) => c.conf === conf)?.venue ?? conf
  const [folder, setFolder] = useState('')
  const [cat, setCat] = useState('')
  const [noteFilter, setNoteFilter] = useState<'all' | 'none' | 'has'>('all')
  const [limit, setLimit] = useState(STEP)
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['recommend', conf], queryFn: () => getRecommend(conf, 5000), staleTime: 60_000,
  })
  const folders = useMemo(() => {
    const m = new Map<string, number>()
    data?.items.forEach((r) => m.set(r.nearest_folder, (m.get(r.nearest_folder) ?? 0) + 1))
    return [...m.entries()].sort((a, b) => a[0].localeCompare(b[0]))
  }, [data])
  const cats = useMemo(() => {
    const m = new Map<string, number>()
    data?.items.forEach((r) => r.tech_tags.forEach((t) => m.set(t, (m.get(t) ?? 0) + 1)))
    return [...m.entries()].sort((a, b) => b[1] - a[1])
  }, [data])
  const rows = useMemo(() => (data?.items ?? []).filter((r) =>
    (!folder || r.nearest_folder === folder) &&
    (!cat || (cat === '(無類別)' ? r.tech_tags.length === 0 : r.tech_tags.includes(cat))) &&
    (noteFilter === 'all' || (noteFilter === 'none' ? !r.note : !!r.note))), [data, folder, noteFilter])

  return (
    <div className="page">
      <PageHead title="興趣推薦">
        依你 vault 裡的手寫筆記推估興趣：65% 看論文與筆記的向量相似度，35% 看論文 tag 與你的興趣 tag 相似度。
        {data && <> 目前顯示 {venueName} 共 {fmt(data.items.length)} 篇，依興趣排序。</>}
      </PageHead>
      <div className="toolbar">
        <select className="input" value={conf} aria-label="會議"
          onChange={(e) => { setConf(e.target.value); setFolder(''); setCat(''); setLimit(STEP) }}>
          {(confsQ.data ?? [{ conf, venue: venueName }]).map((c) => <option key={c.conf} value={c.conf}>{c.venue}</option>)}
        </select>
        <select className="input" value={cat} aria-label="依技術類別篩選"
          onChange={(e) => { setCat(e.target.value); setLimit(STEP) }}>
          <option value="">全部類別</option>
          {cats.map(([t, n]) => <option key={t} value={t}>{t}（{n}）</option>)}
          <option value="(無類別)">(無類別)</option>
        </select>
        <select className="input" value={folder} aria-label="依最近筆記資料夾篩選"
          onChange={(e) => { setFolder(e.target.value); setLimit(STEP) }}>
          <option value="">全部資料夾</option>
          {folders.map(([f, n]) => <option key={f} value={f}>{f}（{n}）</option>)}
        </select>
        <select className="input" value={noteFilter} aria-label="筆記狀態"
          onChange={(e) => { setNoteFilter(e.target.value as typeof noteFilter); setLimit(STEP) }}>
          <option value="all">全部</option>
          <option value="none">尚無筆記</option>
          <option value="has">已有筆記</option>
        </select>
        <span className="result-count"><b>{fmt(rows.length)}</b> 篇</span>
      </div>
      {isLoading && <CardSkeleton count={6} />}
      {error && <ErrorState error={error} onRetry={() => refetch()} />}
      {data && rows.length === 0 && <Empty icon={<Sparkle size={22} />} title="沒有符合的論文" />}
      {rows.length > 0 && (
        <>
          <div className="plist">{rows.slice(0, limit).map((r) => <Row key={r.paper_id} r={r} />)}</div>
          {rows.length > limit && (
            <div className="load-more">
              <button className="btn btn-ghost" onClick={() => setLimit(limit + STEP)}>
                再顯示 {Math.min(STEP, rows.length - limit)} 篇（剩 {fmt(rows.length - limit)}）
              </button>
            </div>
          )}
        </>
      )}
    </div>
  )
}
