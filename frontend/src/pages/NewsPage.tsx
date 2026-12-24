import { digestBase } from '../api/digestBase'
import DigestFrame from './DigestPage'
import { useState, type CSSProperties, type ReactNode } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { keepPreviousData, useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { MagnifyingGlass, Newspaper } from '@phosphor-icons/react'
import { getNews, listNews, type NewsFigure, type NewsItem, type NewsPoint } from '../api/client'
import { Empty, ErrorState, PageHead, Spinner, TextSkeleton, fmt } from '../components/ui'
import './NewsPage.css'

/* 新聞庫：AI Digest 每天 7 分以上的新聞，一篇一份結構化筆記（一句話結論／帶標籤重點／重要性／背景／重點圖）。
   左欄依主題、類型、公司篩選，篩選條件放在網址參數；/news/:id 是單篇。 */

const TOPIC_ORDER = [
  'Long-Horizon Agent 與自主研究', 'Multi-Agent 系統與評估', 'Agent Memory 與 Skill Learning',
  'Context 壓縮與推理效率', 'Agent 系統架構與工程實踐', '理論與基礎', '模型研究', '金融與量化 AI', '產業與應用',
]
const PAGE = 30

function dateOf(n: NewsItem) {
  return n.digest_dates?.[0] ?? ''
}

// 帶單位的數字加粗，掃一眼抓到關鍵值（不碰「Nemotron 3.5」這種型號）
function boldNumbers(s: string): ReactNode[] {
  return s.split(/(\d[\d,.]*\s?(?:%|×|倍|x(?![A-Za-z])))/g).map((p, i) => (i % 2 ? <strong key={i}>{p}</strong> : p))
}

function Points({ points }: { points: NewsPoint[] }) {
  return (
    <ul className="news-points">
      {points.map((p, i) => (
        <li key={i} className={p.label ? 'has-label' : undefined}>
          {p.label && <span className="news-label">{p.label}</span>}
          <span>{boldNumbers(p.text)}</span>
        </li>
      ))}
    </ul>
  )
}

const savedEndpoint = digestBase() + '/__ai-news/api/saved'

function SaveNews({ n }: { n: NewsItem }) {
  const client = useQueryClient()
  const key = ['digest-saved']
  const saved = useQuery({
    queryKey: key,
    queryFn: async () => {
      const res = await fetch(savedEndpoint)
      if (!res.ok) throw new Error('無法讀取收藏')
      const data: { items: { url: string; id: string }[] } = await res.json()
      return new Map(data.items.map(item => [item.url, item.id]))
    },
    retry: 1,
    refetchOnMount: 'always',
  })
  const id = saved.data?.get(n.url)
  const toggle = useMutation({
    mutationFn: async () => {
      const res = await fetch(savedEndpoint + (id ? '/delete' : ''), {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(id ? { id } : {
          type: 'news', url: n.url, title: n.title_zh || n.title,
          summary: n.lead, source: n.source, digest_date: dateOf(n), image: n.image,
        }),
      })
      if (!res.ok || (await res.json()).ok === false) throw new Error('更新失敗')
    },
    onSettled: () => client.invalidateQueries({ queryKey: key }),
  })
  return <button type="button" className="btn btn-quiet btn-sm news-save"
    aria-pressed={!!id} disabled={saved.isPending || toggle.isPending || !n.url}
    onClick={() => saved.isError ? saved.refetch() : toggle.mutate()}>
    {saved.isError ? '重試載入收藏' : toggle.isError ? '更新失敗，重試' : id ? '已收藏' : '收藏'}
  </button>
}

function Meta({ n }: { n: NewsItem }) {
  return (
    <div className="news-meta">
      {n.score != null && <span className="news-score num">{n.score.toFixed(1)}</span>}
      {n.news_type && <span className="news-type">{n.news_type}</span>}
      <span>{dateOf(n)}</span>
      {n.source && <span>{n.source}</span>}
    </div>
  )
}

// ── 左欄篩選 ──
function Sidebar() {
  const [sp, setSp] = useSearchParams()
  const [q, setQ] = useState(sp.get('q') ?? '')
  const facets = useQuery({ queryKey: ['news-facets'], queryFn: () => listNews({ limit: 1 }) }).data?.facets
  const set = (k: string, v: string) => {
    const next = new URLSearchParams(sp)
    if (v && next.get(k) !== v) next.set(k, v)
    else next.delete(k)
    setSp(next)
  }
  const opt = (k: string, v: string, label: string, n?: number) => (
    <button key={v} type="button" className="news-opt" aria-pressed={sp.get(k) === v} onClick={() => set(k, v)}>
      <span className="lbl">{label}</span>
      {n != null && <span className="cnt">{n}</span>}
    </button>
  )
  return (
    <aside className="side news-side">
      <form className="input-icon" role="search" onSubmit={(e) => { e.preventDefault(); set('q', q.trim()) }}>
        <MagnifyingGlass size={15} />
        <input className="input" value={q} onChange={(e) => setQ(e.target.value)} placeholder="搜尋標題、重點、公司" aria-label="搜尋新聞" />
      </form>
      <div className="news-side-label">主題</div>
      {TOPIC_ORDER.filter((t) => facets?.topics[t]).map((t) => opt('topic', t, t, facets?.topics[t]))}
      {facets && Object.keys(facets.types).length > 0 && (
        <>
          <div className="news-side-label">類型</div>
          <div className="news-chips">{Object.entries(facets.types).map(([t, n]) => opt('type', t, t, n))}</div>
        </>
      )}
      {facets && facets.entities.length > 0 && (
        <>
          <div className="news-side-label">公司／模型／產品</div>
          <div className="news-chips">{facets.entities.map((e) => opt('entity', e.name, e.name, e.n))}</div>
        </>
      )}
    </aside>
  )
}

// ── 清單 ──
function NewsList() {
  const [sp, setSp] = useSearchParams()
  const offset = Number(sp.get('offset') ?? 0)
  const params = { q: sp.get('q') ?? '', topic: sp.get('topic') ?? '', type: sp.get('type') ?? '', entity: sp.get('entity') ?? '' }
  const list = useQuery({
    queryKey: ['news', params, offset],
    queryFn: () => listNews({ ...params, limit: PAGE, offset }),
    placeholderData: keepPreviousData,
  })
  const active = Object.entries(params).filter(([, v]) => v)
  const page = (o: number) => { const n = new URLSearchParams(sp); if (o) n.set('offset', String(o)); else n.delete('offset'); setSp(n) }

  return (
    <>
      <PageHead title="新聞庫">每日新聞重點</PageHead>
      {active.length > 0 && (
        <div className="news-active">
          {active.map(([k, v]) => <span key={k}>{v}</span>)}
          <button type="button" className="btn btn-quiet btn-sm" onClick={() => setSp(new URLSearchParams())}>清除篩選</button>
        </div>
      )}
      {list.isPending ? <TextSkeleton lines={8} /> : list.isError ? <ErrorState error={list.error} onRetry={() => list.refetch()} /> : (
        list.data.items.length === 0 ? (
          <Empty icon={<Newspaper size={22} />} title={active.length ? '沒有符合的新聞' : '新聞庫還是空的'}>
            {active.length ? '換個篩選條件試試。' : '每日 AI Digest 跑完後，7 分以上的新聞會自動收進來。'}
          </Empty>
        ) : (
          <>
            <p className="news-count">共 {fmt(list.data.total)} 則</p>
            <ol className="news-list">
              {list.data.items.map((n) => (
                <li key={n.id}>
                  <Link to={`/news/${n.id}`} className="news-card">
                    <Meta n={n} />
                    <h3>{n.title_zh || n.title}</h3>
                    {n.lead && <p className="news-card-lead">{n.lead}</p>}
                    {(n.entities.length > 0 || n.topic) && (
                      <div className="news-card-tags">
                        <span className="news-topic">{n.topic}</span>
                        {n.entities.slice(0, 4).map((e) => <span key={e}>{e}</span>)}
                      </div>
                    )}
                  </Link>
                  <SaveNews n={n} />
                </li>
              ))}
            </ol>
            {list.data.total > PAGE && (
              <div className="news-pager">
                <button className="btn btn-ghost btn-sm" disabled={offset === 0} onClick={() => page(Math.max(offset - PAGE, 0))}>上一頁</button>
                <span className="num">{offset / PAGE + 1} / {Math.ceil(list.data.total / PAGE)}</span>
                <button className="btn btn-ghost btn-sm" disabled={offset + PAGE >= list.data.total} onClick={() => page(offset + PAGE)}>下一頁</button>
              </div>
            )}
          </>
        )
      )}
    </>
  )
}

// ── 單篇 ──
function Figure({ f }: { f: NewsFigure }) {
  const local = 'http://127.0.0.1:1700/api/digest/figures/'
  const src = f.src.startsWith(local)
    ? digestBase() + '/__ai-news/api/digest/figures/' + f.src.slice(local.length)
    : f.src
  const [broken, setBroken] = useState(false)
  if (broken) return null
  const lines = (f.explain ?? '').split('\n').filter(Boolean)
  const parts = lines.length <= 2 ? lines : [lines.slice(0, -1).join(''), lines[lines.length - 1]]
  const labels = ['圖解', '啟示']
  return (
    <figure className="news-fig">
      <a href={src} target="_blank" rel="noreferrer">
        <img src={src} alt={f.explain || f.caption || ''} loading="lazy" referrerPolicy="no-referrer" onError={() => setBroken(true)} />
      </a>
      {lines.length > 1 ? (
        <figcaption><dl>{parts.map((l, i) => <div key={i}><dt>{labels[i]}</dt><dd>{boldNumbers(l)}</dd></div>)}</dl></figcaption>
      ) : (f.explain || f.caption) && <figcaption><p>{f.explain || f.caption}</p></figcaption>}
    </figure>
  )
}

function Detail({ id }: { id: string }) {
  const q = useQuery({ queryKey: ['news-item', id], queryFn: () => getNews(id) })
  if (q.isPending) return <Spinner label="載入中" />
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  const n = q.data
  return (
    <article className="news-detail">
      <Link to="/news" className="news-back">← 新聞庫</Link>
      <div className="news-detail-tools"><Meta n={n} /><SaveNews n={n} /></div>
      <h1>{n.title_zh || n.title}</h1>
      {n.title_en && n.title_en !== n.title_zh && <p className="news-en">{n.title_en}</p>}
      <div className="news-card-tags">
        <Link to={`/news?topic=${encodeURIComponent(n.topic)}`} className="news-topic">{n.topic}</Link>
        {n.entities.map((e) => <Link key={e} to={`/news?entity=${encodeURIComponent(e)}`}>{e}</Link>)}
      </div>

      {n.lead && <p className="news-lead">{boldNumbers(n.lead)}</p>}
      {n.background && (
        <details className="news-bg" open>
          <summary><span>背景</span><em>{n.background}</em></summary>
        </details>
      )}
      {n.points.length > 0 && <section><h2>重點</h2><Points points={n.points} /></section>}
      {n.why && <section><h2>為什麼重要</h2><p>{n.why}</p></section>}
      {(n.figures?.length ?? 0) > 0 && (
        <section><h2>重點圖</h2><div className="news-figs">{n.figures!.map((f) => <Figure key={f.src} f={f} />)}</div></section>
      )}
      {n.community && <section><h2>社群討論</h2><p>{n.community}</p></section>}

      <footer className="news-foot">
        <a className="btn btn-ghost btn-sm" href={n.url} target="_blank" rel="noreferrer">讀原文 </a>
        <span>收錄：{n.digest_dates.join('、')}</span>
      </footer>
      {n.full_zh && (
        <details className="news-full">
          <summary>原文全文（繁中）</summary>
          <div>{n.full_zh.split('\n').filter(Boolean).map((l, i) => <p key={i}>{l}</p>)}</div>
        </details>
      )}
    </article>
  )
}

const newsViews = [
  ['list', '全部新聞'], ['news', 'AI Digest'], ['atlas-notes', '筆記專區'], ['notes', '生成筆記'],
  ['models', '模型庫'], ['library', '歷史資料庫'], ['saved', '我的收藏'],
] as const

const fontKey = 'atlas-news-font-percent'

function readFontSize() {
  try {
    const value = Number(localStorage.getItem(fontKey))
    if (value >= 90 && value <= 150 && value % 10 === 0) return value
  } catch { /* Storage may be unavailable in private browsing. */ }
  return 100
}

export default function NewsPage({ digest = false }: { digest?: boolean }) {
  const { id } = useParams()
  const [sp] = useSearchParams()
  const [percent, setPercent] = useState(readFontSize)
  function resize(value: number) {
    setPercent(value)
    try { localStorage.setItem(fontKey, String(value)) } catch { /* Keep the session value. */ }
  }
  const requested = digest ? 'news' : sp.get('saved') === '1' ? 'saved' : sp.get('view')
  const [view, title] = (!id && newsViews.find(([key]) => key === requested)) || newsViews[0]

  function viewUrl(key: string) {
    const params = new URLSearchParams(sp)
    params.delete('saved')
    params.delete('view')
    if (key === 'atlas-notes') return { pathname: '/notes' }
    if (key === 'news') return { pathname: '/digest', search: params.toString() }
    if (key !== 'list') params.set('view', key)
    return { pathname: '/news', search: params.toString() }
  }

  return (
    <>
      <div className="news-header">
        <nav className="news-views" aria-label="新聞庫檢視">
          <Link to={viewUrl('news')} aria-current={view === 'news' ? 'page' : undefined}>AI Digest</Link>
        </nav>
        <div className="news-font" role="group" aria-label="閱讀字級">
          <button disabled={percent <= 90} onClick={() => resize(percent - 10)} title="縮小字級" aria-label="縮小字級">A−</button>
          <button onClick={() => resize(100)} title="還原字級" aria-label={`目前字級 ${percent}%，還原字級`} aria-live="polite">{percent}%</button>
          <button disabled={percent >= 150} onClick={() => resize(percent + 10)} title="放大字級" aria-label="放大字級">A＋</button>
        </div>
        {view !== 'list' && <DigestFrame view={view} title={title} percent={percent} />}
      </div>
      {view === 'list' && (
        <div className="split news-page">
          <Sidebar />
          <main className="news-main" style={{ '--reading-scale': percent / 100 } as CSSProperties}>{id ? <Detail key={id} id={id} /> : <NewsList />}</main>
        </div>
      )}
    </>
  )
}
