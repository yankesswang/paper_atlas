import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { CaretLeft, CaretRight, CheckCircle, MagnifyingGlass } from '@phosphor-icons/react'
import { api, browse, getFacets } from '../api/client'
import type { BrowseParams, Paper } from '../types'

const pageSize = 3
type Choice = Pick<Paper, 'conf' | 'id' | 'title' | 'title_zh' | 'category' | 'note_path' | 'venue'>

// The browse index covers translated titles, abstracts and insights. Keep the
// original picker lookup for IDs, note paths and separated search terms.
async function searchPapers(params: BrowseParams) {
  const data = await browse(params)
  if (data.total || !params.kw || params.confs || params.topics) return data
  const fallback = await api.get<{ items: Choice[]; total: number }>('/api/x-articles/sources', {
    params: { kind: 'paper', q: params.kw, only_with_note: params.note_only, limit: 100 },
  })
  const offset = params.offset ?? 0
  const { items, total } = fallback.data
  return { results: items.slice(offset, offset + pageSize), total: items.length, capped: total > items.length }
}

export default function XPaperPicker({ visible, conf, paperId, onSelect }: {
  visible: boolean
  conf: string
  paperId: string
  onSelect: (paper: Choice) => void
}) {
  const [text, setText] = useState('')
  const [keyword, setKeyword] = useState('')
  const [venue, setVenue] = useState('')
  const [topic, setTopic] = useState('')
  const [notesOnly, setNotesOnly] = useState(true)
  const [page, setPage] = useState(0)
  const list = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const timer = setTimeout(() => setKeyword(text.trim()), 220)
    return () => clearTimeout(timer)
  }, [text])

  const facets = useQuery({
    queryKey: ['facets', { note_only: notesOnly }],
    queryFn: () => getFacets({ note_only: notesOnly }),
    enabled: visible, staleTime: 600_000,
  })
  const params: BrowseParams = {
    kw: keyword, note_only: notesOnly, sort: 'year', limit: pageSize, offset: page * pageSize,
    confs: venue ? [venue] : undefined, topics: topic ? [topic] : undefined,
  }
  const typing = keyword !== text.trim()
  const query = useQuery({
    queryKey: ['x-paper-picker', params], queryFn: () => searchPapers(params),
    enabled: visible && !typing, staleTime: 60_000,
  })
  if (!visible) return null
  const pending = typing || query.isPending
  const items = pending ? [] : query.data?.results ?? []
  const total = query.data?.total ?? 0
  const pages = Math.ceil(total / pageSize)
  const capped = query.data && 'capped' in query.data && query.data.capped
  const filtered = text || topic || venue || !notesOnly

  function reset() {
    setText('')
    setKeyword('')
    setTopic('')
    setVenue('')
    setNotesOnly(true)
    setPage(0)
  }

  return (
    <div className="xa-picker-box">
      <div className="xa-search">
        <MagnifyingGlass size={18} aria-hidden />
        <input type="search" className="xa-input" aria-label="搜尋論文" placeholder="搜尋中英文標題、摘要或重點"
          value={text} onChange={e => { setText(e.target.value); setPage(0) }}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing || !items.length) return
            if (e.key === 'Enter') onSelect(items[0])
            if (e.key === 'ArrowDown') {
              e.preventDefault()
              list.current?.querySelector('button')?.focus()
            }
          }} />
      </div>
      <div className="xa-filters">
        <select className="xa-input" aria-label="論文主題" value={topic} onChange={e => { setTopic(e.target.value); setPage(0) }}>
          <option value="">全部主題</option>
          {facets.data?.topics.filter(x => x.n || x.v === topic).map(x => <option key={x.v} value={x.v}>{x.v}</option>)}
        </select>
        <select className="xa-input" aria-label="會議" value={venue} onChange={e => { setVenue(e.target.value); setPage(0) }}>
          <option value="">全部會議</option>
          {facets.data?.confs.filter(x => x.n || x.v === venue).map(x => <option key={x.v} value={x.v}>{x.v}</option>)}
        </select>
      </div>
      <div className="xa-picker-head">
        <label className="xa-picker-check">
          <input type="checkbox" checked={notesOnly} onChange={e => { setNotesOnly(e.target.checked); setPage(0) }} />
          僅深度筆記
        </label>
        {filtered && <button className="btn" onClick={reset}>重設</button>}
        <span role="status">{pending ? '搜尋中…' : query.isError ? '搜尋失敗' : `${total.toLocaleString()}${capped ? '+' : ''} 篇`}</span>
      </div>
      {facets.isError && <button className="btn" onClick={() => facets.refetch()}>重新載入篩選選項</button>}
      {query.isError && !pending && <button className="btn" onClick={() => query.refetch()}>重新搜尋</button>}
      {!pending && !query.isError && !items.length && <div className="xa-picker-empty">沒有符合的論文，請調整關鍵字或篩選條件。</div>}
      <div ref={list} onKeyDown={e => {
        if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
        e.preventDefault()
        const row = e.target as HTMLElement
        const next = e.key === 'ArrowDown' ? row.nextElementSibling : row.previousElementSibling
        if (next instanceof HTMLElement) next.focus()
        else if (e.key === 'ArrowUp') row.closest('.xa-picker-box')?.querySelector('input')?.focus()
      }}>
        {items.map(item => {
          const active = conf === item.conf && paperId === String(item.id)
          return (
            <button key={`${item.conf}:${item.id}`} aria-pressed={active} className={`xa-picker-item ${active ? 'active' : ''}`}
              onClick={() => onSelect(item)} title={item.title}>
              <div className="xa-picker-title">{item.title_zh || item.title}</div>
              <div className="xa-picker-meta">
                {item.venue || item.conf}{item.category && ` · ${item.category}`}
                {!notesOnly && item.note_path && <span className="xa-fmt-tag xa-fmt-tag--note">有筆記</span>}
                {active && <CheckCircle size={16} weight="fill" />}
              </div>
            </button>
          )
        })}
      </div>
      {!pending && pages > 1 && (
        <div className="xa-pager">
          <button className="btn btn-ghost" aria-label="上一頁" disabled={!page} onClick={() => setPage(page - 1)}><CaretLeft /></button>
          <input key={page} type="text" inputMode="numeric" aria-label="輸入頁碼，按 Enter 跳頁"
            className="xa-input" defaultValue={page + 1} onFocus={e => e.target.select()}
            onBlur={e => { e.target.value = String(page + 1) }}
            onKeyDown={e => {
              if (e.key === 'Escape') e.currentTarget.blur()
              if (e.key !== 'Enter') return
              const target = Number(e.currentTarget.value)
              if (Number.isInteger(target) && target >= 1 && target <= pages) setPage(target - 1)
              else e.currentTarget.select()
            }} />
          <span>/ {pages.toLocaleString()}</span>
          <button className="btn btn-ghost" aria-label="下一頁" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}><CaretRight /></button>
        </div>
      )}
    </div>
  )
}
