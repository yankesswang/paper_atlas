import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  BookmarksSimple, Folder, FunnelSimple, MagnifyingGlass, PencilSimple, Plus, Trash, X,
} from '@phosphor-icons/react'
import { createCollection, deleteCollection, deleteTag, renameCollection, renameTag } from '../api/client'
import { paperHref } from '../components/PaperCard'
import PaperUrlImport from '../components/PaperUrlImport'
import { Empty, ErrorState, PageHead, TextSkeleton } from '../components/ui'
import { PaperLibraryActions, STATUS_CLS, STATUS_TEXT, useLibrary } from '../components/library'
import type { LibraryItem, ReadStatus } from '../types'

const SORTS = { updated: '最近更新', created: '收藏時間', title: '標題' } as const
type SortKey = keyof typeof SORTS

const detail = (e: unknown) => {
  const d = (e as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail
  return typeof d === 'string' ? d : '操作失敗，請稍後再試。'
}

// 筆記摘要：去掉 Markdown 記號，只留文字
const excerpt = (md: string) =>
  md.replace(/```[\s\S]*?```/g, ' ')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[#>*_`~$|-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 220)

const fmtDate = (iso: string) => {
  const d = new Date(iso)
  const now = new Date()
  return `${d.getFullYear() !== now.getFullYear() ? `${d.getFullYear()}/` : ''}${d.getMonth() + 1}/${d.getDate()}`
}

export default function LibraryPage() {
  const [sp, setSp] = useSearchParams()
  const q = useLibrary()
  const qc = useQueryClient()
  const [manage, setManage] = useState(false)
  const [newCol, setNewCol] = useState<string | null>(null)
  const [showSide, setShowSide] = useState(false)
  const [err, setErr] = useState('')

  const col = sp.get('c') ?? ''
  const tag = sp.get('tag') ?? ''
  const status = (sp.get('status') ?? '') as ReadStatus | ''
  const kw = sp.get('q') ?? ''
  const sort = (sp.get('sort') ?? 'updated') as SortKey

  const set = (patch: Record<string, string>) => {
    const next = new URLSearchParams(sp)
    for (const [k, v] of Object.entries(patch)) { if (v) next.set(k, v); else next.delete(k) }
    setSp(next, { replace: true })
  }

  const refresh = () => qc.invalidateQueries({ queryKey: ['library'] })
  const onErr = (e: unknown) => setErr(detail(e))
  const createM = useMutation({ mutationFn: createCollection, onSuccess: () => { setNewCol(null); setErr(''); refresh() }, onError: onErr })
  const renameColM = useMutation({ mutationFn: (v: { id: string; name: string }) => renameCollection(v.id, v.name), onSuccess: refresh, onError: onErr })
  const deleteColM = useMutation({ mutationFn: deleteCollection, onSuccess: refresh, onError: onErr })
  const renameTagM = useMutation({ mutationFn: (v: { old: string; name: string }) => renameTag(v.old, v.name), onSuccess: refresh, onError: onErr })
  const deleteTagM = useMutation({ mutationFn: deleteTag, onSuccess: refresh, onError: onErr })

  const data = q.data
  const colName = useMemo(() => new Map((data?.collections ?? []).map((c) => [c.id, c.name])), [data])
  const statusCount = useMemo(() => {
    const n: Record<ReadStatus, number> = { todo: 0, reading: 0, done: 0 }
    for (const i of data?.items ?? []) n[i.status] += 1
    return n
  }, [data])

  const items = useMemo(() => {
    const k = kw.trim().toLowerCase()
    const list = (data?.items ?? []).filter((i) =>
      (!col || i.collections.includes(col)) &&
      (!tag || i.tags.includes(tag)) &&
      (!status || i.status === status) &&
      (!k || [i.title, i.title_zh ?? '', i.venue, i.category ?? '', i.note, ...i.tags].some((s) => s.toLowerCase().includes(k))))
    const by: Record<SortKey, (a: LibraryItem, b: LibraryItem) => number> = {
      updated: (a, b) => b.updated.localeCompare(a.updated),
      created: (a, b) => b.created.localeCompare(a.created),
      title: (a, b) => (a.title_zh || a.title).localeCompare(b.title_zh || b.title),
    }
    return list.sort(by[sort] ?? by.updated)
  }, [data, col, tag, status, kw, sort])

  const filtered = !!(col || tag || status || kw)
  const total = data?.items.length ?? 0

  const renameCol = (id: string, name: string) => {
    const v = window.prompt('分類的新名稱', name)?.trim()
    if (v && v !== name) renameColM.mutate({ id, name: v })
  }
  const removeCol = (id: string, name: string) => {
    if (window.confirm(`刪除分類「${name}」？裡面的論文仍會留在收藏中。`)) {
      deleteColM.mutate(id)
      if (col === id) set({ c: '' })
    }
  }
  const renameT = (old: string) => {
    const v = window.prompt('標籤的新名稱（和現有標籤同名會合併）', old)?.trim().replace(/^#/, '')
    if (v && v !== old) { renameTagM.mutate({ old, name: v }); if (tag === old) set({ tag: v }) }
  }
  const removeT = (name: string) => {
    if (window.confirm(`從所有收藏移除標籤「#${name}」？`)) { deleteTagM.mutate(name); if (tag === name) set({ tag: '' }) }
  }

  const side = data && (
    <aside className={`side lib-side ${showSide ? 'open' : ''}`} aria-label="收藏分類">
      <button className="lib-opt lib-all" aria-pressed={!col && !tag && !status} onClick={() => set({ c: '', tag: '', status: '' })}>
        <BookmarksSimple size={16} /><span className="lbl">全部收藏</span><span className="cnt">{total}</span>
      </button>

      <div className="lib-group">
        <div className="lib-group-head">閱讀狀態</div>
        {(Object.keys(STATUS_TEXT) as ReadStatus[]).map((s) => (
          <button key={s} className="lib-opt" aria-pressed={status === s} onClick={() => set({ status: status === s ? '' : s })}>
            <i className={`st-dot st-${s}`} aria-hidden /><span className="lbl">{STATUS_TEXT[s]}</span><span className="cnt">{statusCount[s]}</span>
          </button>
        ))}
      </div>

      <div className="lib-group">
        <div className="lib-group-head">
          分類
          {(data.collections.length > 0 || data.tags.length > 0) && (
            <button className="link-btn" aria-pressed={manage} onClick={() => setManage(!manage)}>{manage ? '完成' : '管理'}</button>
          )}
        </div>
        {data.collections.map((c) => (
          <div key={c.id} className="lib-opt-row">
            <button className="lib-opt" aria-pressed={col === c.id} onClick={() => set({ c: col === c.id ? '' : c.id })}>
              <Folder size={16} weight={col === c.id ? 'fill' : 'regular'} /><span className="lbl">{c.name}</span><span className="cnt">{c.count}</span>
            </button>
            {manage && (
              <span className="lib-tools">
                <button className="icon-btn" aria-label={`重新命名分類 ${c.name}`} onClick={() => renameCol(c.id, c.name)}><PencilSimple size={14} /></button>
                <button className="icon-btn danger" aria-label={`刪除分類 ${c.name}`} onClick={() => removeCol(c.id, c.name)}><Trash size={14} /></button>
              </span>
            )}
          </div>
        ))}
        {newCol === null ? (
          <button className="lib-opt lib-add" onClick={() => { setNewCol(''); setErr('') }}><Plus size={16} /><span className="lbl">新增分類</span></button>
        ) : (
          <form className="lib-new" onSubmit={(e) => { e.preventDefault(); if (newCol.trim()) createM.mutate(newCol.trim()) }}>
            <input className="input" autoFocus value={newCol} maxLength={40} placeholder="分類名稱" aria-label="新分類名稱"
              onChange={(e) => { setNewCol(e.target.value); setErr('') }}
              onKeyDown={(e) => { if (e.key === 'Escape') setNewCol(null) }} />
            <div className="lib-new-actions">
              <button className="btn btn-primary btn-sm" disabled={!newCol.trim() || createM.isPending}>建立</button>
              <button type="button" className="btn btn-quiet btn-sm" onClick={() => setNewCol(null)}>取消</button>
            </div>
          </form>
        )}
      </div>

      <div className="lib-group">
        <div className="lib-group-head">標籤</div>
        {data.tags.length === 0 && <p className="lib-hint">在論文頁的「我的筆記」加上標籤後，會出現在這裡。</p>}
        {data.tags.map((t) => (
          <div key={t.name} className="lib-opt-row">
            <button className="lib-opt" aria-pressed={tag === t.name} onClick={() => set({ tag: tag === t.name ? '' : t.name })}>
              <span className="hash" aria-hidden>#</span><span className="lbl">{t.name}</span><span className="cnt">{t.count}</span>
            </button>
            {manage && (
              <span className="lib-tools">
                <button className="icon-btn" aria-label={`重新命名標籤 ${t.name}`} onClick={() => renameT(t.name)}><PencilSimple size={14} /></button>
                <button className="icon-btn danger" aria-label={`刪除標籤 ${t.name}`} onClick={() => removeT(t.name)}><Trash size={14} /></button>
              </span>
            )}
          </div>
        ))}
      </div>
    </aside>
  )

  return (
    <div className="page">
      <PageHead title="共享收藏">共同整理收藏與筆記</PageHead>

      <PaperUrlImport />

      {err && <div className="form-err" role="alert" style={{ marginBottom: 16 }}>{err}</div>}
      {q.isLoading && <div className="panel" style={{ padding: 20 }}><TextSkeleton lines={8} /></div>}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}

      {data && total === 0 && (
        <Empty icon={<BookmarksSimple size={22} />} title="還沒有收藏任何論文"
          action={<Link className="btn btn-primary" to="/browse">去篩選瀏覽</Link>}>
          在搜尋結果、篩選瀏覽或論文頁按書籤圖示收藏，之後可以在論文頁寫筆記、加標籤和分類。
        </Empty>
      )}

      {data && total > 0 && (
        <div className="split">
          {side}
          <section className="lib-main" aria-label="收藏清單">
            <div className="toolbar">
              <div className="input-icon">
                <MagnifyingGlass size={16} />
                <input className="input" type="search" value={kw} placeholder="搜尋標題、筆記或標籤"
                  aria-label="搜尋收藏" onChange={(e) => set({ q: e.target.value })} />
              </div>
              <select className="input lib-sort" value={sort} aria-label="排序" onChange={(e) => set({ sort: e.target.value === 'updated' ? '' : e.target.value })}>
                {Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <button className="btn btn-ghost filter-toggle" aria-expanded={showSide} onClick={() => setShowSide(!showSide)}>
                <FunnelSimple size={16} />分類與標籤
              </button>
            </div>

            <div className="result-count lib-count">
              <span><b>{items.length}</b> 篇{filtered && ` / 共 ${total} 篇`}</span>
              {status && <span className="chip">{STATUS_TEXT[status]}<button aria-label="清除狀態篩選" onClick={() => set({ status: '' })}><X size={12} /></button></span>}
              {col && <span className="chip"><Folder size={13} />{colName.get(col) ?? '分類'}<button aria-label="清除分類篩選" onClick={() => set({ c: '' })}><X size={12} /></button></span>}
              {tag && <span className="chip">#{tag}<button aria-label="清除標籤篩選" onClick={() => set({ tag: '' })}><X size={12} /></button></span>}
            </div>

            {items.length === 0 ? (
              <Empty icon={<MagnifyingGlass size={22} />} title="沒有符合條件的收藏"
                action={<button className="btn btn-ghost" onClick={() => set({ c: '', tag: '', status: '', q: '' })}>清除所有條件</button>}>
                換個關鍵字或篩選條件看看。
              </Empty>
            ) : (
              <ul className="lib-list">
                {items.map((i) => {
                  const ex = excerpt(i.note)
                  return (
                    <li key={i.key} className="pcard lib-item">
                      <Link to={paperHref(i.conf, i.id)} className="pcard-title pcard-link">{i.title_zh || i.title}</Link>
                      {i.title_zh && <div className="pcard-en">{i.title}</div>}
                      <PaperLibraryActions paper={i} />
                      <div className="meta">
                        <span className="tag tag-venue">{i.venue}</span>
                        {i.category && <span className="tag tag-plain">{i.subcategory ? `${i.category} · ${i.subcategory}` : i.category}</span>}
                        <span className={`tag ${STATUS_CLS[i.status]}`}>{STATUS_TEXT[i.status]}</span>
                        {i.collections.map((c) => colName.has(c) && (
                          <span key={c} className="tag tag-plain"><Folder size={13} />{colName.get(c)}</span>
                        ))}
                        {i.missing && <span className="tag tag-bad">已不在論文庫</span>}
                        <span className="lib-date">{fmtDate(i.updated)} 更新</span>
                      </div>
                      {ex
                        ? <p className="pcard-body lib-note">{ex}</p>
                        : <p className="pcard-body dim lib-note">尚未寫筆記</p>}
                      {i.tags.length > 0 && (
                        <div className="lib-tags">
                          {i.tags.map((t) => (
                            <button key={t} aria-pressed={tag === t} onClick={() => set({ tag: tag === t ? '' : t })}>#{t}</button>
                          ))}
                        </div>
                      )}
                    </li>
                  )
                })}
              </ul>
            )}
          </section>
        </div>
      )}
    </div>
  )
}
