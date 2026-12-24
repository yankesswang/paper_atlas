import { useCallback, useMemo, useState } from 'react'
import { Link, Navigate, useSearchParams } from 'react-router-dom'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  BookmarksSimple, Folder, FunnelSimple, MagnifyingGlass, PencilSimple, Plus, Trash, X,
} from '@phosphor-icons/react'
import MarkdownMath from '../components/MarkdownMath'
import './DigestReader.css'
import ObsidianNote from "../components/ObsidianNote"
import NoteSections, { noteChapters } from '../components/NoteSections'
import { api, createCollection, deleteCollection, deleteTag, renameCollection, renameTag } from '../api/client'
import { paperHref } from '../components/PaperCard'
import NoteUrlImport from '../components/NoteUrlImport'
import PaperUrlImport from '../components/PaperUrlImport'
import { Empty, ErrorState, PageHead, TextSkeleton } from '../components/ui'
import { NotePanel, PaperLibraryActions, STATUS_CLS, STATUS_TEXT, useLibrary } from '../components/library'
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

function DigestReader({ item, back }: { item: LibraryItem; back: string }) {
  const [original, setOriginal] = useState(false)
  const [editing, setEditing] = useState(false)
  const note = useQuery({
    queryKey: ['digest-note', item.key],
    queryFn: async () => (await api.get<{ body: string; url: string; original: string; day: string; figures: { src: string; caption: string }[] }>('/api/library/digest', { params: { key: item.key } })).data,
  })
  const data = note.data
  const url = data?.url || ''
  const source = encodeURIComponent(url)
  const day = data?.day
  const catalog = item.digest_kind === '模型' && item.conf === 'ai-digest'
  const digestLink = day ? `/digest?day=${day}&story=${source}`
    : catalog ? '/news?view=models&model=' + encodeURIComponent(url.split('/').pop() || '')
    : '/news?view=notes&source=' + source
  const imageMd = useCallback((md: string) => md.replace(/!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]/g, (_, ref: string) => {
    const name = ref.split('#')[0].trim().split('/').pop() || ''
    const label = /\.pdf$/i.test(name) ? '[PDF 附件]' : '![筆記圖片]'
    return `${label}(/api/library/digest/image?key=${encodeURIComponent(item.key)}&name=${encodeURIComponent(name)})`
  }), [item.key])
  const chapters = useMemo(() => data ? noteChapters(data.body) : null, [data])
  const sectioned = !!chapters && !original
  const body = imageMd(data?.body ?? '')
    .replace(/^(---\r?\n[\s\S]*?\r?\n---\s*)# [^\n]+\n/, '$1')
  const raw = data?.original.replace(/^---\r?\n[\s\S]*?\r?\n---\s*/, '')
    .replace(/!\[[^\]]*\]\([^)\n]*\)/g, '').replace(/<\/?(?:div|picture|source|img|center|p|a)\b[^>]*>/gi, '') || ''
  return (
    <div className={`page digest-reader${sectioned ? ' is-sectioned' : ''}`}>
      <Link className="link-btn" to={back}>← {item.digest_kind === '論文' ? '共享收藏' : '筆記專區'}</Link>
      <PageHead title={item.title_zh || item.title}>{item.digest_kind} · {url.split('/')[2]}</PageHead>
      <div className="digest-tools">
        {data?.original && <div className="seg" role="group" aria-label="閱讀內容">
          <button aria-pressed={!original} onClick={() => setOriginal(false)}>生成筆記</button>
          <button aria-pressed={original} onClick={() => setOriginal(true)}>{item.digest_kind === 'GitHub' ? 'README 原文' : '原文'}</button>
        </div>}
        {url && <a className="link-btn" target="_blank" rel="noreferrer" href={url}>開啟原網站</a>}
        {url && isNote(item) && <Link className="link-btn digest-return" to={digestLink}>{day ? 'AI Digest · ' + day : catalog ? 'Digest 模型庫' : 'Digest 筆記庫'}</Link>}
        {item.conf !== 'ai-digest' && <Link className="link-btn" to={paperHref(item.conf, item.id)}>Atlas 原收錄頁</Link>}
        <button className="btn btn-ghost" onClick={() => setEditing(true)}>我的筆記與分類</button>
      </div>
      {editing && <NotePanel paper={item} item={item} onClose={() => setEditing(false)} />}
      {note.isLoading && <TextSkeleton lines={8} />}
      {note.error && <ErrorState error={note.error} onRetry={() => note.refetch()} />}
      {chapters && sectioned && <NoteSections chapters={chapters} imageMd={imageMd} />}
      {data && !sectioned && <article className="panel" key={String(original)}>
        {data.figures.length > 0 && <div className="digest-gallery">
        {data.figures.map((fig, index) => (
          <figure key={fig.src}>
            <MarkdownMath src={`![原文圖片 ${index + 1}](${fig.src})`} />
            {fig.caption && <figcaption>{fig.caption}</figcaption>}
          </figure>
        ))}
        </div>}
        {original ? <MarkdownMath src={raw} safe /> : <ObsidianNote src={body} meta={false} />}
      </article>}
    </div>
  )
}

const isNote = (item: LibraryItem) => !!item.digest_kind && item.digest_kind !== '論文'

export default function LibraryPage({ notes = false }: { notes?: boolean }) {
  const [sp, setSp] = useSearchParams()
  const q = useLibrary(true)
  const digest = !notes && sp.get('digest') === '1'
  const kind = notes ? sp.get('kind') ?? '' : ''
  const source = sp.get('source')
  const entry = sp.get('entry') || (source && q.data?.items.find(i => i.digest_url === source)?.key)
  const readerLink = (key: string) => {
    const params = new URLSearchParams(sp)
    params.delete('source')
    if (key) params.set('entry', key)
    else params.delete('entry')
    return (notes ? '/notes' : '/library') + (params.size ? '?' + params.toString() : '')
  }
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

  // Keep the shared query cache intact for the editor and paper pages.
  const data = useMemo(() => {
    if (!q.data) return undefined
    const items = q.data.items.filter(i => isNote(i) === notes)
    const collections = q.data.collections.map(c => ({
      ...c, count: items.filter(i => i.collections.includes(c.id)).length,
    }))
    const tags = q.data.tags.map(t => ({
      ...t, count: items.filter(i => i.tags.includes(t.name)).length,
    })).filter(t => t.count)
    return { ...q.data, items, collections, tags }
  }, [q.data, notes])
  const colName = useMemo(() => new Map((data?.collections ?? []).map((c) => [c.id, c.name])), [data])
  const statusCount = useMemo(() => {
    const n: Record<ReadStatus, number> = { todo: 0, reading: 0, done: 0 }
    for (const i of data?.items ?? []) n[i.status] += 1
    return n
  }, [data])

  const items = useMemo(() => {
    const k = kw.trim().toLowerCase()
    const list = (data?.items ?? []).filter((i) =>
      (!digest || i.digest_kind) &&
      (!kind || i.digest_kind === kind) &&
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
  }, [data, col, tag, status, kw, sort, digest, kind])

  const filtered = !!(col || tag || status || kw || digest || kind)
  const total = data?.items.length ?? 0

  const renameCol = (id: string, name: string) => {
    const v = window.prompt('分類的新名稱', name)?.trim()
    if (v && v !== name) renameColM.mutate({ id, name: v })
  }
  const removeCol = (id: string, name: string) => {
    if (window.confirm(`刪除分類「${name}」？裡面的項目仍會留在收藏中。`)) {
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
      <button className="lib-opt lib-all" aria-pressed={!col && !tag && !status && !digest && !kind} onClick={() => set({ kind: '', digest: '', c: '', tag: '', status: '' })}>
        <BookmarksSimple size={16} /><span className="lbl">{notes ? '全部筆記' : '全部收藏'}</span><span className="cnt">{total}</span>
      </button>

      {notes ? (
        <div className="lib-group">
          <div className="lib-group-head">筆記類型</div>
          {['文章', 'GitHub', '模型'].map(name => (
            <button key={name} className="lib-opt" aria-pressed={kind === name} onClick={() => set({ kind: kind === name ? '' : name })}>
              <span className="lbl">{name}</span><span className="cnt">{data.items.filter(i => i.digest_kind === name).length}</span>
            </button>
          ))}
        </div>
      ) : <button className="lib-opt" aria-pressed={digest} onClick={() => set({ digest: digest ? '' : '1' })}>
        <span className="lbl">AI Digest 論文</span><span className="cnt">{data.items.filter(i => i.digest_kind).length}</span>
      </button>}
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
        {data.tags.length === 0 && <p className="lib-hint">在「我的筆記」加上標籤後，會出現在這裡。</p>}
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

  const selected = data?.items.find(i => i.digest_note && i.key === entry)
  if (entry && q.data?.items.some(i => i.key === entry && isNote(i) !== notes)) {
    return <Navigate replace to={(notes ? '/library' : '/notes') + '?entry=' + encodeURIComponent(entry)} />
  }
  if (selected) return <DigestReader key={selected.key} item={selected} back={readerLink('')} />

  return (
    <div className="page">
      {notes ? (
        <>
          <PageHead title="筆記專區" />
          <NoteUrlImport />
        </>
      ) : (
        <>
          <PageHead title="共享收藏">共同整理論文與閱讀筆記</PageHead>
          <PaperUrlImport />
        </>
      )}

      {source && data && !entry && <p role="status">尚未同步這篇筆記，清單會自動更新。<button className="link-btn" onClick={() => q.refetch()}>立即更新</button></p>}
      {err && <div className="form-err" role="alert" style={{ marginBottom: 16 }}>{err}</div>}
      {q.isLoading && <div className="panel" style={{ padding: 20 }}><TextSkeleton lines={8} /></div>}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}

      {data && total === 0 && notes && (
        <Empty icon={<BookmarksSimple size={22} />} title="尚無筆記">從 AI Digest 生成的文章、GitHub 和模型筆記會出現在這裡。</Empty>
      )}
      {data && total === 0 && !notes && (
        <Empty icon={<BookmarksSimple size={22} />} title="還沒有收藏任何論文"
          action={<Link className="btn btn-primary" to="/browse">去篩選瀏覽</Link>}>
          在搜尋結果、篩選瀏覽或論文頁按書籤圖示收藏，之後可以在論文頁寫筆記、加標籤和分類。
        </Empty>
      )}

      {data && total > 0 && (
        <div className="split">
          <button className="btn btn-ghost filter-toggle" aria-expanded={showSide} onClick={() => setShowSide(!showSide)}>
            <FunnelSimple size={16} />分類與標籤
          </button>
          {side}
          <section className="lib-main" aria-label="收藏清單">
            <div className="toolbar">
              <div className="input-icon">
                <MagnifyingGlass size={16} />
                <input className="input" type="search" value={kw} placeholder="搜尋標題、筆記或標籤"
                  aria-label={notes ? '搜尋筆記' : '搜尋收藏'} onChange={(e) => set({ q: e.target.value })} />
              </div>
              <select className="input lib-sort" value={sort} aria-label="排序" onChange={(e) => set({ sort: e.target.value === 'updated' ? '' : e.target.value })}>
                {Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>

            </div>

            <div className="result-count lib-count">
              <span><b>{items.length}</b> 篇{filtered && ` / 共 ${total} 篇`}</span>
              {kind && <span className="chip">{kind}<button aria-label="清除類型篩選" onClick={() => set({ kind: '' })}><X size={12} /></button></span>}
              {status && <span className="chip">{STATUS_TEXT[status]}<button aria-label="清除狀態篩選" onClick={() => set({ status: '' })}><X size={12} /></button></span>}
              {col && <span className="chip"><Folder size={13} />{colName.get(col) ?? '分類'}<button aria-label="清除分類篩選" onClick={() => set({ c: '' })}><X size={12} /></button></span>}
              {tag && <span className="chip">#{tag}<button aria-label="清除標籤篩選" onClick={() => set({ tag: '' })}><X size={12} /></button></span>}
            </div>

            {items.length === 0 ? (
              <Empty icon={<MagnifyingGlass size={22} />} title={notes ? '沒有符合條件的筆記' : '沒有符合條件的收藏'}
                action={<button className="btn btn-ghost" onClick={() => set({ kind: '', digest: '', c: '', tag: '', status: '', q: '' })}>清除所有條件</button>}>
                換個關鍵字或篩選條件看看。
              </Empty>
            ) : (
              <ul className="lib-list">
                {items.map((i) => {
                  const ex = excerpt(i.note)
                  return (
                    <li key={i.key} className="pcard lib-item">
                      {notes && i.digest_cover && <img className="digest-cover" alt="" loading="lazy" src={i.digest_cover} onError={e => { e.currentTarget.hidden = true }} />}
                      <Link to={i.digest_note ? readerLink(i.key) : paperHref(i.conf, i.id)} className="pcard-title pcard-link">{i.title_zh || i.title}</Link>
                      {i.title_zh && <div className="pcard-en">{i.title}</div>}
                      <PaperLibraryActions paper={i} />
                      <div className="meta">
                        <span className="tag tag-venue">{notes ? i.digest_kind : i.venue}</span>
                        {!notes && i.digest_kind && i.conf !== 'ai-digest' && <span className="tag tag-plain">AI Digest · {i.digest_kind}</span>}
                        {!notes && i.category && <span className="tag tag-plain">{i.subcategory ? `${i.category} · ${i.subcategory}` : i.category}</span>}
                        <span className={`tag ${STATUS_CLS[i.status]}`}>{STATUS_TEXT[i.status]}</span>
                        {i.collections.map((c) => colName.has(c) && (
                          <span key={c} className="tag tag-plain"><Folder size={13} />{colName.get(c)}</span>
                        ))}
                        {i.missing && <span className="tag tag-bad">已不在論文庫</span>}
                        <span className="lib-date">{fmtDate(i.updated)} 更新</span>
                      </div>
                      {ex
                        ? <p className="pcard-body lib-note">{ex}</p>
                        : <p className="pcard-body dim lib-note">{i.digest_note ? (i.digest_url?.split('/')[2] || '閱讀生成筆記') : '尚未寫筆記'}</p>}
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
