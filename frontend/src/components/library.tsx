import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { BookmarkSimple, Check, NotePencil, Plus, X } from '@phosphor-icons/react'
import {
  createCollection, getLibrary, removeLibraryItem, saveLibraryItem,
} from '../api/client'
import MarkdownMath from './MarkdownMath'
import type { LibraryItem, LibraryPatch, LibraryResponse, ReadStatus } from '../types'

export const STATUS_TEXT: Record<ReadStatus, string> = { todo: '待讀', reading: '閱讀中', done: '已讀' }
export const STATUS_CLS: Record<ReadStatus, string> = { todo: '', reading: 'tag-acc', done: 'tag-ok' }
const KEY = ['library']

export interface PaperRef {
  conf: string; id: string | number; title: string; venue: string
  type?: string; topic?: string; insight?: string; llm_related?: string
}
export const keyOf = (p: { conf: string; id: string | number }) => `${p.conf}:${p.id}`

export function useLibrary(live = false) {
  return useQuery({ queryKey: KEY, queryFn: getLibrary, staleTime: live ? 0 : 60_000, refetchInterval: live ? 30_000 : false })
}

export function useLibraryItem(p: { conf: string; id: string | number } | null) {
  const q = useLibrary()
  return useMemo(() => (p ? q.data?.items.find((i) => i.key === keyOf(p)) : undefined), [q.data, p])
}

function updateEntry(old: LibraryResponse | undefined, key: string,
  item: LibraryItem | undefined, read: boolean): LibraryResponse | undefined {
  if (!old) return old
  const items = old.items.filter((i) => i.key !== key)
  const readKeys = old.read_keys.filter((k) => k !== key)
  return { ...old, items: item ? [item, ...items] : items, read_keys: read ? [...readKeys, key] : readKeys }
}

function restoreEntry(old: LibraryResponse | undefined, key: string, prev: LibraryResponse | undefined) {
  return updateEntry(old, key, prev?.items.find((i) => i.key === key), prev?.read_keys.includes(key) ?? false)
}

/** 收藏或更新一筆。先樂觀更新畫面，失敗時還原。 */
export function useSaveItem() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ paper, patch, readOnly }: { paper: PaperRef; patch: LibraryPatch; readOnly?: boolean }) =>
      saveLibraryItem(paper.conf, paper.id, patch, readOnly),
    onMutate: async ({ paper, patch, readOnly }) => {
      await qc.cancelQueries({ queryKey: KEY })
      const prev = qc.getQueryData<LibraryResponse>(KEY)
      const cur = prev?.items.find((i) => i.key === keyOf(paper))
      const t = new Date().toISOString()
      const next: LibraryItem = {
        key: keyOf(paper), conf: paper.conf, id: String(paper.id), title: paper.title, venue: paper.venue,
        type: paper.type ?? '', topic: paper.topic ?? '', insight: paper.insight ?? '',
        llm_related: paper.llm_related ?? '', has_note: false, missing: false,
        status: 'done', tags: [], collections: [], note: '', created: t,
        ...cur, ...patch, saved: !readOnly || !!cur, updated: t,
      }
      qc.setQueryData(KEY, updateEntry(prev, next.key, next.saved ? next : undefined, !next.saved && next.status === 'done'))
      return { prev }
    },
    onError: (_e, { paper }, ctx) => {
      if (ctx?.prev) qc.setQueryData<LibraryResponse>(KEY, (old) => restoreEntry(old, keyOf(paper), ctx.prev))
    },
    onSuccess: (item) => qc.setQueryData<LibraryResponse>(KEY, (old) =>
      updateEntry(old, item.key, item.saved ? item : undefined, !item.saved && item.status === 'done')),
    // 標籤與分類的計數由後端重算
    onSettled: () => qc.invalidateQueries({ queryKey: KEY }),
  })
}

export function useRemoveItem() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (p: { conf: string; id: string | number }) => removeLibraryItem(p.conf, p.id),
    onMutate: async (p) => {
      await qc.cancelQueries({ queryKey: KEY })
      const prev = qc.getQueryData<LibraryResponse>(KEY)
      const key = keyOf(p)
      const read = prev?.items.find((i) => i.key === key)?.status === 'done' || prev?.read_keys.includes(key) === true
      if (prev) qc.setQueryData(KEY, updateEntry(prev, key, undefined, read))
      return { prev }
    },
    onError: (_e, paper, ctx) => {
      if (ctx?.prev) qc.setQueryData<LibraryResponse>(KEY, (old) => restoreEntry(old, keyOf(paper), ctx.prev))
    },
    onSettled: () => qc.invalidateQueries({ queryKey: KEY }),
  })
}

export const confirmRemove = (item?: LibraryItem) =>
  !item || (!item.note.trim() && !item.tags.length && !item.collections.length) ||
  window.confirm('取消收藏會一併刪除這篇的筆記、標籤與分類，確定嗎？')

export function PaperLibraryActions({ paper, variant = 'icon', action = 'all' }: {
  paper: PaperRef; variant?: 'icon' | 'btn'; action?: 'all' | 'save' | 'read'
}) {
  const library = useLibrary()
  const save = useSaveItem()
  const remove = useRemoveItem()
  const key = keyOf(paper)
  const item = library.data?.items.find((i) => i.key === key)
  const saved = !!item
  const read = item?.status === 'done' || library.data?.read_keys.includes(key) === true
  const pending = save.isPending || remove.isPending || library.isPending
  const toggleSave = () => {
    if (saved) {
      if (confirmRemove(item)) remove.mutate(paper)
    } else {
      save.mutate({ paper, patch: { status: 'done' } })
    }
  }
  const iconOnly = variant === 'icon'
  const buttonClass = iconOnly ? 'icon-btn' : 'btn btn-sm btn-ghost'
  const readLabel = read ? '已讀' : '標示為已讀'
  const saveLabel = saved ? '取消收藏' : '收藏'
  return (
    <div className={`paper-library-actions ${iconOnly ? 'pcard-actions' : ''}`}>
      {action !== 'save' && <button type="button" className={`${buttonClass} ${read ? 'marked-read' : ''}`}
        aria-label={readLabel} title={readLabel} disabled={pending || read}
        onClick={() => save.mutate({ paper, patch: { status: 'done' }, readOnly: true })}>
        <Check size={iconOnly ? 18 : 16} weight={read ? 'bold' : 'regular'} aria-hidden="true" />
        {!iconOnly && readLabel}
      </button>}
      {action !== 'read' && <button type="button" className={`${buttonClass} save-btn ${saved ? 'saved' : ''}`}
        aria-label={saveLabel} title={saveLabel} aria-pressed={saved} disabled={pending} onClick={toggleSave}>
        <BookmarkSimple size={iconOnly ? 18 : 16} weight={saved ? 'fill' : 'regular'} aria-hidden="true" />
        {!iconOnly && (saved ? '已收藏' : '收藏')}
      </button>}
      {(save.isError || remove.isError) && <span className="paper-library-error" role="alert">操作失敗，請重試。</span>}
    </div>
  )
}

/** 標籤輸入：Enter 或逗號新增，空白時 Backspace 刪最後一個。 */
export function TagInput({ value, onChange, suggestions, id }: {
  value: string[]; onChange: (v: string[]) => void; suggestions: string[]; id?: string
}) {
  const [text, setText] = useState('')
  const add = (raw: string) => {
    const t = raw.trim().replace(/^#/, '').trim()
    setText('')
    if (!t || value.some((v) => v.toLowerCase() === t.toLowerCase())) return
    onChange([...value, t])
  }
  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.nativeEvent.isComposing) return
    if (e.key === 'Enter' || e.key === ',' || e.key === '，') { e.preventDefault(); add(text) }
    else if (e.key === 'Backspace' && !text && value.length) onChange(value.slice(0, -1))
  }
  const listId = `${id ?? 'tags'}-list`
  const rest = suggestions.filter((s) => !value.some((v) => v.toLowerCase() === s.toLowerCase()))
  return (
    <div className="tag-input">
      {value.map((t) => (
        <span key={t} className="chip">
          #{t}
          <button type="button" aria-label={`移除標籤 ${t}`} onClick={() => onChange(value.filter((v) => v !== t))}><X size={12} /></button>
        </span>
      ))}
      <input id={id} value={text} list={listId} onChange={(e) => setText(e.target.value)} onKeyDown={onKey}
        onBlur={() => text.trim() && add(text)} placeholder={value.length ? '' : '輸入標籤後按 Enter'}
        aria-label="新增標籤" maxLength={32} />
      <datalist id={listId}>{rest.map((s) => <option key={s} value={s} />)}</datalist>
    </div>
  )
}

type SaveState = 'idle' | 'saving' | 'saved' | 'error'

/** 論文頁的「我的筆記」面板（以右側抽屜呈現）。 */
export function NotePanel({ paper, item, onClose }: { paper: PaperRef; item: LibraryItem; onClose?: () => void }) {
  const lib = useLibrary()
  const qc = useQueryClient()
  const save = useSaveItem()
  const [draft, setDraft] = useState(item.note)
  const [mode, setMode] = useState<'edit' | 'preview'>(item.note ? 'preview' : 'edit')
  const [state, setState] = useState<SaveState>('idle')
  const [newCol, setNewCol] = useState<string | null>(null)
  const [colErr, setColErr] = useState('')
  const lastSaved = useRef(item.note)
  const pending = useRef<string | null>(null)

  const patch = (p: LibraryPatch) => {
    setState('saving')
    save.mutate({ paper, patch: p }, {
      onSuccess: () => setState('saved'),
      onError: () => setState('error'),
    })
  }

  const flush = () => {
    if (pending.current === null) return
    const note = pending.current
    pending.current = null
    lastSaved.current = note
    patch({ note })
  }

  // 筆記自動儲存：停止輸入 0.8 秒後送出
  useEffect(() => {
    if (draft === lastSaved.current) return
    pending.current = draft
    setState('saving')
    const t = window.setTimeout(flush, 800)
    return () => window.clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft])
  // 離開頁面前把還沒送出的內容存掉
  useEffect(() => () => flush(), []) // eslint-disable-line react-hooks/exhaustive-deps

  const handleClose = () => {
    flush()
    onClose?.()
  }

  useEffect(() => {
    if (!onClose) return
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') handleClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [onClose])

  const textRef = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    const el = textRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.max(160, el.scrollHeight + 2)}px`
  }, [draft, mode])

  const createCol = useMutation({
    mutationFn: createCollection,
    onSuccess: (c) => {
      setNewCol(null); setColErr('')
      qc.invalidateQueries({ queryKey: KEY })
      patch({ collections: [...item.collections, c.id] })
    },
    onError: (e: unknown) => {
      const d = (e as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail
      setColErr(typeof d === 'string' ? d : '建立失敗，請再試一次。')
    },
  })

  const cols = lib.data?.collections ?? []
  const tagNames = (lib.data?.tags ?? []).map((t) => t.name)
  const toggleCol = (id: string) =>
    patch({ collections: item.collections.includes(id) ? item.collections.filter((c) => c !== id) : [...item.collections, id] })

  const body = (
    <section className={`panel mynote${onClose ? ' mynote-in-drawer' : ''}`} aria-labelledby="mynote-h">
      <div className="mynote-head">
        <h2 id="mynote-h"><NotePencil size={16} />我的筆記</h2>
        <div className="mynote-head-actions">
          <span className={`save-state ${state}`} role="status">
            {state === 'saving' && '儲存中…'}
            {state === 'saved' && <><Check size={13} weight="bold" />已儲存</>}
            {state === 'error' && <>儲存失敗<button type="button" className="link-btn" onClick={() => patch({ note: draft })}>重試</button></>}
          </span>
          {onClose && (
            <button type="button" className="icon-btn" aria-label="關閉我的筆記" onClick={handleClose}>
              <X size={16} />
            </button>
          )}
        </div>
      </div>

      <div className="mynote-row">
        <span className="mynote-label" id="st-l">閱讀狀態</span>
        <div className="seg" role="group" aria-labelledby="st-l">
          {(Object.keys(STATUS_TEXT) as ReadStatus[]).map((s) => (
            <button key={s} type="button" aria-pressed={item.status === s} onClick={() => patch({ status: s })}>{STATUS_TEXT[s]}</button>
          ))}
        </div>
      </div>

      <div className="mynote-row">
        <span className="mynote-label" id="col-l">分類</span>
        <div className="col-chips" role="group" aria-labelledby="col-l">
          {cols.map((c) => (
            <button key={c.id} type="button" className="col-chip" aria-pressed={item.collections.includes(c.id)} onClick={() => toggleCol(c.id)}>
              {item.collections.includes(c.id) && <Check size={12} weight="bold" />}{c.name}
            </button>
          ))}
          {newCol === null ? (
            <button type="button" className="col-chip col-add" onClick={() => setNewCol('')}><Plus size={12} weight="bold" />新增分類</button>
          ) : (
            <form className="col-new" onSubmit={(e) => { e.preventDefault(); if (newCol.trim()) createCol.mutate(newCol.trim()) }}>
              <input className="input" autoFocus value={newCol} maxLength={40} placeholder="分類名稱"
                aria-label="新分類名稱" aria-invalid={!!colErr}
                onChange={(e) => { setNewCol(e.target.value); setColErr('') }}
                onKeyDown={(e) => { if (e.key === 'Escape') { setNewCol(null); setColErr('') } }} />
              <button className="btn btn-primary btn-sm" disabled={!newCol.trim() || createCol.isPending}>建立</button>
              <button type="button" className="btn btn-quiet btn-sm" onClick={() => { setNewCol(null); setColErr('') }}>取消</button>
              {colErr && <span className="field-err" role="alert">{colErr}</span>}
            </form>
          )}
        </div>
      </div>

      <div className="mynote-row">
        <label className="mynote-label" htmlFor="tag-in">標籤</label>
        <TagInput id="tag-in" value={item.tags} suggestions={tagNames} onChange={(tags) => patch({ tags })} />
      </div>

      <div className="mynote-editor">
        <div className="mynote-tabs">
          <div className="seg" role="group" aria-label="筆記模式">
            <button type="button" aria-pressed={mode === 'edit'} onClick={() => setMode('edit')}>編輯</button>
            <button type="button" aria-pressed={mode === 'preview'} onClick={() => { flush(); setMode('preview') }}>預覽</button>
          </div>
          <span className="helper">支援 Markdown 與 $LaTeX$ 數學式，自動儲存。</span>
        </div>
        {mode === 'edit' ? (
          <textarea ref={textRef} className="input textarea mynote-text" value={draft}
            onChange={(e) => setDraft(e.target.value)} onBlur={flush} aria-label="筆記內容"
            placeholder={'記下這篇的重點、想法或待辦，例如：\n- 方法：…\n- 可以用在：…'} />
        ) : draft.trim() ? (
          <div className="mynote-preview" onDoubleClick={() => setMode('edit')}><MarkdownMath src={draft} safe /></div>
        ) : (
          <button type="button" className="mynote-empty" onClick={() => setMode('edit')}>還沒有筆記，點這裡開始寫。</button>
        )}
      </div>
    </section>
  )

  if (!onClose) return body
  return (
    <div className="mynote-backdrop" onClick={handleClose}>
      <aside className="mynote-drawer" role="dialog" aria-modal="true" aria-labelledby="mynote-h" onClick={(e) => e.stopPropagation()}>
        {body}
      </aside>
    </div>
  )
}
