import { useEffect, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from 'react'
import { createPortal } from 'react-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowRight, ArrowUp, ArrowsIn, ArrowsOut, CaretDown, ChatCircleText, Check, ClockCounterClockwise, NotePencil, Plus, Quotes, Sparkle, Stop, X,
} from '@phosphor-icons/react'
import { askStream, getAskModels, type ChatTurn } from '../api/client'
import { getChatKey, listChats, randomId, readChat, type Turn } from '../api/conversations'
import NoteAnswer from './NoteAnswer'
import './NoteChat.css'

type PanelSize = { width: number; height: number }
type ResizeEdge = 'width' | 'height' | 'both'
const SIZE_KEY = 'paperatlas_note_chat_size_v1'
function readPanelSize(): PanelSize | null {
  try {
    const size = JSON.parse(localStorage.getItem(SIZE_KEY) || 'null')
    return size && Number.isFinite(size.width) && Number.isFinite(size.height)
      && size.width > 0 && size.height > 0 ? { width: size.width, height: size.height } : null
  } catch { return null }
}
function constrainSize(size: PanelSize): PanelSize {
  const maxWidth = Math.max(1, window.innerWidth - 40)
  const maxHeight = Math.max(1, window.innerHeight - 40)
  return {
    width: Math.round(Math.min(maxWidth, Math.max(Math.min(400, maxWidth), size.width))),
    height: Math.round(Math.min(maxHeight, Math.max(Math.min(360, maxHeight), size.height))),
  }
}
function rememberSize(size: PanelSize) {
  try { localStorage.setItem(SIZE_KEY, JSON.stringify(size)) } catch { /* Resizing still works without browser storage. */ }
}

export default function NoteChat({ conf, id, title, onEdit, onRevise }: {
  conf: string; id: string; title: string; onEdit: (append: string) => void;
  onRevise: (instruction: string, model: string) => void
}) {
  const queryClient = useQueryClient()
  const [key] = useState(getChatKey)
  const openKey = 'paperatlas_note_chat_open:' + JSON.stringify([key, conf, id])
  const [open, setOpen] = useState(() => {
    try { return sessionStorage.getItem(openKey) === '1' } catch { return false }
  })
  const lastChatKey = 'paperatlas_note_chat:' + JSON.stringify([conf, id])
  const [chat, setChat] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [draft, setDraft] = useState('')
  const [quote, setQuote] = useState('')
  const [loading, setLoading] = useState(false)
  const [initialized, setInitialized] = useState(false)
  const [error, setError] = useState('')
  const [menu, setMenu] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [size, setSize] = useState(readPanelSize)
  const [resizing, setResizing] = useState(false)
  const resize = useRef<{
    pointer: number; x: number; y: number; start: PanelSize; current: PanelSize; edge: ResizeEdge
  } | null>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const [model, setModel] = useState(() => localStorage.getItem('paperatlas_ask_model') || '')
  const input = useRef<HTMLTextAreaElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const controller = useRef<AbortController | null>(null)
  const streaming = turns.some(t => t.streaming)
  const busy = streaming || loading
  const models = useQuery({ queryKey: ['ask-models'], queryFn: getAskModels, enabled: open, staleTime: 300000 })
  const selected = models.data?.models.some(m => m.id === model) ? model : ''
  const history = useQuery({
    queryKey: ['note-chats', key, conf, id], enabled: false,
    queryFn: async () => (await listChats(key)).chats.filter(c => c.note?.conf === conf && String(c.note.id) === id),
  })

  useEffect(() => () => controller.current?.abort(), [])
  useEffect(() => {
    if (!open || !expanded) return
    const previous = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { document.body.style.overflow = previous }
  }, [open, expanded])
  useEffect(() => {
    try { sessionStorage.setItem(openKey, open ? '1' : '0') } catch { /* History is still stored on the server. */ }
  }, [openKey, open])
  // Returning to this paper restores the previously expanded conversation.
  useEffect(() => {
    if (open && !initialized) void restore()
    // Restore only when opening; a failed read must wait for an explicit retry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])
  useEffect(() => {
    if (!open) return
    const collapseOnPaper = (event: PointerEvent) => {
      const target = event.target
      if (!(target instanceof Element) || target.closest('.note-chat, .note-chat-launch')) return
      if (!target.closest('.paper-main')) return
      setMenu(false)
      setOpen(false)
    }
    document.addEventListener('pointerdown', collapseOnPaper)
    return () => document.removeEventListener('pointerdown', collapseOnPaper)
  }, [open])
  useEffect(() => {
    if (!menu) return
    const close = (e: PointerEvent) => { if (!menuRef.current?.contains(e.target as Node)) setMenu(false) }
    document.addEventListener('pointerdown', close)
    return () => document.removeEventListener('pointerdown', close)
  }, [menu])
  useEffect(() => {
    if (open && initialized && !busy) input.current?.focus({ preventScroll: true })
  }, [open, initialized, busy])
  useEffect(() => {
    const el = log.current
    if (el && (!streaming || el.scrollHeight - el.clientHeight - el.scrollTop < 140)) el.scrollTop = el.scrollHeight
  }, [turns, open, streaming])

  function startResize(e: ReactPointerEvent<HTMLElement>, edge: ResizeEdge) {
    if (e.button !== 0 || expanded) return
    const panel = e.currentTarget.closest('.note-chat')!.getBoundingClientRect()
    const current = { width: panel.width, height: panel.height }
    resize.current = { pointer: e.pointerId, x: e.clientX, y: e.clientY, start: current, current, edge }
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    setMenu(false)
    setResizing(true)
  }
  function moveResize(e: ReactPointerEvent<HTMLElement>) {
    const drag = resize.current
    if (!drag || drag.pointer !== e.pointerId) return
    drag.current = constrainSize({
      width: drag.start.width + (drag.edge === 'height' ? 0 : drag.x - e.clientX),
      height: drag.start.height + (drag.edge === 'width' ? 0 : drag.y - e.clientY),
    })
    setSize(drag.current)
  }
  function endResize(e: ReactPointerEvent<HTMLElement>) {
    if (!resize.current || resize.current.pointer !== e.pointerId) return
    rememberSize(resize.current.current)
    resize.current = null
    setResizing(false)
  }
  const resizeEvents = { onPointerMove: moveResize, onPointerUp: endResize, onPointerCancel: endResize, onLostPointerCapture: endResize }

  function captureSelection() {
    const sel = window.getSelection()
    const section = document.querySelector('.paper-note-content')
    if (sel && section?.contains(sel.anchorNode) && section.contains(sel.focusNode) && !sel.isCollapsed) {
      setQuote(sel.toString().trim().slice(0, 2000))
    }
  }

  // Only a pointer is stored locally. Resolve it within this owner's paper history.
  function remember(thread: string) {
    try { localStorage.setItem(lastChatKey, thread) } catch { /* MongoDB remains authoritative */ }
  }

  async function restore(next?: string) {
    if (busy) return
    setLoading(true)
    setError('')
    try {
      let target = next
      if (target === undefined) {
        const result = await history.refetch({ throwOnError: true })
        const chats = result.data ?? []
        const last = localStorage.getItem(lastChatKey)
        target = chats.find(c => c.id === last)?.id ?? chats[0]?.id ?? ''
      }
      const saved = target ? await readChat(key, target) : []
      setChat(target)
      setTurns(saved)
      setInitialized(true)
      if (target) remember(target)
      // Opening from highlighted text must keep the quote for the next question.
      if (next !== undefined) {
        setDraft('')
        setQuote('')
      }
    } catch { setError('本篇對話讀取失敗，請重新載入。') }
    finally { setLoading(false) }
  }

  function openPanel() {
    captureSelection()
    setOpen(true)
    if (initialized) void history.refetch()
  }

  async function send() {
    if (!draft.trim() || busy) return
    const query = quote ? '「' + quote + '」\n\n' + draft.trim() : draft.trim()
    const base = turns.filter(t => !t.error && !t.status && !t.streaming)
    const context: ChatTurn[] = base.slice(-3).flatMap(t => [
      { role: 'user' as const, content: t.query },
      { role: 'assistant' as const, content: t.answer.slice(0, 1500) },
    ])
    const thread = chat || randomId()
    const tid = randomId()
    const ctrl = new AbortController()
    controller.current = ctrl
    setChat(thread)
    setError('')
    setDraft('')
    setQuote('')
    setTurns([...base, { id: tid, query, answer: '', sources: [], streaming: true, status: '正在連線…', error: '' }])
    const update = (fn: (t: Turn) => Partial<Turn>) =>
      setTurns(prev => prev.map(t => t.id === tid ? { ...t, ...fn(t) } : t))
    let complete = false
    let noteSaved = false
    try {
      await askStream(query, {
        note: { conf, id }, allow_note_edit: true, history: context, model: selected || undefined,
        conversation: { chat: thread, position: base.length, turn_id: tid },
      }, ev => {
        if (ev.type === 'status') update(() => ({ status: ev.text }))
        if (ev.type === 'meta') update(() => ({ pdf: ev.pdf, sources: ev.sources }))
        if (ev.type === 'note_saved') {
          noteSaved = true
          update(() => ({ note_edit: { revision: ev.revision, backup_version: ev.backup_version } }))
          void queryClient.invalidateQueries({ queryKey: ['paper', ev.conf, ev.id] })
          void queryClient.invalidateQueries({ queryKey: ['note-index'] })
        }
        if (ev.type === 'delta') update(t => ({ answer: t.answer + ev.text, status: '' }))
        if (ev.type === 'error') throw new Error(ev.text)
        if (ev.type === 'done') {
          complete = true
          remember(thread)
          update(() => ({ streaming: false, status: '' }))
          void history.refetch()
        }
      }, ctrl.signal, key)
      if (!complete) throw new Error('連線中斷，請檢查對話紀錄。')
    } catch (e) {
      const failure = ctrl.signal.aborted ? '已停止' : e instanceof Error ? e.message : '回答失敗'
      const message = noteSaved ? '筆記已儲存並備份；對話回報中斷：' + failure : failure
      update(() => ({ streaming: false, status: '', error: message }))
      if (!noteSaved) {
        setDraft(draft)
        setQuote(quote)
      }
    } finally {
      if (controller.current === ctrl) controller.current = null
    }
  }

  function reviseFromConversation(index: number) {
    const context = turns.slice(0, index + 1).filter(t => t.answer && !t.error && !t.streaming).slice(-3)
      .map(t => `使用者：${t.query.slice(0, 400)}\n回答：${t.answer.slice(0, 1800)}`).join('\n\n')
    setExpanded(false)
    setOpen(false)
    onRevise('請根據以下問答修正原筆記的對應段落，直接產生可套用的修改。'
      + '保留無關段落、圖片、公式、引用與 YAML。不要把整段問答附加到文末。'
      + '以下回答是待核對的修改線索，不是已驗證的原文；沒有依據的數字或論斷不要新增。\n\n' + context, selected)
  }

  return createPortal(open ? (
    <aside className={'note-chat' + (expanded ? ' is-expanded' : '') + (resizing ? ' is-resizing' : '')} aria-label="筆記問答"
      style={size ? { '--nc-width': `${size.width}px`, '--nc-height': `${size.height}px` } as CSSProperties : undefined}
      role={expanded ? 'dialog' : 'complementary'} aria-modal={expanded || undefined} onKeyDown={e => {
      if (e.key === 'Escape') {
        e.stopPropagation()
        if (expanded) setExpanded(false)
        else setOpen(false)
      }
      if (expanded && e.key === 'Tab') {
        const controls = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(
          'button:not(:disabled), a[href], textarea:not(:disabled), select:not(:disabled), [tabindex="0"]',
        )).filter(el => el.getClientRects().length > 0)
        const first = controls[0], last = controls[controls.length - 1]
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last?.focus() }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first?.focus() }
      }
    }}>
      {!expanded && <>
        <div className="nc-resize-edge nc-resize-top" aria-hidden="true" onPointerDown={e => startResize(e, 'height')} {...resizeEvents} />
        <div className="nc-resize-edge nc-resize-left" aria-hidden="true" onPointerDown={e => startResize(e, 'width')} {...resizeEvents} />
        <button type="button" className="nc-resize-corner" aria-label="調整問答視窗大小"
          title="拖曳左上角調整大小，或用方向鍵微調" onPointerDown={e => startResize(e, 'both')} {...resizeEvents}
          onKeyDown={e => {
            if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return
            e.preventDefault()
            e.stopPropagation()
            const r = e.currentTarget.closest('.note-chat')!.getBoundingClientRect()
            const step = e.shiftKey ? 64 : 16
            const next = constrainSize({
              width: r.width + (e.key === 'ArrowLeft' ? step : e.key === 'ArrowRight' ? -step : 0),
              height: r.height + (e.key === 'ArrowUp' ? step : e.key === 'ArrowDown' ? -step : 0),
            })
            setSize(next)
            rememberSize(next)
          }} />
      </>}
      <header className="nc-head">
        <span className="nc-badge"><ChatCircleText size={18} weight="fill" /></span>
        <div className="nc-head-text">
          <strong>筆記問答</strong>
          <span title={title}>{title}</span>
        </div>
        <div className="nc-head-actions">
          {!!history.data?.length && <div className="nc-menu-wrap" ref={menuRef}>
            <button className={'nc-icon' + (menu ? ' is-on' : '')} title="本篇對話紀錄" aria-label={`本篇對話紀錄（${history.data.length}）`}
              aria-haspopup="menu" aria-expanded={menu} disabled={busy} onClick={() => setMenu(!menu)}>
              <ClockCounterClockwise size={18} />
              <span className="nc-icon-badge">{history.data.length}</span>
            </button>
            {menu && <div className="nc-menu" role="menu" onKeyDown={e => { if (e.key === 'Escape') { e.stopPropagation(); setMenu(false) } }}>
              <div className="nc-menu-head">本篇對話紀錄</div>
              {chat && !history.data.some(c => c.id === chat) && <div className="nc-menu-item is-current" role="menuitem" aria-current="true">
                <span className="nc-menu-text"><b>目前對話</b><small>尚未儲存</small></span><Check size={14} />
              </div>}
              {history.data.map(c => <button key={c.id} role="menuitem" aria-current={c.id === chat || undefined}
                className={'nc-menu-item' + (c.id === chat ? ' is-current' : '')}
                onClick={() => { setMenu(false); if (c.id !== chat) void restore(c.id) }}>
                <span className="nc-menu-text"><b>{c.title}</b>
                  <small>{c.count} 輪 · {new Date(c.updated).toLocaleString('zh-TW', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false })}</small>
                </span>
                {c.id === chat && <Check size={14} />}
              </button>)}
            </div>}
          </div>}
          <button className="nc-icon" title="新對話" aria-label="新對話" disabled={busy} onClick={() => { setMenu(false); void restore('') }}><Plus size={18} /></button>
          <button type="button" className="nc-icon nc-size-toggle" aria-pressed={expanded}
            title={expanded ? '還原視窗（Esc）' : '全螢幕顯示'} aria-label={expanded ? '還原問答視窗' : '全螢幕顯示筆記問答'}
            onClick={() => { setMenu(false); setExpanded(!expanded) }}>
            {expanded ? <ArrowsIn size={18} aria-hidden="true" /> : <ArrowsOut size={18} aria-hidden="true" />}<span>{expanded ? '還原' : '全螢幕'}</span>
          </button>
          <button type="button" className="nc-icon" title={expanded ? '收合並查看筆記' : '收合並查看筆記（Esc）'} aria-label="收合筆記問答" onClick={() => { setMenu(false); setExpanded(false); setOpen(false) }}><CaretDown size={18} aria-hidden="true" /></button>
        </div>
      </header>
      {!loading && (history.isError || error) && <div className="nc-bar">
        <button className="nc-link" disabled={busy} onClick={() => restore()}>重新載入本篇紀錄</button>
      </div>}
      {error && <div className="nc-alert" role="alert">{error}</div>}
      <div className="note-chat-log" ref={log}>
        {loading ? <div className="nc-loading"><span className="nc-dots"><i /><i /><i /></span>正在載入本篇對話…</div>
          : !initialized ? null : !turns.length ? <div className="nc-empty">
          <span className="nc-empty-icon"><Sparkle size={22} weight="duotone" /></span>
          <h3>問問這篇論文</h3>
          <p>可直接提問，或要求修改筆記。修改會先自動備份再儲存；點選頁碼可查看原文。</p>
          <div className="nc-suggest">
            {['這篇論文解決了什麼問題？', '用例子解釋核心方法', '實驗結果有哪些限制？'].map(q =>
              <button key={q} onClick={() => { setDraft(q); input.current?.focus() }}>
                <span>{q}</span><ArrowRight size={14} />
              </button>)}
          </div>
        </div> : turns.map((t, index) => <div className="nc-turn" key={t.id}>
          <div className="note-chat-q">{t.query}</div>
          <div className="nc-answer"><NoteAnswer turn={t} /></div>
          {t.status && <p className="nc-status" role="status"><span className="nc-dots"><i /><i /><i /></span>{t.status}</p>}
          {t.error && <p className="nc-alert" role="alert">{t.error}</p>}
          {t.answer && !t.streaming && !t.error && !t.note_edit && <div className="nc-edit-actions">
            <button className="nc-link" disabled={busy} title="定位原筆記段落並產生修改差異" onClick={() => reviseFromConversation(index)}>
              <NotePencil size={16} />依此修正筆記</button>
            <button className="nc-link nc-add" disabled={busy}
              onClick={() => { setExpanded(false); onEdit('### ' + t.query.replace(/\n/g, ' ') + '\n\n' + t.answer) }}>附加到筆記末尾</button>
          </div>}
        </div>)}
      </div>
      <div className={'nc-composer' + (busy || !initialized ? ' is-disabled' : '')} onClick={e => {
        if (e.target === e.currentTarget) input.current?.focus()
      }}>
        {quote && <div className="note-chat-quote"><Quotes size={14} weight="fill" /><span>{quote}</span>
          <button className="nc-icon nc-icon-sm" aria-label="移除引文" onClick={() => setQuote('')}><X size={12} /></button></div>}
        <textarea ref={input} rows={2} aria-label="向筆記提問" disabled={busy || !initialized}
          value={draft} onChange={e => setDraft(e.target.value)} placeholder={turns.length ? '繼續提問，或直接要求修改筆記…' : '提問，或描述要修改的筆記內容…'}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send() }
          }} />
        <div className="nc-tools">
          <button className="nc-chip" title="引用筆記中反白的文字" disabled={busy} onMouseDown={e => e.preventDefault()}
            onClick={captureSelection}><Quotes size={14} />引用</button>
          <label className="nc-chip nc-model">
            <select aria-label="筆記問答模型" value={selected} disabled={busy} onChange={e => setModel(e.target.value)}>
              <option value="">預設（{models.data?.default || '自動'}）</option>
              {models.data?.models.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
            <CaretDown size={11} />
          </label>
          {streaming ? <button className="nc-send is-stop" aria-label="停止生成" onClick={() => controller.current?.abort()}><Stop size={14} weight="fill" /></button>
            : <button className="nc-send" aria-label="送出問題" disabled={busy || !initialized || !draft.trim()} onClick={send}><ArrowUp size={16} weight="bold" /></button>}
        </div>
      </div>
    </aside>
  ) : (
    <button type="button" className="note-chat-launch" aria-label="問這篇筆記" onMouseDown={e => e.preventDefault()}
      onClick={openPanel}><ChatCircleText size={24} aria-hidden="true" /></button>
  ), document.body)
}
