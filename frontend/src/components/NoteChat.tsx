import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowUp, ChatCircleText, Plus, Stop, X } from '@phosphor-icons/react'
import { askStream, getAskModels, type ChatTurn } from '../api/client'
import { getChatKey, listChats, randomId, readChat, type Turn } from '../api/conversations'
import NoteAnswer from './NoteAnswer'
import './NoteChat.css'

export default function NoteChat({ conf, id, title }: { conf: string; id: string; title: string }) {
  const [open, setOpen] = useState(false)
  const [key] = useState(getChatKey)
  const [chat, setChat] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [draft, setDraft] = useState('')
  const [quote, setQuote] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [model, setModel] = useState(() => localStorage.getItem('paperatlas_ask_model') || '')
  const input = useRef<HTMLTextAreaElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const controller = useRef<AbortController | null>(null)
  const streaming = turns.some(t => t.streaming)
  const busy = streaming || loading
  const models = useQuery({ queryKey: ['ask-models'], queryFn: getAskModels, enabled: open, staleTime: 300000 })
  const selected = models.data?.models.some(m => m.id === model) ? model : ''
  const history = useQuery({
    queryKey: ['note-chats', key, conf, id], enabled: open, staleTime: 0,
    queryFn: async () => (await listChats(key)).chats.filter(c => c.note?.conf === conf && c.note.id === id),
  })

  useEffect(() => () => controller.current?.abort(), [])
  useEffect(() => {
    if (open && !busy) input.current?.focus({ preventScroll: true })
  }, [open, busy])
  useEffect(() => {
    const el = log.current
    if (el && (!streaming || el.scrollHeight - el.clientHeight - el.scrollTop < 140)) el.scrollTop = el.scrollHeight
  }, [turns, open, streaming])

  function captureSelection() {
    const sel = window.getSelection()
    const section = document.querySelector('.paper-note-content')
    if (sel && section?.contains(sel.anchorNode) && section.contains(sel.focusNode) && !sel.isCollapsed) {
      setQuote(sel.toString().trim().slice(0, 2000))
    }
  }

  async function restore(next: string) {
    if (busy) return
    setLoading(true)
    setError('')
    try {
      const saved = next ? await readChat(key, next) : []
      setChat(next)
      setTurns(saved)
      setDraft('')
      setQuote('')
    } catch { setError('讀取失敗，請重新選取對話。') }
    finally { setLoading(false) }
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
    try {
      await askStream(query, {
        note: { conf, id }, history: context, model: selected || undefined,
        conversation: { chat: thread, position: base.length, turn_id: tid },
      }, ev => {
        if (ev.type === 'status') update(() => ({ status: ev.text }))
        if (ev.type === 'meta') update(() => ({ pdf: ev.pdf, sources: ev.sources }))
        if (ev.type === 'delta') update(t => ({ answer: t.answer + ev.text, status: '' }))
        if (ev.type === 'error') throw new Error(ev.text)
        if (ev.type === 'done') {
          complete = true
          update(() => ({ streaming: false, status: '' }))
          void history.refetch()
        }
      }, ctrl.signal, key)
      if (!complete) throw new Error('連線中斷，請檢查對話紀錄。')
    } catch (e) {
      const message = ctrl.signal.aborted ? '已停止' : e instanceof Error ? e.message : '回答失敗'
      update(() => ({ streaming: false, status: '', error: message }))
      setDraft(draft)
      setQuote(quote)
    } finally {
      if (controller.current === ctrl) controller.current = null
    }
  }

  return createPortal(open ? (
    <aside className="note-chat" aria-label="筆記問答" onKeyDown={e => {
      if (e.key === 'Escape') { e.stopPropagation(); setOpen(false) }
    }}>
      <header>
        <ChatCircleText size={22} /><strong>筆記問答</strong>
        <button className="btn btn-sm" disabled={busy} onClick={() => restore('')}><Plus size={15} />新對話</button>
        <button className="icon-btn" aria-label="收合筆記問答" onClick={() => setOpen(false)}><X size={18} /></button>
      </header>
      <div className="note-chat-title" title={title}>{title}</div>
      {!!history.data?.length && <select className="input" aria-label="本篇對話紀錄" disabled={busy}
        value={chat} onChange={e => restore(e.target.value)}>
        <option value="">本篇對話紀錄（{history.data.length}）</option>
        {chat && !history.data.some(c => c.id === chat) && <option value={chat}>目前對話</option>}
        {history.data.map(c => <option key={c.id} value={c.id}>{c.count} 輪 · {c.title}</option>)}
      </select>}
      {history.isError && <button className="btn" onClick={() => history.refetch()}>重新載入本篇紀錄</button>}
      {error && <div role="alert">{error}</div>}
      <div className="note-chat-log" ref={log}>
        {loading ? '讀取中…' : !turns.length ? <>
          <p>會先查閱 PDF 原文與筆記，點選頁碼就能查看原文。也可以反白筆記段落，再按「引用選文」。</p>
          {['這篇論文解決了什麼問題？', '用例子解釋核心方法', '實驗結果有哪些限制？'].map(q =>
            <button className="btn btn-sm" key={q} onClick={() => { setDraft(q); input.current?.focus() }}>{q}</button>)}
        </> : turns.map(t => <div key={t.id}>
          <div className="note-chat-q">{t.query}</div>
          <NoteAnswer turn={t} />
          {t.status && <p role="status">{t.status}</p>}
          {t.error && <p role="alert">{t.error}</p>}
        </div>)}
      </div>
      {quote && <div className="note-chat-quote"><span>{quote}</span>
        <button className="icon-btn" aria-label="移除引文" onClick={() => setQuote('')}><X size={14} /></button></div>}
      <textarea ref={input} rows={2} className="input" aria-label="向筆記提問" disabled={busy}
        value={draft} onChange={e => setDraft(e.target.value)} placeholder={turns.length ? '繼續追問…' : '問這篇筆記…'}
        onKeyDown={e => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send() }
        }} />
      <footer>
        <button className="btn btn-sm" disabled={busy} onMouseDown={e => e.preventDefault()}
          onClick={captureSelection}>引用選文</button>
        <select className="input" aria-label="筆記問答模型" value={selected} disabled={busy} onChange={e => setModel(e.target.value)}>
          <option value="">預設（{models.data?.default || '自動'}）</option>
          {models.data?.models.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
        </select>
        {streaming ? <button className="btn btn-sm" aria-label="停止生成" onClick={() => controller.current?.abort()}><Stop size={16} /></button>
          : <button className="btn btn-primary btn-sm" aria-label="送出問題" disabled={busy || !draft.trim()} onClick={send}><ArrowUp size={16} /></button>}
      </footer>
    </aside>
  ) : (
    <button type="button" className="note-chat-launch" aria-label="問這篇筆記" onMouseDown={e => e.preventDefault()}
      onClick={() => { captureSelection(); setOpen(true) }}><ChatCircleText size={24} aria-hidden="true" /></button>
  ), document.body)
}
