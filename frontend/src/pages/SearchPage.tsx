import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  ArrowClockwise, ArrowsClockwise, ArrowUp, ChatCircleText, ChatsCircle, ClockCounterClockwise,
  FileText, Intersect, MagnifyingGlass, Notebook, Plus, Sparkle, Stop, Trash, X,
} from '@phosphor-icons/react'
import {
  askStream, getAskModels, getFacets, search,
  type AskModelOption, type AskOpts, type ChatTurn,
} from '../api/client'
import ImagePreview from '../components/ImagePreview'
import NoteAnswer from '../components/NoteAnswer'
import MarkdownMath from '../components/MarkdownMath'
import PaperCard, { paperHref } from '../components/PaperCard'
import { CardSkeleton, Empty, ErrorState, Spinner, fmt } from '../components/ui'
import { AutoCrumbs } from '../components/Crumbs'
import { COMPARE_MAX, COMPARE_MIN, citedPaperIds, compareHref } from '../compareLink'
import { track } from '../track'
import {
  deleteChat, getChatKey, listChats, randomId, readChat, recentQueries, saveRecent, switchChatKey, type Turn,
} from '../api/conversations'
import './SearchPage.css'

type Mode = 'ask' | 'search'

const DAY = 86_400_000
function startOfDay(d: Date) { return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime() }

function relTime(iso: string) {
  const t = new Date(iso)
  const diff = Date.now() - t.getTime()
  if (diff < 60_000) return '剛剛'
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)} 分鐘前`
  if (startOfDay(t) === startOfDay(new Date())) return t.toLocaleTimeString('zh-TW', { hour: '2-digit', minute: '2-digit', hour12: false })
  return t.toLocaleString('zh-TW', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false })
}

function groupChats<T extends { updated: string }>(chats: T[]): [string, T[]][] {
  const today = startOfDay(new Date())
  const buckets: [string, (t: number) => boolean][] = [
    ['今天', t => t >= today],
    ['昨天', t => t >= today - DAY],
    ['過去 7 天', t => t >= today - 7 * DAY],
    ['過去 30 天', t => t >= today - 30 * DAY],
    ['更早', () => true],
  ]
  const out = new Map<string, T[]>()
  for (const c of chats) {
    const t = new Date(c.updated).getTime()
    const label = buckets.find(([, ok]) => ok(t))![0]
    out.set(label, [...(out.get(label) ?? []), c])
  }
  return [...out]
}

const MODEL_KEY = 'paperatlas_ask_model'
const loadModel = (): string => {
  try { return localStorage.getItem(MODEL_KEY) ?? '' } catch { return '' }
}
const saveModel = (m: string) => {
  try { if (m) localStorage.setItem(MODEL_KEY, m); else localStorage.removeItem(MODEL_KEY) } catch { /* 忽略 */ }
}
/** 抽出回答中實際出現的引用編號（1-based），避開 [text](url) 與 ![alt](url)。 */
function citedNums(src: string, maxIdx: number): Set<number> {
  const out = new Set<number>()
  if (!src || maxIdx <= 0) return out
  const re = /(?<![![\\])\[(\d{1,3}(?:\s*[,，]\s*\d{1,3})*)\](?!\()/g
  for (const m of src.matchAll(re)) {
    const nums = m[1].split(/\s*[,，]\s*/).map((s) => Number(s))
    if (nums.every((n) => Number.isInteger(n) && n >= 1 && n <= maxIdx)) {
      nums.forEach((n) => out.add(n))
    }
  }
  return out
}

/** 把 Markdown 中的 [1] / [1, 2] 轉成可點擊錨點，避開 [text](url) 與 ![alt](url)。 */
function linkifyCitations(src: string, maxIdx: number): string {
  if (!src || maxIdx <= 0) return src
  return src.replace(/(?<![![\\])\[(\d{1,3}(?:\s*[,，]\s*\d{1,3})*)\](?!\()/g, (whole, body: string) => {
    const nums = body.split(/\s*[,，]\s*/).map((s) => Number(s))
    if (nums.some((n) => !Number.isInteger(n) || n < 1 || n > maxIdx)) return whole
    return nums.map((n) => `[[${n}]](#cite-${n})`).join('')
  })
}

function AskBox({
  initial = '',
  mode,
  compact,
  streaming,
  placeholder,
  model,
  models,
  defaultModel,
  clearOnSubmit,
  onModel,
  reasoningOff,
  onReasoningOff,
  onSubmit,
  onStop,
  onMode,
}: {
  initial?: string
  mode: Mode
  compact?: boolean
  streaming?: boolean
  placeholder?: string
  model: string
  models: AskModelOption[]
  defaultModel: string
  clearOnSubmit?: boolean
  onModel: (m: string) => void
  reasoningOff: boolean
  onReasoningOff: (off: boolean) => void
  onSubmit: (q: string) => void
  onStop?: () => void
  onMode: (m: Mode) => void
}) {
  const [text, setText] = useState(initial)
  const ref = useRef<HTMLTextAreaElement>(null)
  useEffect(() => setText(initial), [initial])

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`
  }, [text])

  useEffect(() => {
    const on = (e: globalThis.KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName) && !t.isContentEditable) {
        e.preventDefault(); ref.current?.focus()
      }
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [])

  const fire = () => {
    const t = text.trim()
    if (!t || streaming) return
    onSubmit(t)
    if (clearOnSubmit) setText('')
  }

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      fire()
    }
  }

  return (
    <form className={`askbox ${compact ? 'askbox-compact' : ''}`} onSubmit={(e) => { e.preventDefault(); fire() }}>
      <label htmlFor={compact ? 'ask-follow' : 'ask'} className="sr-only">問題或關鍵字</label>
      <textarea
        id={compact ? 'ask-follow' : 'ask'}
        ref={ref}
        rows={1}
        value={text}
        autoFocus={!compact}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKey}
        placeholder={placeholder ?? (mode === 'ask' ? '問一個關於論文庫的問題…' : '輸入方法名、主題或關鍵字…')}
      />
      <div className="askbox-bar">
        <div className="seg" role="group" aria-label="模式">
          <button type="button" aria-pressed={mode === 'ask'} onClick={() => onMode('ask')}>
            <Sparkle size={14} weight={mode === 'ask' ? 'fill' : 'regular'} />問答
          </button>
          <button type="button" aria-pressed={mode === 'search'} onClick={() => onMode('search')}>
            <MagnifyingGlass size={14} />僅檢索
          </button>
        </div>
        {mode === 'ask' && models.length > 0 && (
          <select
            className="input"
            aria-label="選擇回答模型"
            value={model}
            onChange={(e) => onModel(e.target.value)}
            style={{ width: 'auto', maxWidth: 210, padding: '4px 8px', fontSize: 12.5, height: 32 }}
          >
            <option value="">預設（{defaultModel || models[0].label}）</option>
            {[...new Set(models.map((m) => m.group))].map((grp) => (
              <optgroup key={grp} label={grp}>
                {models.filter((m) => m.group === grp).map((m) => (
                  <option key={m.id} value={m.id}>{m.label}</option>
                ))}
              </optgroup>
            ))}
          </select>
        )}
        {mode === 'ask' && models.some(m => m.group === '本機模型' && m.id === (model || defaultModel)) && (
          <select
            className="input"
            aria-label="推理強度（Reasoning effort）"
            value={reasoningOff ? 'off' : ''}
            onChange={e => onReasoningOff(e.target.value === 'off')}
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12.5, height: 32 }}
          >
            <option value="">推理：預設</option>
            <option value="off">推理：關閉</option>
          </select>
        )}
        {streaming && onStop ? (
          <button type="button" className="btn btn-sm" onClick={onStop} aria-label="停止生成"
            style={{ width: 36, padding: 0, background: '#ef4444', color: '#fff', borderColor: '#ef4444' }}>
            <Stop size={16} weight="fill" />
          </button>
        ) : (
          <button type="submit" className="btn btn-primary btn-sm" disabled={!text.trim()}
            aria-label="送出" style={{ width: 36, padding: 0 }}>
            <ArrowUp size={18} weight="bold" />
          </button>
        )}
      </div>
    </form>
  )
}

export default function SearchPage() {
  const [params, setParams] = useSearchParams()
  const navigate = useNavigate()
  const urlQ = params.get('q') ?? ''
  const mode: Mode = params.get('mode') === 'search' ? 'search' : 'ask'

  const chatId = params.get('chat') ?? ''
  const [chatKey] = useState(getChatKey)
  const [historyFilter, setHistoryFilter] = useState('')
  const [showKey, setShowKey] = useState(false)
  const [importError, setImportError] = useState(false)
  const [loadError, setLoadError] = useState('')
  const currentChat = useRef('')
  const focusRestored = useRef(false)
  const historyQ = useQuery({
    queryKey: ['conversations', chatKey],
    queryFn: async () => {
      const { chats, importFailed } = await listChats(chatKey)
      setImportError(importFailed)
      return chats
    },
    enabled: !chatId && !urlQ,
    staleTime: 0,
    refetchOnWindowFocus: true,
  })
  const [recent, setRecent] = useState(recentQueries)
  useEffect(() => { setRecent(recentQueries()) }, [historyQ.dataUpdatedAt])
  const [draft, setDraft] = useState('')
  const [model, setModel] = useState<string>(loadModel)
  const [venue, setVenue] = useState('')
  const [category, setCategory] = useState('')
  const [noteOnly, setNoteOnly] = useState(false)

  const [turns, setTurns] = useState<Turn[]>([])
  const [activeTurnId, setActiveTurnId] = useState('')
  const [refOpen, setRefOpen] = useState(false)
  const [showAllSrc, setShowAllSrc] = useState(false)
  const [hiSrc, setHiSrc] = useState<string>('')
  const [previewImg, setPreviewImg] = useState<{ src: string; alt: string } | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const hiTimerRef = useRef<number | null>(null)

  const modelsQ = useQuery({ queryKey: ['ask-models'], queryFn: getAskModels, staleTime: 5 * 60_000 })
  const facetsQ = useQuery({ queryKey: ['facets'], queryFn: () => getFacets(), staleTime: 5 * 60_000 })
  const models = modelsQ.data?.models ?? []
  const defaultModel = modelsQ.data?.default ?? ''
  const validModel = model && (modelsQ.isLoading || models.some((m) => m.id === model)) ? model : ''
  const activeModel = validModel || defaultModel
  const [reasoningByModel, setReasoningByModel] = useState<Record<string, boolean>>({})
  const reasoningOff = reasoningByModel[activeModel] ?? /^(lmstudio:)?qwen3\.8-27b$/i.test(activeModel)
  const setReasoningOff = (off: boolean) => setReasoningByModel(prev => ({ ...prev, [activeModel]: off }))
  const pickModel = (m: string) => { setModel(m); saveModel(m) }

  const filterOpts: AskOpts = useMemo(() => ({
    confs: venue ? [venue] : undefined,
    categories: category ? [category] : undefined,
    note_only: noteOnly || undefined,
    model: validModel || undefined,
  }), [venue, category, noteOnly, validModel])

  const searchQ = useQuery({
    queryKey: ['search', urlQ, venue, category, noteOnly],
    queryFn: () => search(urlQ, filterOpts),
    enabled: Boolean(urlQ) && mode === 'search',
    staleTime: 2 * 60_000,
  })

  const isStreaming = turns.some((t) => t.streaming)

  useEffect(() => {
    if (!focusRestored.current || !turns.length) return
    focusRestored.current = false
    const input = document.getElementById('ask-follow')
    input?.focus({ preventScroll: true })
    input?.closest('.ask-followup')?.scrollIntoView({ block: 'end' })
  }, [turns])

  const stopStream = () => {
    abortRef.current?.abort()
    abortRef.current = null
    setTurns((prev) => prev.map((t) => (t.streaming ? { ...t, streaming: false, status: '已停止' } : t)))
  }

  const runAsk = (text: string, opts?: { replaceLast?: boolean; baseTurns?: Turn[] }) => {
    setDraft('')
    setShowKey(false)
    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl

    const last = turns[turns.length - 1]
    const replacing = opts?.replaceLast && last && !last.error && !last.status
    const base = (opts?.baseTurns ?? (opts?.replaceLast ? turns.slice(0, -1) : turns))
      .filter(t => !t.error && !t.status && !t.streaming)
    const id = chatId || randomId()
    currentChat.current = id
    const history: ChatTurn[] = base
      .slice(-3)
      .flatMap((t) => [
        { role: 'user' as const, content: t.query },
        ...(t.answer ? [{ role: 'assistant' as const, content: t.answer.slice(0, 1500) }] : []),
      ])

    const tid = `t-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`
    const fresh: Turn = {
      id: tid,
      note: turns[0]?.note,
      query: text,
      answer: '',
      status: '正在連線…',
      streaming: true,
      error: '',
      sources: [],
    }
    setTurns([...base, fresh])
    setActiveTurnId(tid)
    setRefOpen(false)
    setShowAllSrc(false)
    if (!chatId) setParams({ chat: id }, { replace: Boolean(urlQ) })

    void (async () => {
      try {
        await askStream(
          text,
          { ...filterOpts, reasoning_effort: reasoningOff ? 'off' : undefined, history, note: fresh.note, conversation: {
            chat: id, turn_id: tid, position: base.length, replace: replacing ? last.id : undefined,
          } },
          (ev) => {
            if (ev.type === 'status') {
              setTurns((prev) => prev.map((t) => (t.id === tid ? { ...t, status: ev.text } : t)))
            } else if (ev.type === 'meta') {
              setTurns((prev) => prev.map((t) => (t.id === tid ? {
                ...t,
                route: ev.route,
                pdf: ev.pdf,
                model: ev.model,
                total: ev.total,
                keywords: ev.keywords,
                sources: ev.sources ?? [],
                edges_used: ev.edges_used,
                topics_used: ev.topics_used,
                embed_warning: ev.embed_warning,
                figures: ev.figures ?? [],
              } : t)))
            } else if (ev.type === 'delta') {
              setTurns((prev) => prev.map((t) => (t.id === tid ? { ...t, answer: t.answer + ev.text } : t)))
            } else if (ev.type === 'done') {
              setTurns((prev) => prev.map((t) => (t.id === tid ? { ...t, streaming: false, status: '' } : t)))
            } else if (ev.type === 'error') {
              setTurns((prev) => prev.map((t) => (t.id === tid ? { ...t, streaming: false, status: '', error: ev.text } : t)))
            }
          },
          ctrl.signal, chatKey,
        )
        setTurns(prev => prev.map(t => t.id === tid && t.streaming
          ? { ...t, streaming: false, status: '', error: '連線中斷，無法確認是否已儲存' } : t))
      } catch (err) {
        if (ctrl.signal.aborted) {
          setTurns((prev) => prev.map((t) => (t.id === tid && t.streaming ? { ...t, streaming: false, status: '' } : t)))
          return
        }
        const msg = err instanceof Error ? err.message : '請求失敗'
        setTurns((prev) => prev.map((t) => (t.id === tid ? { ...t, streaming: false, status: '', error: msg } : t)))
      } finally {
        if (abortRef.current === ctrl) abortRef.current = null
      }
    })()
  }

  // 對話網址只讀取資料庫，包含不存在或讀取失敗的情況，絕不自動重送。
  useEffect(() => {
    if (mode === 'ask' && chatId && currentChat.current === chatId) return
    abortRef.current?.abort()
    currentChat.current = ''
    setLoadError('')
    setTurns([])
    setActiveTurnId('')
    setRefOpen(false)
    setShowAllSrc(false)
    if (mode !== 'ask') return
    let cancelled = false
    if (chatId) {
      readChat(chatKey, chatId).then(chat => {
        if (cancelled) return
        currentChat.current = chatId
        focusRestored.current = true
        setTurns(chat)
        setActiveTurnId(chat[chat.length - 1].id)
      }).catch(() => {
        if (!cancelled) setLoadError('無法讀取這段對話，請確認同步碼或資料庫連線。')
      })
    } else if (urlQ && !modelsQ.isLoading) {
      // 舊版外部提問連結。延後至 StrictMode 的第一次清理完成。
      queueMicrotask(() => { if (!cancelled) runAsk(urlQ, { baseTurns: [] }) })
    }
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, chatId, urlQ, chatKey, Boolean(modelsQ.isLoading && !chatId && urlQ)])

  const submit = (text: string, targetMode: Mode = mode) => {
    if (targetMode === 'search') {
      stopStream()
      setParams({ q: text, mode: 'search' })
      const nextRecent = [text, ...recent.filter((r) => r !== text)]
      setRecent(nextRecent); saveRecent(nextRecent)
      return
    }
    void runAsk(text)
  }

  const switchMode = (m: Mode) => {
    if (m === mode) return
    stopStream()
    if (m === 'search') {
      const q = turns[turns.length - 1]?.query || urlQ
      setParams({ mode: 'search', ...(q ? { q } : {}), ...(chatId ? { chat: chatId } : {}) }, { replace: true })
    } else {
      setParams(chatId ? { chat: chatId } : urlQ ? { q: urlQ, mode: 'ask' } : {}, { replace: true })
    }
  }

  const resetChat = () => {
    stopStream()
    setDraft('')
    setHistoryFilter('')
    setParams({})
  }

  const removeRecent = (r: string) => {
    if (draft === r) setDraft('')
    const next = recent.filter((x) => x !== r)
    setRecent(next); saveRecent(next)
  }

  const jumpToCitation = (turnId: string, num: number) => {
    setActiveTurnId(turnId)
    setRefOpen(true)
    const domId = `src-${turnId}-${num}`
    window.setTimeout(() => {
      const el = document.getElementById(domId)
      if (!el) return
      el.scrollIntoView({ behavior: 'smooth', block: 'center' })
      setHiSrc(domId)
      if (hiTimerRef.current) window.clearTimeout(hiTimerRef.current)
      hiTimerRef.current = window.setTimeout(() => setHiSrc(''), 2000)
    }, 60)
  }

  const onAnswerClick = (turnId: string, e: MouseEvent<HTMLDivElement>) => {
    const a = (e.target as HTMLElement).closest('a[href^="#cite-"]')
    if (!a) return
    e.preventDefault()
    const num = Number((a.getAttribute('href') || '').replace('#cite-', ''))
    if (num >= 1) jumpToCitation(turnId, num)
  }

  const filterBar = (
    <div className="ask-filters">
      {(facetsQ.data?.confs?.length ?? 0) > 0 && (
        <select className="input" aria-label="篩選會議" value={venue} onChange={(e) => setVenue(e.target.value)}>
          <option value="">全部會議</option>
          {facetsQ.data!.confs.map((x) => <option key={x.v} value={x.v}>{x.v} ({fmt(x.n)})</option>)}
        </select>
      )}
      {(facetsQ.data?.topics?.length ?? 0) > 0 && (
        <select className="input" aria-label="篩選分類" value={category} onChange={(e) => setCategory(e.target.value)}>
          <option value="">全部分類</option>
          {facetsQ.data!.topics.map((x) => <option key={x.v} value={x.v}>{x.v} ({fmt(x.n)})</option>)}
        </select>
      )}
      <label className="chk">
        <input type="checkbox" checked={noteOnly} onChange={(e) => setNoteOnly(e.target.checked)} />
        只看有筆記
      </label>
    </div>
  )

  const activeTurn = turns.find((t) => t.id === activeTurnId) ?? turns[turns.length - 1]
  const activeSources = activeTurn?.sources ?? []
  const activeCited = useMemo(
    () => (activeTurn ? citedNums(activeTurn.answer, activeSources.length) : new Set<number>()),
    [activeTurn, activeSources.length],
  )
  const citedEntries = useMemo(
    () => activeSources.map((p, i) => ({ p, num: i + 1 })).filter(({ num }) => activeCited.has(num)),
    [activeSources, activeCited],
  )
  const uncitedCount = activeSources.length - citedEntries.length
  const visibleEntries = showAllSrc || citedEntries.length === 0
    ? activeSources.map((p, i) => ({ p, num: i + 1 }))
    : citedEntries

  // ── 首頁空狀態 ──
  if (mode === 'ask' && chatId && !turns.length) {
    return <div className="page">{loadError
      ? <><p role="alert">{loadError}</p><button className="btn" onClick={resetChat}>回到對話紀錄</button></>
      : <Spinner label="正在讀取對話…" />}</div>
  }
  const showHero = !urlQ && !chatId
  if (showHero) {
    const filter = historyFilter.trim().toLowerCase()
    const chats = (historyQ.data ?? []).filter(c => [c.title, c.latest].some(q => q.toLowerCase().includes(filter)))
    return (
      <div className="page">
        <AutoCrumbs />
        <div className="ask-hero fade-in">
          <h1>向論文庫提問</h1>
          <AskBox
            key={draft}
            initial={draft}
            mode={mode}
            model={validModel}
            models={models}
            defaultModel={defaultModel}
            onModel={pickModel}
            reasoningOff={reasoningOff}
            onReasoningOff={setReasoningOff}
            onSubmit={(t) => submit(t)}
            onMode={switchMode}
          />
          {draft && <div role="status">沒有保存這筆回答，已填入問題。按送出才會重新查詢。</div>}
          {filterBar}
          <section className="chat-history">
            <div className="chat-history-head">
              <div className="chat-history-title">
                <ChatsCircle size={18} weight="duotone" />
                <h2>對話紀錄</h2>
                {!!historyQ.data?.length && <span className="chat-count">{historyQ.data.length}</span>}
              </div>
              <button className="btn btn-sm" onClick={() => setShowKey(!showKey)}>
                <ArrowsClockwise size={14} />跨裝置同步
              </button>
            </div>
            {showKey && <div className="chat-sync">
              <p>請備份同步碼。持有此碼的人可讀取及刪除對話，請勿分享。</p>
              <input className="input" aria-label="本機同步碼" readOnly value={chatKey} onFocus={e => e.target.select()} />
              <button className="btn btn-sm" onClick={async () => {
                const key = window.prompt('請先備份本機同步碼，再輸入另一台裝置的同步碼。切換後不會合併兩邊的紀錄。')?.trim()
                if (!key) return
                try { await switchChatKey(key) } catch { alert('無法切換，請確認同步碼、紀錄及連線。') }
              }}>輸入其他裝置的同步碼</button>
            </div>}
            {importError && <button className="btn" onClick={() => historyQ.refetch()}>舊紀錄仍在本機，點此重新匯入</button>}
            {historyQ.isLoading && <Spinner label="正在讀取紀錄…" />}
            {historyQ.isError && <button className="btn" onClick={() => historyQ.refetch()}>同步失敗，點此重試</button>}
            {!!historyQ.data?.length && <label className="chat-search">
              <MagnifyingGlass size={15} />
              <input type="search" placeholder="搜尋標題或最近一次提問"
                value={historyFilter} onChange={e => setHistoryFilter(e.target.value)} />
            </label>}
            <div className="chat-groups">
              {groupChats(chats).map(([label, items]) => (
                <div key={label} className="chat-group">
                  <div className="chat-group-label">{label}</div>
                  <ul className="chat-cards">
                    {items.map(c => (
                      <li key={c.id} className="chat-card">
                        <button className="chat-card-main" title={c.title} onClick={() => {
                          setDraft('')
                          setShowKey(false)
                          setParams({ chat: c.id })
                        }}>
                          <span className={'chat-card-icon' + (c.note ? ' is-note' : '')}>
                            {c.note ? <Notebook size={16} /> : <ChatCircleText size={16} />}
                          </span>
                          <span className="chat-card-body">
                            <span className="chat-card-title">{c.title}</span>
                            {c.note && <span className="chat-card-paper" title={c.note.title || undefined}>
                              <FileText size={13} />
                              {c.note.venue && <em>{c.note.venue}</em>}
                              <span>{c.note.title_zh || c.note.title || `${c.note.conf} · ${c.note.id}`}</span>
                            </span>}
                            {c.count > 1 && c.latest !== c.title && <span className="chat-card-latest">↳ {c.latest}</span>}
                            <span className="chat-card-meta">
                              {c.note && <span className="chat-tag">筆記問答</span>}
                              <span>{c.count} 輪</span>
                              <span aria-hidden>·</span>
                              <time dateTime={c.updated}>{relTime(c.updated)}</time>
                            </span>
                          </span>
                        </button>
                        <button className="icon-btn chat-card-del" aria-label={`刪除「${c.title}」`} onClick={async () => {
                          if (!confirm('確定永久刪除整段對話？')) return
                          try { await deleteChat(chatKey, c.id); await historyQ.refetch() }
                          catch { alert('刪除失敗，請稍後再試。') }
                        }}><Trash size={14} /></button>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
              {historyQ.isSuccess && !chats.length && <div className="chat-empty">
                <ChatsCircle size={28} weight="duotone" />
                <p>{filter ? '查無符合的對話' : '完成問答後會自動儲存在這裡。'}</p>
              </div>}
            </div>
            {recent.length > 0 && <div className="chat-recent">
              <div className="chat-group-label">最近查詢</div>
              <div className="chat-chips">
                {recent.map(r => <span key={r} className="chat-chip">
                  <button onClick={() => setDraft(r)} title={r}><ClockCounterClockwise size={13} />{r}</button>
                  <button className="chat-chip-x" aria-label={`移除「${r}」`} onClick={() => removeRecent(r)}><X size={11} /></button>
                </span>)}
              </div>
            </div>}
          </section>
        </div>
      </div>
    )
  }

  // ── 僅檢索模式 ──
  if (mode === 'search') {
    const hits = searchQ.data?.results ?? []
    return (
      <div className="page" style={{ maxWidth: 1240 }}>
        <AutoCrumbs extra={[{ label: `「${urlQ}」` }]} />
        <AskBox
          initial={urlQ}
          mode="search"
          compact
          model={validModel}
          models={models}
          defaultModel={defaultModel}
          onModel={pickModel}
          reasoningOff={reasoningOff}
          onReasoningOff={setReasoningOff}
          onSubmit={(t) => submit(t, 'search')}
          onMode={switchMode}
        />
        {filterBar}
        <div style={{ marginTop: 14 }}>
          {searchQ.isLoading && <div className="sources"><CardSkeleton count={6} /></div>}
          {searchQ.error && <ErrorState error={searchQ.error} onRetry={() => searchQ.refetch()} />}
          {searchQ.isSuccess && hits.length === 0 && (
            <Empty title="找不到相關論文">試試換個關鍵字或放寬會議／分類篩選。</Empty>
          )}
          {searchQ.isSuccess && hits.length > 0 && (
            <div className="results only-sources fade-in">
              <aside className="sources" aria-label="檢索結果">
                <div className="section-title">檢索結果 <span className="num">{hits.length}</span></div>
                <div className="plist">
                  {hits.map((p, i) => <PaperCard key={`${p.conf}:${p.id}:${i}`} p={p} />)}
                </div>
              </aside>
            </div>
          )}
        </div>
      </div>
    )
  }

  // ── 問答模式（多輪串流；右側引用欄預設收合，點編號或「查看引用」才開啟） ──
  return (
    <div className="page" style={{ maxWidth: refOpen ? 1340 : 1040 }}>
      <div className="ask-head-bar">
        <AutoCrumbs extra={[{ label: '對話' }]} />
        <button type="button" className="btn btn-sm" onClick={resetChat} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
          <Plus size={14} /> 開啟新對話
        </button>
      </div>

      <div className={`results ${refOpen ? '' : 'ask-results-single'}`}>
        <div style={{ minWidth: 0 }}>
          {turns[0]?.note && (() => {
            const n = turns[0].note!
            return <p className="ask-note-scope">
              <span className="ask-note-label">筆記問答</span>
              <a href={paperHref(n.conf, n.id)} target="_blank" rel="noopener noreferrer" title="在新分頁開啟論文筆記">
                {turns[0].sources[0]?.title || `${n.conf} · ${n.id}`}
              </a>
            </p>
          })()}
          <div className="ask-thread">
            {turns.map((t, idx) => {
              const isLast = idx === turns.length - 1
              const showModel = t.model && t.model !== turns.slice(0, idx).reverse().find(previous => previous.model)?.model
              const rendered = linkifyCitations(t.answer, t.sources.length)
              const tCited = citedNums(t.answer, t.sources.length)
              const allFigs = t.figures ?? []
              const tFigs = allFigs.filter((f) => tCited.has(f.paper_index))
              return (
                <div key={t.id} className="ask-turn">
                  <div className="ask-q">{t.query}</div>
                  <article className="panel answer" aria-label="回答">
                    {!t.note && <div className="answer-meta">
                      {t.route && <span className="tag tag-acc">{t.route}</span>}
                      {showModel && <span className="tag">{t.model}</span>}
                      {t.total != null && <span className="tag">命中 <span className="num">{fmt(t.total)}</span> 篇</span>}
                      {t.edges_used ? <span className="tag">跨論文洞見 {t.edges_used} 條</span> : null}
                      {t.topics_used && t.topics_used.length > 0 && (
                        <span className="tag">主題整合 {t.topics_used.length}</span>
                      )}
                    </div>}
                    {t.status && <div className="ask-status"><Spinner label={t.status} /></div>}

                    {t.embed_warning && <div className="ask-warn">{t.embed_warning}</div>}
                    {t.error && (
                      <ErrorState error={new Error(t.error)} onRetry={isLast ? () => runAsk(t.query, { replaceLast: true }) : undefined} />
                    )}

                    {t.answer ? (
                      <div className="ask-md" onClick={(e) => onAnswerClick(t.id, e)}>
                        {t.note ? <NoteAnswer turn={t} /> : <MarkdownMath src={rendered} />}
                      </div>
                    ) : (
                      !t.error && t.streaming && <p style={{ color: 'var(--txt-3)', fontSize: 13, margin: '8px 0 0' }}>等待模型輸出第一個字…</p>
                    )}

                    {tFigs.length > 0 && (
                      <div className="ask-figs">
                        <div className="ask-figs-title">關鍵圖表</div>
                        <div className="ask-figs-grid">
                          {tFigs.map((fig) => (
                            <figure
                              key={fig.name}
                              className="ask-fig"
                              onClick={(e) => { e.stopPropagation(); setPreviewImg({ src: fig.url, alt: `[${fig.paper_index}] ${fig.caption}` }) }}
                            >
                              <img src={fig.url} alt={fig.caption} loading="lazy" />
                              <figcaption>[{fig.paper_index}] {fig.caption}</figcaption>
                            </figure>
                          ))}
                        </div>
                      </div>
                    )}

                    {!t.streaming && !t.error && t.answer && (
                      <div className="ask-turn-actions">
                        {tCited.size > 0 && (
                          <button type="button" className="btn btn-sm" onClick={() => {
                            if (refOpen && activeTurnId === t.id) setRefOpen(false)
                            else { setActiveTurnId(t.id); setShowAllSrc(false); setRefOpen(true) }
                          }}>
                            {refOpen && activeTurnId === t.id ? '收合引用' : `引用（${tCited.size}）`}
                          </button>
                        )}
                        {!t.note && tCited.size >= COMPARE_MIN && (() => {
                          const ids = citedPaperIds(t.sources, tCited)
                          if (ids.length < COMPARE_MIN) return null
                          const over = ids.length > COMPARE_MAX
                          return (
                            <button type="button" className="btn btn-sm"
                              title={over ? `引用了 ${ids.length} 篇，只帶入前 ${COMPARE_MAX} 篇` : '帶著原問題與引用論文，並排比較實驗條件與結果'}
                              onClick={() => { track('compare_open', { n: Math.min(ids.length, COMPARE_MAX) }); navigate(compareHref(t.query, ids)) }}
                              style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                              <Intersect size={13} /> 比較引用論文（{Math.min(ids.length, COMPARE_MAX)} 篇）
                            </button>
                          )
                        })()}
                        {isLast && (
                          <button type="button" className="btn btn-sm" onClick={() => runAsk(t.query, { replaceLast: true })}
                            style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                            <ArrowClockwise size={13} /> 重新生成
                          </button>
                        )}
                      </div>
                    )}
                  </article>
                </div>
              )
            })}
          </div>

          <div className="ask-followup">
            <AskBox
              mode="ask"
              compact
              clearOnSubmit
              streaming={isStreaming}
              placeholder="繼續追問（例如：把第 2 篇的方法再講細一點、只看 EMNLP 2026）…"
              model={validModel}
              models={models}
              defaultModel={defaultModel}
              onModel={pickModel}
              reasoningOff={reasoningOff}
              onReasoningOff={setReasoningOff}
              onSubmit={(t) => submit(t, 'ask')}
              onStop={stopStream}
              onMode={switchMode}
            />
            {filterBar}
          </div>
        </div>

        {refOpen && (
          <aside className="sources" aria-label="引用來源">
            <div className="ask-ref-head">
              <div className="section-title">
                引用來源 {activeTurn && turns.length > 1 ? `（第 ${turns.indexOf(activeTurn) + 1} 輪）` : ''}
                {' '}<span className="num">{visibleEntries.length}</span>
              </div>
              <button type="button" className="ask-ref-close" aria-label="關閉引用來源" onClick={() => setRefOpen(false)}>
                <X size={15} />
              </button>
            </div>
            {visibleEntries.length === 0 ? (
              <p style={{ color: 'var(--txt-3)', fontSize: 13 }}>尚無引用來源</p>
            ) : (
              <div className="plist">
                {visibleEntries.map(({ p, num }) => {
                  const domId = `src-${activeTurn!.id}-${num}`
                  return (
                    <div key={`${domId}-${p.conf}:${p.id}`} id={domId} className={`ask-src-item ${hiSrc === domId ? 'is-hi' : ''}`}>
                      <PaperCard p={p} index={num} />
                    </div>
                  )
                })}
              </div>
            )}
            {citedEntries.length > 0 && uncitedCount > 0 && (
              <button type="button" className="ask-ref-more" onClick={() => setShowAllSrc((v) => !v)}>
                {showAllSrc ? '只看有引用的論文' : `顯示其餘 ${uncitedCount} 篇未引用候選`}
              </button>
            )}
          </aside>
        )}
      </div>
      {previewImg && <ImagePreview src={previewImg.src} alt={previewImg.alt} onClose={() => setPreviewImg(null)} />}
    </div>
  )
}
