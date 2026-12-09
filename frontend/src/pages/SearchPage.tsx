import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  ArrowRight, ArrowUp, ClockCounterClockwise, MagnifyingGlass, Sparkle, TreeStructure, X,
} from '@phosphor-icons/react'
import { ask, getFacets, search } from '../api/client'
import MarkdownMath from '../components/MarkdownMath'
import PaperCard from '../components/PaperCard'
import { CardSkeleton, Empty, ErrorState, Spinner, TextSkeleton, fmt } from '../components/ui'

type Mode = 'ask' | 'search'

const EXAMPLES = [
  'agent memory 有哪些評測基準?',
  'ICML 2026 有幾篇 diffusion 的論文?',
  'retrieval-augmented generation 的主要技術路線之爭',
  'mixture of experts 最新進展',
]

const RECENT_KEY = 'paperatlas_recent'
const loadRecent = (): string[] => {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY) ?? '[]') } catch { return [] }
}
const saveRecent = (list: string[]) => {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)) } catch { /* 忽略 */ }
}

function AskBox({ initial, mode, compact, onSubmit, onMode }: {
  initial: string; mode: Mode; compact?: boolean
  onSubmit: (q: string) => void; onMode: (m: Mode) => void
}) {
  const [text, setText] = useState(initial)
  const ref = useRef<HTMLTextAreaElement>(null)
  useEffect(() => setText(initial), [initial])

  // 自動長高
  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }, [text])

  // 「/」快速聚焦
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

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // 中文輸入法選字時的 Enter 不送出
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      if (text.trim()) onSubmit(text.trim())
    }
  }

  return (
    <form className={`askbox ${compact ? 'askbox-compact' : ''}`}
      onSubmit={(e) => { e.preventDefault(); if (text.trim()) onSubmit(text.trim()) }}>
      <label htmlFor="ask" className="sr-only">問題或關鍵字</label>
      <textarea id="ask" ref={ref} rows={1} value={text} autoFocus={!compact}
        onChange={(e) => setText(e.target.value)} onKeyDown={onKey}
        placeholder={mode === 'ask' ? '問一個關於論文庫的問題…' : '輸入方法名、主題或關鍵字…'} />
      <div className="askbox-bar">
        <div className="seg" role="group" aria-label="模式">
          <button type="button" aria-pressed={mode === 'ask'} onClick={() => onMode('ask')}>
            <Sparkle size={14} weight={mode === 'ask' ? 'fill' : 'regular'} />問答
          </button>
          <button type="button" aria-pressed={mode === 'search'} onClick={() => onMode('search')}>
            <MagnifyingGlass size={14} />僅檢索
          </button>
        </div>
        <span className="hint"><kbd>Enter</kbd> 送出 <kbd>Shift</kbd>+<kbd>Enter</kbd> 換行</span>
        <button type="submit" className="btn btn-primary btn-sm" disabled={!text.trim()}
          aria-label="送出" style={{ width: 36, padding: 0 }}>
          <ArrowUp size={18} weight="bold" />
        </button>
      </div>
    </form>
  )
}

export default function SearchPage() {
  const [params, setParams] = useSearchParams()
  const q = params.get('q') ?? ''
  const mode: Mode = params.get('mode') === 'search' ? 'search' : 'ask'
  const [recent, setRecent] = useState<string[]>(loadRecent)

  const run = (text: string, m: Mode = mode) => {
    setParams({ q: text, mode: m })
    const next = [text, ...recent.filter((r) => r !== text)].slice(0, 6)
    setRecent(next); saveRecent(next)
  }
  const switchMode = (m: Mode) => {
    if (q) setParams({ q, mode: m }, { replace: true })
    else setParams(m === 'search' ? { mode: m } : {}, { replace: true })
  }
  const removeRecent = (r: string) => {
    const next = recent.filter((x) => x !== r)
    setRecent(next); saveRecent(next)
  }

  // LLM 回答成本高：同一問題快取於本次工作階段，返回頁面不重算
  const askQ = useQuery({
    queryKey: ['ask', q], queryFn: () => ask(q),
    enabled: !!q && mode === 'ask', staleTime: Infinity, gcTime: 30 * 60_000, retry: 0,
  })
  const searchQ = useQuery({
    queryKey: ['search', q], queryFn: () => search(q),
    enabled: !!q && mode === 'search', staleTime: 5 * 60_000,
  })
  const facetsQ = useQuery({ queryKey: ['facets'], queryFn: () => getFacets(), enabled: !q })

  if (!q) {
    const f = facetsQ.data
    return (
      <div className="page">
        <div className="ask-hero fade-in">
          <h1>向論文庫提問</h1>
          <p>混合檢索頂會論文，由本地模型整理成有引用的回答。也可以切到「僅檢索」直接找論文。</p>
          <AskBox initial="" mode={mode} onSubmit={(t) => run(t)} onMode={switchMode} />
          <div className="suggest">
            <div>
              <div className="section-title">範例問題</div>
              <div className="suggest-list">
                {EXAMPLES.map((h) => (
                  <button key={h} className="suggest-item" onClick={() => run(h, 'ask')}>
                    <Sparkle size={16} /><span>{h}</span><ArrowRight size={14} className="go" />
                  </button>
                ))}
              </div>
            </div>
            {recent.length > 0 && (
              <div>
                <div className="section-title">最近查詢</div>
                <div className="suggest-list">
                  {recent.map((r) => (
                    <div key={r} style={{ display: 'flex', alignItems: 'center' }}>
                      <button className="suggest-item" style={{ flex: 1, minWidth: 0 }} onClick={() => run(r)}>
                        <ClockCounterClockwise size={16} /><span>{r}</span>
                      </button>
                      <button className="icon-btn" aria-label={`移除「${r}」`} onClick={() => removeRecent(r)}>
                        <X size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
          {f && (
            <div className="lib-stats">
              <div><b>{fmt(f.total)}</b>篇論文</div>
              <div><b>{f.confs.length}</b>個會議</div>
              <div><b>{fmt(f.llm)}</b>篇 LLM 相關</div>
              <div><b>{fmt(f.noted)}</b>篇深度筆記</div>
            </div>
          )}
        </div>
      </div>
    )
  }

  const active = mode === 'ask' ? askQ : searchQ
  const answer = askQ.data
  const sources = mode === 'ask' ? answer?.sources ?? [] : searchQ.data?.results ?? []
  const isAsk = mode === 'ask'

  return (
    <div className="page" style={{ maxWidth: 1240 }}>
      <AskBox initial={q} mode={mode} compact onSubmit={(t) => run(t)} onMode={switchMode} />

      {active.error && <ErrorState error={active.error} onRetry={() => active.refetch()} />}

      {active.isLoading && (
        <div className={`results ${isAsk ? '' : 'only-sources'}`}>
          {isAsk && (
            <div className="panel answer">
              <div className="answer-meta"><Spinner label="檢索相關論文並生成回答，約需數十秒…" /></div>
              <TextSkeleton lines={8} />
            </div>
          )}
          <div className="sources"><CardSkeleton count={isAsk ? 4 : 6} /></div>
        </div>
      )}

      {active.isSuccess && sources.length === 0 && !answer?.answer && (
        <Empty title="找不到相關論文"
          action={<button className="btn btn-ghost btn-sm" onClick={() => switchMode(isAsk ? 'search' : 'ask')}>
            改用{isAsk ? '僅檢索' : '問答'}模式
          </button>}>
          試試換成英文術語、拿掉會議或年份限制，或改用更概括的主題詞。
        </Empty>
      )}

      {active.isSuccess && (sources.length > 0 || answer?.answer) && (
        <div className={`results fade-in ${isAsk ? '' : 'only-sources'}`}>
          {isAsk && answer && (
            <article className="panel answer" aria-label="回答">
              <div className="answer-meta">
                <span className="tag tag-acc">{answer.route}</span>
                {answer.total != null && <span className="tag">命中 <span className="num">{fmt(answer.total)}</span> 篇</span>}
                {answer.keywords && answer.keywords.length > 0 && (
                  <span>關鍵詞：{answer.keywords.join('、')}</span>
                )}
              </div>
              <MarkdownMath src={answer.answer} />
              {answer.tree_paths && answer.tree_paths.length > 0 && (
                <div className="answer-foot">
                  <TreeStructure size={15} />
                  <span>分類樹路徑：{answer.tree_paths.join(';')}</span>
                </div>
              )}
            </article>
          )}
          {sources.length > 0 && (
            <aside className="sources" aria-label={isAsk ? '引用來源' : '檢索結果'}>
              <div className="section-title">
                {isAsk ? '引用來源' : '檢索結果'} <span className="num">{sources.length}</span>
              </div>
              <div className="plist">
                {sources.map((p, i) => (
                  <PaperCard key={`${p.conf}:${p.id}:${i}`} p={p} index={isAsk ? i + 1 : undefined} />
                ))}
              </div>
            </aside>
          )}
        </div>
      )}
    </div>
  )
}
