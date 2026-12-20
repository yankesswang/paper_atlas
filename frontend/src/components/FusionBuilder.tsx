import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  CheckCircle, Circle, MagnifyingGlass, NotePencil, Sparkle, StopCircle, X, XCircle,
} from '@phosphor-icons/react'
import {
  augmentTopic, cancelJob, getFusionCandidates, getFusionReadiness, getJob, getNoteModels,
  startFusion, startPaperNote, topicHref,
} from '../api/client'
import { COMPARE_MAX, COMPARE_MIN, type ComparePreset } from '../compareLink'
import { modelDisplayName } from '../modelName'
import { track } from '../track'
import type { FusionCandidate, FusionReadiness, FusionReadinessItem, Job } from '../types'
import { Spinner } from './ui'

const EXAMPLE_QUESTIONS = [
  '長期對話 Agent 記憶系統如何在檢索精度、片段重建與證據利用之間取捨？',
  '小模型 Multi-Agent 在推理與規劃任務中，辯論、路由與驗證機制各有什麼代價？',
  'KV Cache 壓縮與稀疏注意力在不損失長上下文推理能力下的適用邊界為何？',
]

const RUNNING = new Set(['queued', 'running'])
const FILL_KEY = 'pa.compareFill:'

// 補筆記的「自動接著做」記在 sessionStorage：重新整理頁面後，正在跑的那篇做完會繼續補下一篇
const fillFlag = {
  get: (k: string) => { try { return sessionStorage.getItem(FILL_KEY + k) === '1' } catch { return false } },
  set: (k: string, on: boolean) => {
    try { if (on) sessionStorage.setItem(FILL_KEY + k, '1'); else sessionStorage.removeItem(FILL_KEY + k) } catch { /* 無痕模式 */ }
  },
}

function noteState(item: FusionReadinessItem): { label: string; tone: 'ok' | 'run' | 'bad' | 'todo' } {
  if (item.ready) return { label: '已就緒', tone: 'ok' }
  const st = item.note_job?.status
  if (st === 'queued' || st === 'running') return { label: item.note_job?.cancel_requested ? '取消中' : '筆記生成中', tone: 'run' }
  if (st === 'failed') return { label: '生成失敗', tone: 'bad' }
  if (st === 'cancelled') return { label: '已取消', tone: 'bad' }
  return { label: '待補筆記', tone: 'todo' }
}

type Props = {
  open: boolean
  onClose: () => void
  existingTopic?: {
    id: string
    name: string
    question: string
    paperIds: string[]
  }
  /** 從問答「比較引用論文」帶入的問題與論文 */
  preset?: ComparePreset
}

export default function FusionBuilder({ open, onClose, existingTopic, preset }: Props) {
  const isAugment = !!existingTopic
  const nav = useNavigate()
  const qc = useQueryClient()

  const [question, setQuestion] = useState(existingTopic?.question || '')
  const [title, setTitle] = useState(existingTopic?.name || '')
  const [model, setModel] = useState('')
  const [searchText, setSearchText] = useState('')
  const [appliedQuery, setAppliedQuery] = useState('')
  const [selected, setSelected] = useState<Map<string, FusionCandidate>>(new Map())
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [errMsg, setErrMsg] = useState('')
  const logRef = useRef<HTMLPreElement>(null)

  const lockedSet = useMemo(() => new Set(existingTopic?.paperIds ?? []), [existingTopic])
  const presetIds = useMemo(() => preset?.ids ?? [], [preset])
  const presetKey = presetIds.join(',')
  const [filling, setFilling] = useState(false)
  const [fillErr, setFillErr] = useState('')
  // 已自動加入選取的論文：使用者之後取消勾選，不會被再加回來
  const autoAdded = useRef<Set<string>>(new Set())
  // 這次視窗內已送出過筆記工作的論文：失敗後不自動重送，避免一直重試
  const attempted = useRef<Set<string>>(new Set())
  const doneTracked = useRef<string | null>(null)

  useEffect(() => {
    if (!open) return
    setErrMsg('')
    setFillErr('')
    autoAdded.current = new Set()
    attempted.current = new Set()
    if (existingTopic) {
      setQuestion(existingTopic.question || existingTopic.name)
      setTitle(existingTopic.name)
      setAppliedQuery(existingTopic.question || existingTopic.name)
    } else if (preset) {
      setQuestion(preset.question)
      setTitle('')
      setSearchText(preset.question)
      setAppliedQuery(preset.question)
    } else {
      setQuestion('')
      setTitle('')
      setAppliedQuery('')
    }
    setSelected(new Map())
    setActiveJobId(null)
    setFilling(presetKey ? fillFlag.get(presetKey) : false)
  }, [open, existingTopic, preset, presetKey])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !activeJobId) onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, activeJobId, onClose])

  const modelsQ = useQuery({
    queryKey: ['note-models'],
    queryFn: getNoteModels,
    enabled: open,
    staleTime: 60_000,
  })

  useEffect(() => {
    if (!model && modelsQ.data?.defaults?.chat) {
      setModel(modelsQ.data.defaults.chat)
    }
  }, [model, modelsQ.data])

  const readyQ = useQuery({
    queryKey: ['fusion-readiness', presetKey],
    queryFn: () => getFusionReadiness(presetIds),
    enabled: open && presetIds.length > 0,
    refetchInterval: (q) => (q.state.data?.items.some((x) => noteState(x).tone === 'run') ? 3000 : false),
  })
  const readyItems = useMemo(() => readyQ.data?.items ?? [], [readyQ.data])
  const missingItems = useMemo(() => readyItems.filter((x) => !x.ready), [readyItems])
  const anyNoteRunning = readyItems.some((x) => noteState(x).tone === 'run')

  // 有筆記的帶入論文自動勾選（含剛補好的）
  useEffect(() => {
    if (!open) return
    const fresh = readyItems.filter((x) => x.ready && !autoAdded.current.has(x.id) && !lockedSet.has(x.id))
    if (fresh.length === 0) return
    fresh.forEach((x) => autoAdded.current.add(x.id))
    setSelected((prev) => {
      const next = new Map(prev)
      for (const x of fresh) if (next.size < (isAugment ? 10 : COMPARE_MAX)) next.set(x.id, x)
      return next
    })
  }, [open, isAugment, readyItems, lockedSet])

  const noteM = useMutation({
    mutationFn: (item: FusionReadinessItem) => {
      const d = modelsQ.data?.defaults
      if (!d) throw new Error('GCC 模型清單尚未取得，暫時無法生成筆記。')
      attempted.current.add(item.id)
      return startPaperNote(item.conf, item.pid, d)
    },
    onSuccess: (job, item) => {
      track('note_fill_start', { paper: item.id })
      setFillErr('')
      // 先在快取標成進行中，避免清單還沒重抓就送出下一篇（後端一次只跑一個工作）
      qc.setQueryData<FusionReadiness>(['fusion-readiness', presetKey], (cur) => cur && {
        ...cur,
        items: cur.items.map((x) => (x.id === item.id
          ? { ...x, note_job: { id: job.id, status: job.status, error: job.error, cancel_requested: job.cancel_requested } }
          : x)),
      })
      void readyQ.refetch()
    },
    onError: (e: unknown) => {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      setFillErr(msg || (e as Error)?.message || '筆記工作啟動失敗，請稍後再試。')
      setFilling(false)
      fillFlag.set(presetKey, false)
    },
  })

  // 一次只能跑一個工作：前一篇做完才送下一篇；全部有筆記或都試過一次就停
  useEffect(() => {
    if (!open || !filling || !readyQ.data || readyQ.isFetching || noteM.isPending || anyNoteRunning || !modelsQ.data) return
    const next = missingItems.find((x) => !attempted.current.has(x.id) && noteState(x).tone !== 'run')
    if (next) { noteM.mutate(next); return }
    setFilling(false)
    fillFlag.set(presetKey, false)
  }, [open, filling, readyQ.isFetching, noteM, anyNoteRunning, missingItems, modelsQ.data, presetKey])

  const startFill = () => {
    attempted.current = new Set()
    setFillErr('')
    setFilling(true)
    fillFlag.set(presetKey, true)
  }
  const stopFill = () => {
    setFilling(false)
    fillFlag.set(presetKey, false)
  }

  const candQ = useQuery({
    queryKey: ['fusion-candidates', appliedQuery],
    queryFn: () => getFusionCandidates(appliedQuery, '', 50),
    enabled: open,
    staleTime: 30_000,
  })

  const jobQ = useQuery({
    queryKey: ['job', activeJobId],
    queryFn: () => getJob(activeJobId!),
    enabled: !!activeJobId,
    refetchInterval: (q) => (q.state.data && !RUNNING.has(q.state.data.status) ? false : 1500),
  })
  const job: Job | undefined = jobQ.data

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [job?.log])

  useEffect(() => {
    if (!job || job.status !== 'done' || !job.result_topic_id) return
    if (doneTracked.current !== job.id) { doneTracked.current = job.id; track('fusion_done', { augment: isAugment }) }
    qc.invalidateQueries({ queryKey: ['ktopics'] })
    qc.invalidateQueries({ queryKey: ['kareas'] })
    qc.invalidateQueries({ queryKey: ['topic', job.result_topic_id] })
    qc.invalidateQueries({ queryKey: ['concept-pages'] })
    qc.invalidateQueries({ queryKey: ['note-index'] })
    const timer = setTimeout(() => {
      onClose()
      nav(topicHref(job.result_topic_id!))
    }, 650)
    return () => clearTimeout(timer)
  }, [job, qc, nav, onClose])

  const startM = useMutation({
    mutationFn: async () => {
      const ids = [...selected.keys()]
      if (isAugment && existingTopic) {
        return augmentTopic(existingTopic.id, {
          add_paper_ids: ids,
          question: question.trim() || undefined,
          model: model || undefined,
        })
      }
      return startFusion({
        question: question.trim(),
        paper_ids: ids,
        title: title.trim() || undefined,
        model: model || undefined,
      })
    },
    onSuccess: (j) => {
      setErrMsg('')
      track(isAugment ? 'fusion_augment_start' : 'fusion_start', { n: selected.size, from_compare: presetIds.length > 0 })
      fillFlag.set(presetKey, false)
      setActiveJobId(j.id)
      qc.setQueryData(['job', j.id], j)
    },
    onError: (e: unknown) => {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      setErrMsg(msg || '啟動筆記融合失敗，請稍後再試。')
    },
  })

  const cancelM = useMutation({
    mutationFn: () => cancelJob(activeJobId!),
    onSuccess: () => jobQ.refetch(),
  })

  if (!open) return null

  const togglePaper = (item: FusionCandidate) => {
    if (lockedSet.has(item.id)) return
    setSelected((prev) => {
      const next = new Map(prev)
      if (next.has(item.id)) next.delete(item.id)
      else if (next.size < (isAugment ? 10 : 15)) next.set(item.id, item)
      return next
    })
  }

  const canSubmit = !activeJobId
    && question.trim().length >= 2
    && selected.size >= (isAugment ? 1 : COMPARE_MIN)
    && !startM.isPending
    && !anyNoteRunning
    && !noteM.isPending

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="fusion-modal-title">
      <div className="panel modal-card fusion-modal">
        <header className="modal-head">
          <div>
            <h2 id="fusion-modal-title">{isAugment ? `加入新論文：${existingTopic?.name}` : preset ? '比較引用論文' : '比較論文（問題融合）'}</h2>
            <p className="dim">
              {isAugment
                ? `既有 ${lockedSet.size} 篇會保留。勾選要加入的新論文，系統會重新整理概念，並記下結論有沒有改變。`
                : '寫下要回答的問題，選 2–15 篇有深度筆記的論文。完成後可以看到：各篇的資料集、指標與結果並排的比較表，哪些結論互相支持或衝突，以及每項主張在原文的位置。'}
            </p>
          </div>
          <button className="icon-btn" onClick={onClose} disabled={!!(job && RUNNING.has(job.status))} aria-label="關閉">
            <X size={18} />
          </button>
        </header>

        {!activeJobId ? (
          <div className="fusion-form">
            {presetIds.length > 0 && (
              <section className="fusion-ready" aria-label="帶入論文的筆記狀態">
                <div className="fusion-ready-head">
                  {readyQ.isLoading ? <Spinner label="檢查筆記狀態…" /> : readyQ.error ? (
                    <span className="err-inline">無法取得筆記狀態，請重新整理。</span>
                  ) : (
                    <span>
                      {isAugment ? '建議加入' : '從問答帶入'} <b>{readyItems.length}</b> 篇：
                      <b className="fr-ok">{readyItems.length - missingItems.length} 篇已就緒</b>
                      {missingItems.length > 0 && <>、<b className="fr-todo">{missingItems.length} 篇待補筆記</b></>}
                    </span>
                  )}
                  {missingItems.length > 0 && (filling ? (
                    <button type="button" className="btn btn-ghost btn-sm" onClick={stopFill}>
                      <StopCircle size={14} />做完這篇就停
                    </button>
                  ) : (
                    <button type="button" className="btn btn-sm" disabled={!modelsQ.data || noteM.isPending} onClick={startFill}>
                      <NotePencil size={14} />{anyNoteRunning ? '這篇做完後繼續補' : `補齊缺少的筆記（${missingItems.length} 篇）`}
                    </button>
                  ))}
                </div>
                {missingItems.length > 0 && (
                  <ul className="fusion-ready-list">
                    {missingItems.map((x) => {
                      const st = noteState(x)
                      return (
                        <li key={x.id} className={`fr-${st.tone}`}>
                          {st.tone === 'run' ? <span className="spinner" aria-hidden /> :
                           st.tone === 'bad' ? <XCircle size={16} weight="fill" aria-hidden /> :
                           <Circle size={16} aria-hidden />}
                          <span className="fr-title">{x.title_zh || x.title}</span>
                          <span className="tag">{x.venue}</span>
                          <span className="fr-state">{st.label}</span>
                        </li>
                      )
                    })}
                  </ul>
                )}
                {missingItems.length > 0 && !filling && !anyNoteRunning && (
                  <p className="dim fr-help">
                    每篇筆記約需數分鐘，一次生成一篇。可以先用已就緒的論文比較；關掉視窗或重新整理後，進行中的筆記會繼續做。
                  </p>
                )}
                {modelsQ.isError && missingItems.length > 0 && (
                  <p className="dim fr-help">GCC 目前未連線，暫時無法生成筆記；已就緒的論文仍可比較。</p>
                )}
                {(readyQ.data?.not_found.length ?? 0) > 0 && (
                  <p className="dim fr-help">有 {readyQ.data!.not_found.length} 篇不在論文庫中，已略過。</p>
                )}
                {(preset?.dropped ?? 0) > 0 && (
                  <p className="dim fr-help">回答引用了超過 {COMPARE_MAX} 篇，只帶入前 {COMPARE_MAX} 篇。</p>
                )}
                {fillErr && <div className="err-inline">{fillErr}</div>}
              </section>
            )}
            <label className="field">
              <span>研究問題（驅動比較維度與整合觀點）</span>
              <textarea
                className="input fusion-textarea"
                rows={2}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="例如：小模型 Agent 應如何兼顧長期記憶檢索與證據利用？"
              />
            </label>

            {!isAugment && (
              <div className="fusion-examples">
                {EXAMPLE_QUESTIONS.map((ex) => (
                  <button
                    key={ex}
                    type="button"
                    className="chip-btn"
                    onClick={() => {
                      setQuestion(ex)
                      setSearchText(ex)
                      setAppliedQuery(ex)
                    }}
                  >
                    {ex.slice(0, 24)}…
                  </button>
                ))}
              </div>
            )}

            <div className="fusion-row-2">
              {!isAugment && (
                <label className="field">
                  <span>自訂整合標題（可留空由系統命名）</span>
                  <input
                    className="input"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    placeholder="例如：長期對話記憶：檢索、重建與證據利用"
                  />
                </label>
              )}
              <label className="field">
                <span>GCC 推理模型</span>
                <select className="input" value={model} onChange={(e) => setModel(e.target.value)}>
                  {modelsQ.data?.chat?.length ? (
                    modelsQ.data.chat.map((m) => (
                      <option key={m.id} value={m.id}>{modelDisplayName(m.id)}</option>
                    ))
                  ) : (
                    <option value="lmstudio:qwen3.8-27b">{modelDisplayName('lmstudio:qwen3.8-27b')}</option>
                  )}
                </select>
              </label>
            </div>

            <div className="fusion-picker">
              <div className="fusion-picker-bar">
                <div className="input-icon" style={{ flex: 1 }}>
                  <MagnifyingGlass size={16} />
                  <input
                    className="input"
                    type="search"
                    value={searchText}
                    onChange={(e) => setSearchText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault()
                        setAppliedQuery(searchText.trim())
                      }
                    }}
                    placeholder="搜尋論文標題、摘要或技術關鍵字…"
                  />
                </div>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setAppliedQuery(searchText.trim())}
                >
                  搜尋
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={!question.trim()}
                  onClick={() => {
                    setSearchText(question.trim())
                    setAppliedQuery(question.trim())
                  }}
                >
                  <Sparkle size={14} />依問題推薦
                </button>
              </div>

              <div className="fusion-selected-bar">
                <span>
                  已選 <b>{selected.size}</b> 篇
                  {isAugment ? `（加上既有 ${lockedSet.size} 篇，上限新增 10 篇）` : `（需 ${COMPARE_MIN}–${COMPARE_MAX} 篇）`}
                </span>
                {!isAugment && selected.size < COMPARE_MIN && (
                  <span className="fusion-hint">再選 {COMPARE_MIN - selected.size} 篇才能比較</span>
                )}
                {!isAugment && selected.size >= COMPARE_MAX && (
                  <span className="fusion-hint">已達上限 {COMPARE_MAX} 篇，請縮小範圍</span>
                )}
                {selected.size > 0 && (
                  <button type="button" className="btn btn-quiet btn-sm" onClick={() => setSelected(new Map())}>
                    清空已選
                  </button>
                )}
              </div>

              {selected.size > 0 && (
                <div className="fusion-selected-chips">
                  {[...selected.values()].map((p) => (
                    <button key={p.id} type="button" className="sel-chip" onClick={() => togglePaper(p)}>
                      <span>{p.title_zh || p.title}</span>
                      <X size={12} />
                    </button>
                  ))}
                </div>
              )}

              <div className="fusion-cand-list">
                {candQ.isLoading && <div style={{ padding: 16 }}><Spinner /></div>}
                {candQ.data?.items.map((item) => {
                  const locked = lockedSet.has(item.id)
                  const checked = selected.has(item.id)
                  return (
                    <label
                      key={item.id}
                      className={`fusion-cand${checked ? ' on' : ''}${locked ? ' locked' : ''}`}
                    >
                      <input
                        type="checkbox"
                        checked={checked || locked}
                        disabled={locked}
                        onChange={() => togglePaper(item)}
                      />
                      <div className="fusion-cand-main">
                        <div className="fusion-cand-title">
                          <span>{item.title_zh || item.title}</span>
                          {locked && <span className="tag">已包含</span>}
                          <span className="tag">{item.venue}</span>
                          {item.has_claims && <span className="tag tag-agent">已抽主張</span>}
                        </div>
                        {item.title_zh && <div className="dim" style={{ fontSize: 12 }}>{item.title}</div>}
                        {item.excerpt && <p className="fusion-cand-ex">{item.excerpt}</p>}
                      </div>
                    </label>
                  )
                })}
              </div>
            </div>

            {errMsg && <div className="err-inline">{errMsg}</div>}

            <footer className="modal-foot">
              {anyNoteRunning && <span className="fusion-hint">筆記生成中，完成後才能開始比較</span>}
              <button type="button" className="btn btn-ghost" onClick={onClose}>取消</button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!canSubmit}
                onClick={() => startM.mutate()}
              >
                {startM.isPending ? '啟動中…' : isAugment ? `加入並更新結論（+${selected.size} 篇）` : `比較所選論文（${selected.size} 篇）`}
              </button>
            </footer>
          </div>
        ) : (
          <div className="fusion-progress">
            <div className="fusion-steps">
              {(job?.steps ?? []).map((s) => (
                <div key={s.key} className={`fusion-step st-${s.status}`}>
                  {s.status === 'running' ? <span className="spinner" aria-hidden /> :
                   s.status === 'done' ? <CheckCircle size={18} weight="fill" className="st-ok" /> :
                   s.status === 'failed' ? <XCircle size={18} weight="fill" className="st-bad" /> :
                   <Circle size={18} className="st-muted" />}
                  <span>{s.label}</span>
                </div>
              ))}
            </div>
            {job?.error && <div className="err-inline">{job.error}</div>}
            <pre ref={logRef} className="fusion-log">{(job?.log ?? ['正在排程融合工作…']).join('\n')}</pre>
            <footer className="modal-foot">
              {job && RUNNING.has(job.status) && (
                <button
                  type="button"
                  className="btn btn-ghost"
                  disabled={cancelM.isPending}
                  onClick={() => cancelM.mutate()}
                >
                  <StopCircle size={16} />停止工作
                </button>
              )}
              {job?.status === 'done' && job.result_topic_id && (
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    onClose()
                    nav(topicHref(job.result_topic_id!))
                  }}
                >
                  開啟融合結果
                </button>
              )}
              {job && !RUNNING.has(job.status) && job.status !== 'done' && (
                <button type="button" className="btn btn-ghost" onClick={() => setActiveJobId(null)}>
                  返回調整
                </button>
              )}
            </footer>
          </div>
        )}
      </div>
    </div>
  )
}
