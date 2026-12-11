import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  CheckCircle, Circle, MagnifyingGlass, Sparkle, StopCircle, X, XCircle,
} from '@phosphor-icons/react'
import {
  augmentTopic, cancelJob, getFusionCandidates, getJob, getNoteModels, startFusion, topicHref,
} from '../api/client'
import { modelDisplayName } from '../modelName'
import type { FusionCandidate, Job } from '../types'
import { Spinner } from './ui'

const EXAMPLE_QUESTIONS = [
  '長期對話 Agent 記憶系統如何在檢索精度、片段重建與證據利用之間取捨？',
  '小模型 Multi-Agent 在推理與規劃任務中，辯論、路由與驗證機制各有什麼代價？',
  'KV Cache 壓縮與稀疏注意力在不損失長上下文推理能力下的適用邊界為何？',
]

const RUNNING = new Set(['queued', 'running'])

type Props = {
  open: boolean
  onClose: () => void
  existingTopic?: {
    id: string
    name: string
    question: string
    paperIds: string[]
  }
}

export default function FusionBuilder({ open, onClose, existingTopic }: Props) {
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

  useEffect(() => {
    if (!open) return
    setErrMsg('')
    if (existingTopic) {
      setQuestion(existingTopic.question || existingTopic.name)
      setTitle(existingTopic.name)
      setAppliedQuery(existingTopic.question || existingTopic.name)
    } else {
      setQuestion('')
      setTitle('')
      setAppliedQuery('')
    }
    setSelected(new Map())
    setActiveJobId(null)
  }, [open, existingTopic])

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
    && selected.size >= (isAugment ? 1 : 2)
    && !startM.isPending

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="fusion-modal-title">
      <div className="panel modal-card fusion-modal">
        <header className="modal-head">
          <div>
            <h2 id="fusion-modal-title">{isAugment ? `增量加入新筆記：${existingTopic?.name}` : '問題導向筆記融合（Synthesis v2）'}</h2>
            <p className="dim">
              {isAugment
                ? `既有 ${lockedSet.size} 篇將保留，勾選欲併入的新筆記；系統會重對齊概念詞表並記錄理解如何改變。`
                : '輸入想回答的研究問題，挑選 2–15 篇筆記，產出綜合矩陣、6 類論證關係、權威概念頁與待驗證假說。'}
            </p>
          </div>
          <button className="icon-btn" onClick={onClose} disabled={!!(job && RUNNING.has(job.status))} aria-label="關閉">
            <X size={18} />
          </button>
        </header>

        {!activeJobId ? (
          <div className="fusion-form">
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
                  {isAugment ? `（加上既有 ${lockedSet.size} 篇，上限新增 10 篇）` : '（需 2–15 篇）'}
                </span>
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
              <button type="button" className="btn btn-ghost" onClick={onClose}>取消</button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!canSubmit}
                onClick={() => startM.mutate()}
              >
                {startM.isPending ? '啟動中…' : isAugment ? `開始增量融合（+${selected.size} 篇）` : `開始四層融合（${selected.size} 篇）`}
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
