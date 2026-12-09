import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowClockwise, ArrowRight, CaretDown, CheckCircle, Circle, StopCircle, WarningCircle, XCircle,
} from '@phosphor-icons/react'
import { cancelJob, getJob, resumeVenue } from '../api/client'
import type { Job, JobStep } from '../types'
import { ErrorState, Spinner } from './ui'

const RUNNING = new Set(['queued', 'running'])

function duration(a: string | null, b: string | null) {
  if (!a) return ''
  const s = Math.max(0, Math.round(((b ? Date.parse(b) : Date.now()) - Date.parse(a)) / 1000))
  if (s < 60) return `${s} 秒`
  if (s < 3600) return `${Math.floor(s / 60)} 分 ${s % 60} 秒`
  return `${Math.floor(s / 3600)} 小時 ${Math.floor((s % 3600) / 60)} 分`
}

function StepIcon({ s }: { s: JobStep['status'] }) {
  if (s === 'running') return <span className="spinner" aria-hidden />
  if (s === 'done') return <CheckCircle size={18} weight="fill" className="st-ok" />
  if (s === 'skipped') return <CheckCircle size={18} className="st-muted" />
  if (s === 'failed') return <XCircle size={18} weight="fill" className="st-bad" />
  return <Circle size={18} className="st-muted" />
}

const STATUS_TEXT: Record<string, string> = {
  pending: '等待中', running: '進行中', done: '完成', failed: '失敗', skipped: '沿用上次結果',
}

const detail = (e: unknown) =>
  (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? '操作失敗，請稍後再試。'

export default function JobProgress({ jobId, onJobChange, onClose }: {
  jobId: string; onJobChange?: (id: string) => void; onClose?: () => void
}) {
  const qc = useQueryClient()
  const [showLog, setShowLog] = useState(false)
  const logRef = useRef<HTMLPreElement>(null)

  const q = useQuery({
    queryKey: ['job', jobId], queryFn: () => getJob(jobId),
    refetchInterval: (query) => (query.state.data && !RUNNING.has(query.state.data.status) ? false : 2000),
  })
  const job: Job | undefined = q.data
  const running = job ? RUNNING.has(job.status) : false

  // 狀態一變就刷新會議清單;成功時讓其他頁面重新抓資料
  const prev = useRef<string | undefined>()
  useEffect(() => {
    if (!job || prev.current === job.status) return
    qc.invalidateQueries({ queryKey: ['venues'] })
    if (prev.current && RUNNING.has(prev.current) && job.status === 'done') {
      for (const k of ['facets', 'stats', 'map', 'browse', 'search', 'ask', 'tree', 'concepts'])
        qc.invalidateQueries({ queryKey: [k] })
    }
    prev.current = job.status
  }, [job, qc])

  // 失敗時自動展開記錄
  useEffect(() => { if (job?.status === 'failed') setShowLog(true) }, [job?.status])
  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [job?.log, showLog])

  const cancelM = useMutation({ mutationFn: () => cancelJob(jobId), onSuccess: () => q.refetch() })
  const resumeM = useMutation({
    mutationFn: () => resumeVenue(job!.venue),
    onSuccess: (d) => {
      qc.setQueryData(['job', d.job.id], d.job)
      qc.invalidateQueries({ queryKey: ['venues'] })
      onJobChange?.(d.job.id)
    },
  })

  if (q.isLoading) return <div className="panel job"><Spinner /></div>
  if (q.error || !job) return <ErrorState error={q.error ?? '找不到這個工作'} onRetry={() => q.refetch()} />

  const doneSteps = job.steps.filter((s) => s.status === 'done' || s.status === 'skipped').length
  const current = job.steps.find((s) => s.status === 'running')

  return (
    <section className="panel job fade-in" aria-label={`${job.label} 匯入進度`}>
      <header className="job-head">
        <div>
          <h2>{job.label}</h2>
          <p className="job-sub" aria-live="polite">
            {job.status === 'running' && <>正在{current?.label ?? '準備'}…已完成 {doneSteps}/{job.steps.length} 步</>}
            {job.status === 'queued' && '排隊中…'}
            {job.status === 'done' && <>匯入完成，耗時 {duration(job.started, job.ended)}</>}
            {job.status === 'failed' && '匯入失敗'}
            {job.status === 'cancelled' && '已取消'}
          </p>
        </div>
        <div className="job-actions">
          {running && (
            <button className="btn btn-ghost btn-sm" disabled={cancelM.isPending}
              onClick={() => { if (window.confirm(`確定要取消「${job.label}」的匯入?已完成的步驟會保留，之後可以續跑。`)) cancelM.mutate() }}>
              <StopCircle size={16} />取消匯入
            </button>
          )}
          {(job.status === 'failed' || job.status === 'cancelled') && (
            <button className="btn btn-primary btn-sm" disabled={resumeM.isPending} onClick={() => resumeM.mutate()}>
              <ArrowClockwise size={16} />從中斷處續跑
            </button>
          )}
          {job.status === 'done' && (
            <Link className="btn btn-primary btn-sm" to={`/browse?confs=${encodeURIComponent(job.label)}`}>
              瀏覽論文<ArrowRight size={14} />
            </Link>
          )}
          {onClose && !running && <button className="btn btn-quiet btn-sm" onClick={onClose}>關閉</button>}
        </div>
      </header>

      {job.error && (
        <div className="form-err" role="alert" style={{ marginBottom: 16 }}>
          <WarningCircle size={16} style={{ flexShrink: 0 }} />{job.error}
        </div>
      )}
      {(cancelM.error || resumeM.error) && (
        <div className="form-err" role="alert" style={{ marginBottom: 16 }}>
          <WarningCircle size={16} />
          {detail(cancelM.error ?? resumeM.error)}
        </div>
      )}

      <ol className="steps">
        {job.steps.map((s) => (
          <li key={s.key} className={`step step-${s.status}`}>
            <StepIcon s={s.status} />
            <span className="step-label">{s.label}</span>
            <span className="step-meta">
              {s.status === 'running' ? duration(s.started, null)
                : s.status === 'done' ? duration(s.started, s.ended)
                : STATUS_TEXT[s.status]}
            </span>
          </li>
        ))}
      </ol>

      <button className="fgroup-head log-toggle" aria-expanded={showLog} onClick={() => setShowLog(!showLog)}>
        執行記錄 <CaretDown size={14} style={{ marginLeft: 'auto' }} />
      </button>
      {showLog && (
        <pre className="log" ref={logRef} tabIndex={0} aria-label="執行記錄">
          {(job.log ?? []).join('\n') || '尚無輸出'}
        </pre>
      )}
    </section>
  )
}
