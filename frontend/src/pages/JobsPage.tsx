import { useMutation, useQuery } from '@tanstack/react-query'
import { ArrowClockwise, ArrowRight, ListChecks, StopCircle } from '@phosphor-icons/react'
import { Link } from 'react-router-dom'
import { cancelJob, listJobs } from '../api/client'
import { Empty, ErrorState, Spinner } from '../components/ui'
import { noteProgressLabel } from '../jobProgress'
import type { Job } from '../types'

const STATUS = {
  queued: { label: '排隊中', style: 'tag-acc' },
  running: { label: '進行中', style: 'tag-acc' },
  done: { label: '已完成', style: 'tag-ok' },
  failed: { label: '失敗', style: 'tag-bad' },
  cancelled: { label: '已取消', style: '' },
}

const dateFormat = new Intl.DateTimeFormat('zh-TW', { dateStyle: 'short', timeStyle: 'short' })
const active = (job: Job) => job.status === 'queued' || job.status === 'running'

function destination(job: Job) {
  if (job.result_paper) {
    return { label: '開啟論文', to: `/paper/${encodeURIComponent(job.result_paper.conf)}/${encodeURIComponent(job.result_paper.id)}` }
  }
  if (job.paper) {
    const split = job.paper.indexOf(':')
    return { label: '開啟論文', to: `/paper/${encodeURIComponent(job.paper.slice(0, split))}/${encodeURIComponent(job.paper.slice(split + 1))}` }
  }
  if (job.kind === 'paper_import') return { label: '共享收藏', to: '/library' }
  if (job.kind === 'fusion') {
    return { label: '主題整合', to: job.result_topic_id ? `/topics/${encodeURIComponent(job.result_topic_id)}` : '/topics' }
  }
  return { label: '查看匯入記錄', to: `/venues?job=${encodeURIComponent(job.id)}` }
}

function JobRow({ job, refresh }: { job: Job; refresh: () => void }) {
  const cancel = useMutation({ mutationFn: () => cancelJob(job.id), onSuccess: refresh })
  const status = STATUS[job.status]
  const link = destination(job)
  const progress = job.cancel_requested && !job.note_progress
    ? '正在取消…'
    : job.note_progress ? noteProgressLabel(job) : job.steps.find((step) => step.status === 'running')?.label
  const kind = job.paper ? '深度筆記'
    : job.kind === 'paper_import' ? '論文收錄'
      : job.kind === 'fusion' ? '主題整合' : '會議匯入'

  return (
    <li className="jobs-row">
      <div className="jobs-info">
        <div className="jobs-meta">
          <span className={`tag ${status.style}`}>{job.cancel_requested ? '正在取消' : status.label}</span>
          <span>{kind}</span>
          <time dateTime={job.created}>{dateFormat.format(new Date(job.created))}</time>
        </div>
        <h3>{job.result_paper?.title ?? job.label}</h3>
        {active(job) && progress && <p className="helper">{progress}</p>}
        {job.status === 'failed' && job.error && <p className="field-err">{job.error}</p>}
        {cancel.isError && <p className="field-err" role="alert">取消請求未成功，請重新整理後再試。</p>}
      </div>
      <div className="job-actions">
        {active(job) && (
          <button type="button" className="btn btn-ghost btn-sm"
            disabled={cancel.isPending || cancel.isSuccess || job.cancel_requested}
            onClick={() => cancel.mutate()}>
            <StopCircle size={16} />{cancel.isPending || cancel.isSuccess || job.cancel_requested ? '正在取消' : '取消工作'}
          </button>
        )}
        <Link className="btn btn-quiet btn-sm" to={link.to}>{link.label}<ArrowRight size={14} /></Link>
      </div>
    </li>
  )
}

export default function JobsPage() {
  const jobs = useQuery({ queryKey: ['jobs'], queryFn: listJobs, refetchInterval: 2000, retry: false })
  const current = jobs.data?.filter(active) ?? []
  const history = jobs.data?.filter((job) => !active(job)) ?? []
  const sections = [
    { title: '進行中', rows: current, empty: '目前沒有進行中的工作' },
    { title: '最近工作', rows: history, empty: '尚無工作紀錄' },
  ]

  return (
    <div className="page">
      <header className="page-head head-row">
        <div>
          <h1>進度中心</h1>
          <p>查看深度筆記、論文收錄、主題整合與會議匯入的進度。</p>
        </div>
        <button type="button" className="btn btn-ghost" disabled={jobs.isFetching} onClick={() => void jobs.refetch()}>
          <ArrowClockwise size={16} />重新整理
        </button>
      </header>
      {jobs.isPending && <Spinner />}
      {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
      {jobs.data && sections.map(({ title, rows, empty }) => (
        <section key={title} className="jobs-section" aria-label={title}>
          <h2 className="section-title">{title}</h2>
          {rows.length ? (
            <ul className="panel jobs-list">
              {rows.map((job) => <JobRow key={job.id} job={job} refresh={() => void jobs.refetch()} />)}
            </ul>
          ) : <div className="panel"><Empty icon={<ListChecks size={22} />} title={empty} /></div>}
        </section>
      ))}
    </div>
  )
}
