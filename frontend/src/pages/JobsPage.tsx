import { useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { ArrowClockwise, ArrowRight, ListChecks, StopCircle } from '@phosphor-icons/react'
import { Link } from 'react-router-dom'
import { cancelJob, getConferenceScope, getJob, getNoteModels, listBatchConferences, listBatchInputs, listGccJobs, listJobs, pauseStandaloneBatch, startConferenceBatch, updateNoteBatch } from '../api/client'
import FacetGroup from '../components/FacetGroup'
import NoteModelSelect from '../components/NoteModelSelect'
import { Empty, ErrorState, Spinner, errMsg } from '../components/ui'
import { noteProgressLabel } from '../jobProgress'
import { modelDisplayName } from '../modelName'
import type { BatchConference, BatchSettings, ConferenceScope, GccJob, Job, StandaloneBatch } from '../types'
import { AutoCrumbs } from '../components/Crumbs'
import NoteDemand from '../components/NoteDemand'

const STATUS = {
  queued: { label: '排隊中', style: 'tag-acc' },
  running: { label: '進行中', style: 'tag-acc' },
  done: { label: '已完成', style: 'tag-ok' },
  partial: { label: '部分完成', style: 'tag-hl' },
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

function JobRow({ job, refresh, maxSize }: { job: Job; refresh: () => Promise<void>; maxSize: number }) {
  const cancel = useMutation({ mutationFn: () => cancelJob(job.id), onSuccess: refresh })
  const status = STATUS[job.status]
  const link = job.batch ? null : destination(job)
  const progress = job.cancel_requested && !job.note_progress
    ? '正在取消…'
    : job.note_progress ? noteProgressLabel(job) : job.steps.find((step) => step.status === 'running')?.label
  const kind = job.batch ? '批次筆記' : job.paper ? '深度筆記'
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
        {job.batch && <BatchDetails job={job} refresh={refresh} maxSize={maxSize} />}
        {active(job) && !job.batch && progress && <p className="helper">{progress}</p>}
        {(job.status === 'failed' || job.status === 'partial') && job.error && <p className="field-err">{job.error}</p>}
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
        {link && <Link className="btn btn-quiet btn-sm" to={link.to}>{link.label}<ArrowRight size={14} /></Link>}
      </div>
    </li>
  )
}

function validSize(value: string, max: number) {
  const size = Number(value)
  return Number.isInteger(size) && size >= 1 && size <= max
}

const TYPE_LABELS: Record<string, string> = {
  oral: '口頭報告', poster: '海報', spotlight: '焦點報告', workshop: '工作坊',
  main: '主會議', demos: '系統展示', industry: '產業論文', tutorials: '教學',
  conference: '正式會議',
}

function BatchDetails({ job, refresh, maxSize }: { job: Job; refresh: () => Promise<void>; maxSize: number }) {
  const batch = job.batch!
  const progress = job.batch_progress
  const [editedSize, setEditedSize] = useState<string | null>(null)
  const [showLog, setShowLog] = useState(false)
  const size = editedSize ?? String(batch.size)
  const running = active(job)
  const log = useQuery({
    queryKey: ['job', job.id], queryFn: () => getJob(job.id), enabled: showLog,
    refetchInterval: showLog && running ? 2000 : false,
  })
  const update = useMutation({
    mutationFn: (changes: Partial<BatchSettings>) => updateNoteBatch(job.id, changes),
    onSuccess: async (_, changes) => {
      await refresh()
      if (changes.size !== undefined) setEditedSize(null)
    },
  })

  return (
    <>
      {job.batch_conference && (
        <p className="helper">
          {job.batch_conference.ai_only ? 'AI 相關的待生成論文' : '待生成論文'}
          {job.batch_conference.paper_type && ` · ${TYPE_LABELS[job.batch_conference.paper_type] ?? job.batch_conference.paper_type}`}
          {job.batch_conference.topic && ` · ${job.batch_conference.topic}`}
          {Boolean(job.batch_conference.tech_tags?.length) && ` · ${job.batch_conference.tech_tags?.join('、')}`}
          {job.batch_conference.limit != null && ` · 上限 ${job.batch_conference.limit} 篇`}
        </p>
      )}
      {job.models && (
        <p className="helper">文字模型 {modelDisplayName(job.models.chat)} · 圖表模型 {modelDisplayName(job.models.vision)}</p>
      )}
      {progress && (
        <p className="helper">
          完成 {progress.completed} / {progress.total} 篇 · 失敗 {progress.failed} 篇 · 處理中 {progress.running} 篇
        </p>
      )}
      {running && batch.paused && (
        <p className="helper">{!progress || progress.running ? '暫停排程中，已開始的論文會先跑完。' : '已暫停派送。'}</p>
      )}
      {running && progress?.waiting_for_network && <p className="helper">等待網路恢復</p>}
      {running && !job.cancel_requested && (
        <form className="batch-controls" onSubmit={(event) => {
          event.preventDefault()
          if (validSize(size, maxSize)) update.mutate({ size: Number(size) })
        }}>
          <label className="field">
            <span>並行篇數</span>
            <input className="input" type="number" min={1} max={maxSize} value={size} required
              onChange={(event) => setEditedSize(event.target.value)} disabled={update.isPending} />
          </label>
          <button className="btn btn-ghost btn-sm" disabled={update.isPending || !validSize(size, maxSize) || Number(size) === batch.size}>
            套用
          </button>
          <button className="btn btn-ghost btn-sm" type="button" disabled={update.isPending}
            onClick={() => update.mutate({ paused: !batch.paused })}>
            {batch.paused ? '繼續派送' : '暫停派送'}
          </button>
        </form>
      )}
      {update.isError && <p className="field-err" role="alert">{errMsg(update.error)}</p>}
      <button className="btn btn-quiet btn-sm" type="button" aria-expanded={showLog}
        onClick={() => setShowLog(!showLog)}>{showLog ? '收起日誌' : '查看日誌'}</button>
      {showLog && (log.isPending ? <Spinner /> : log.isError
        ? <p className="field-err">{errMsg(log.error)}</p>
        : <pre className="batch-log">{log.data?.log?.join('\n') || '尚無執行記錄'}</pre>)}
    </>
  )
}

const paperCount = new Intl.NumberFormat('zh-TW')
const initialScope: ConferenceScope & { limit: string } = {
  ai_only: false, paper_type: '', topic: '', tech_tags: [], limit: '',
}

function StartBatch({ conferences, occupied, maxSize, blocked, refresh }: {
  conferences: BatchConference[]; occupied: string[]; maxSize: number; blocked: boolean; refresh: () => Promise<void>
}) {
  const [conference, selectConference] = useState('')
  const [conferenceScopes, setConferenceScopes] = useState<Record<string, typeof initialScope>>({})
  const { limit, ...scope } = conferenceScopes[conference] ?? initialScope
  function setScope(changes: Partial<typeof initialScope>) {
    setConferenceScopes((previous) => ({
      ...previous, [conference]: { ...(previous[conference] ?? initialScope), ...changes },
    }))
  }
  const [size, setSize] = useState('4')
  const [chat, setChat] = useState<string>()
  const [vision, setVision] = useState<string>()
  const models = useQuery({ queryKey: ['gcc-note-models'], queryFn: getNoteModels, staleTime: 30_000 })
  const catalog = models.data
  const selected = {
    chat: chat ?? catalog?.defaults.chat ?? '',
    vision: vision ?? catalog?.defaults.vision ?? '',
  }
  const venue = conferences.find((item) => item.key === conference)
  const preview = useQuery({
    queryKey: ['conference-scope', conference, scope], queryFn: () => getConferenceScope(conference, scope),
    enabled: Boolean(venue), refetchInterval: 15_000, retry: false,
    placeholderData: (previous, query) => query?.queryKey[1] === conference ? previous : undefined,
  })
  const hasPreview = Boolean(preview.data) && !preview.isPlaceholderData && !preview.isError
  const pending = hasPreview ? (preview.data?.pending ?? 0) : 0
  const limitValid = !limit || (Number.isSafeInteger(Number(limit)) && Number(limit) >= 1)
  const planned = limitValid && limit ? Math.min(pending, Number(limit)) : pending
  const occupiedHere = occupied.includes(conference)
  const canStart = Boolean(venue) && !blocked && !occupiedHere && planned > 0 && limitValid
    && validSize(size, maxSize) && !models.isError
    && catalog?.chat.some((model) => model.id === selected.chat)
    && catalog.vision.some((model) => model.id === selected.vision)
  const start = useMutation({
    mutationFn: () => startConferenceBatch(conference, Number(size), scope, limit ? Number(limit) : null, selected),
    onSuccess: refresh,
  })
  return (
    <section className="jobs-section" aria-labelledby="batch-create-title">
      <h2 className="section-title" id="batch-create-title">會議筆記批次</h2>
      <form className="panel batch-config" onSubmit={(event) => {
        event.preventDefault()
        if (canStart && !start.isPending) start.mutate()
      }}>
        <div className="batch-config-grid">
          <fieldset>
            <legend>論文範圍</legend>
            <label className="field">
              <span>會議</span>
              <select className="input" value={conference} required
                onChange={(event) => { selectConference(event.target.value); start.reset() }}>
                <option value="" disabled>{conferences.length ? '選擇已匯入的會議' : '尚無已匯入的會議'}</option>
                {conferences.map((item) => <option key={item.key} value={item.key}>{item.label}</option>)}
              </select>
            </label>
            <label className="field">
              <span>選取範圍</span>
              <select className="input" value={scope.ai_only ? 'ai' : 'all'} onChange={(event) => setScope({ ai_only: event.target.value === 'ai' })}>
                <option value="all">全部尚無筆記的論文</option>
                <option value="ai">只選已標記 AI 相關的論文</option>
              </select>
            </label>
            {venue && preview.data && (
              <div className="batch-scope-filters">
                {preview.data.types.length > 0 && (
                  <label className="field">
                    <span>論文類型</span>
                    <select className="input" value={scope.paper_type}
                      onChange={(event) => setScope({ paper_type: event.target.value })}>
                      <option value="">所有類型</option>
                      {preview.data.types.map((type) => <option key={type} value={type}>{TYPE_LABELS[type] ?? type}</option>)}
                    </select>
                  </label>
                )}
                {preview.data.topics.length > 0 && (
                  <label className="field">
                    <span>主題</span>
                    <select className="input" value={scope.topic} onChange={(event) => setScope({ topic: event.target.value })}>
                      <option value="">所有主題</option>
                      {preview.data.topics.map((topic) => <option key={topic}>{topic}</option>)}
                    </select>
                  </label>
                )}
              </div>
            )}
            {venue && preview.data?.tech_tags && (
              preview.data.tech_tags.length ? (
                <FacetGroup key={conference} title="技術標籤（多選須同時符合）" initial={5}
                  items={preview.data.tech_tags} selected={scope.tech_tags}
                  onToggle={(tag) => setScope({
                    tech_tags: scope.tech_tags.includes(tag)
                      ? scope.tech_tags.filter((value) => value !== tag)
                      : [...scope.tech_tags, tag],
                  })} />
              ) : <p className="helper">此會議尚無技術標籤，可用上方的類型或主題篩選。</p>
            )}
            <label className="field">
              <span>本批篇數上限</span>
              <input className="input" type="number" min={1} step={1} value={limit}
                placeholder="留空處理全部符合條件的論文"
                onChange={(event) => setScope({ limit: event.target.value })} />
            </label>
          </fieldset>
          <fieldset>
            <legend>生成設定</legend>
            {catalog && (
              <>
                <NoteModelSelect label="文字模型" models={catalog.chat} value={selected.chat} onChange={setChat} />
                <NoteModelSelect label="圖表模型" models={catalog.vision} value={selected.vision} onChange={setVision} />
              </>
            )}
            {models.isPending && <p className="helper" role="status">正在取得 GCC 可用模型…</p>}
            {models.isError && (
              <p className="field-err" role="alert">{errMsg(models.error)} <button type="button"
                className="btn btn-quiet btn-sm" onClick={() => void models.refetch()}>重新取得模型</button></p>
            )}
            <label className="field">
              <span>並行篇數</span>
              <input className="input" type="number" min={1} max={maxSize} value={size} required
                onChange={(event) => setSize(event.target.value)} />
            </label>
          </fieldset>
        </div>
        <footer className="batch-config-footer">
          <div>
            {venue ? (
              <div className="batch-config-summary" aria-live="polite">
                {hasPreview && <strong>本批將處理 {paperCount.format(planned)} 篇</strong>}
                {!hasPreview && !preview.isError && <span>正在計算符合篩選條件的篇數…</span>}
                <span>共 {paperCount.format(venue.total)} 篇 · 已有筆記 {paperCount.format(venue.total - venue.pending)} 篇</span>
              </div>
            ) : <p className="helper">選擇會議後可查看待生成篇數。</p>}
            {occupiedHere && <p className="helper">此會議已有命令列批次執行中，完成後即可啟動新的批次。</p>}
            {blocked && <p className="helper">目前有進度中心的工作在執行，請等它完成。</p>}
            {venue && hasPreview && !pending && <p className="helper">目前選取的範圍沒有待生成的論文。</p>}
            {venue && preview.isError && (
              <p className="field-err" role="alert">{errMsg(preview.error)} <button type="button"
                className="btn btn-quiet btn-sm" onClick={() => void preview.refetch()}>重試</button></p>
            )}
            {start.isError && <p className="field-err" role="alert">{errMsg(start.error)}</p>}
          </div>
          <button className="btn btn-primary" disabled={!canStart || start.isPending}>
            {start.isPending ? '啟動中…' : '開始生成筆記'}
          </button>
        </footer>
      </form>
    </section>
  )
}

function BatchBar({ total, completed }: { total: number; completed: number }) {
  const pct = Math.min(100, (completed / total) * 100)
  return (
    <div className="batch-bar">
      <div className="batch-bar-track" role="progressbar" aria-valuemin={0} aria-valuemax={total}
        aria-valuenow={completed} aria-label="批次進度">
        <div className="batch-bar-fill" style={{ width: `${pct}%` }} />
      </div>
      <p className="helper">
        已完成 {completed.toLocaleString()} / {total.toLocaleString()} 篇（{pct.toFixed(1)}%）
        · 剩 {(total - completed).toLocaleString()} 篇
      </p>
    </div>
  )
}

function StandaloneBatchRow({ batch, refresh }: { batch: StandaloneBatch; refresh: () => Promise<void> }) {
  const progress = batch.progress
  const pause = useMutation({
    mutationFn: () => pauseStandaloneBatch(batch.id, !batch.paused),
    onSuccess: refresh,
  })
  return (
    <li className="jobs-row">
      <div className="jobs-info">
        <div className="jobs-meta">
          <span className="tag tag-acc">{batch.paused ? '已暫停' : '執行中'}</span>
          <span>命令列批次</span>
          {batch.size != null && <span>並行 {batch.size} 篇</span>}
        </div>
        <h3>{batch.picks}</h3>
        {progress && progress.total > 0 && <BatchBar {...progress} />}
        <p className="helper">暫停本機批次後，已送到 GCC 的推論仍會執行。</p>
        {pause.isError && <p className="field-err" role="alert">{errMsg(pause.error)}</p>}
      </div>
      <button className="btn btn-ghost btn-sm" type="button" disabled={pause.isPending}
        onClick={() => pause.mutate()}>{batch.paused ? '繼續批次' : '暫停批次'}</button>
    </li>
  )
}

function GccJobs({ jobs }: { jobs: GccJob[] }) {
  return jobs.length ? (
    <ul className="panel jobs-list">
      {jobs.map((job) => (
        <li key={job.id} className="jobs-row">
          <div className="jobs-info">
            <div className="jobs-meta">
              <span className="tag tag-acc">{job.status === 'queued' ? '排隊中' : '執行中'}</span>
              <strong>{job.operation}</strong>
            </div>
            <h3>{job.title}</h3>
            <div className="gcc-job-footer">
              {job.status === 'running' && (
                <p className="helper">{job.phase === 'loading' ? '載入模型'
                  : job.chunks != null ? `生成中 · ${job.chunks} 片段`
                    : job.progress != null && job.progress > 0 ? `${Math.round(job.progress)}%` : '正在推論'}</p>
              )}
              <div className="jobs-meta gcc-job-meta">
                <span>{modelDisplayName(job.model)}</span>
                <time dateTime={job.created}>{dateFormat.format(new Date(job.created))}</time>
              </div>
            </div>
          </div>
        </li>
      ))}
    </ul>
  ) : <div className="panel"><Empty icon={<ListChecks size={22} />} title="GCC 目前沒有 Paper Atlas 推論工作" /></div>
}

function JobsSection({ title, rows, empty, maxSize, refresh, standalone = [], refreshStandalone = refresh }: {
  title: string; rows: Job[]; empty: string; maxSize: number; refresh: () => Promise<void>
  standalone?: StandaloneBatch[]; refreshStandalone?: () => Promise<void>
}) {
  return (
    <section className="jobs-section" aria-label={title}>
      <h2 className="section-title">{title}</h2>
      {rows.length || standalone.length ? (
        <ul className="panel jobs-list">
          {standalone.map((batch) => <StandaloneBatchRow key={batch.id} batch={batch} refresh={refreshStandalone} />)}
          {rows.map((job) => <JobRow key={job.id} job={job} maxSize={maxSize} refresh={refresh} />)}
        </ul>
      ) : <div className="panel"><Empty icon={<ListChecks size={22} />} title={empty} /></div>}
    </section>
  )
}

export default function JobsPage() {
  const jobs = useQuery({ queryKey: ['jobs'], queryFn: listJobs, refetchInterval: 2000, retry: false })
  const gcc = useQuery({ queryKey: ['gcc-jobs'], queryFn: listGccJobs, refetchInterval: 3000, retry: false })
  const inputs = useQuery({ queryKey: ['batch-inputs'], queryFn: listBatchInputs, refetchInterval: 2000, retry: false })
  const conferences = useQuery({
    queryKey: ['batch-conferences'], queryFn: listBatchConferences, refetchInterval: 15_000, retry: false,
  })
  const current = jobs.data?.filter(active) ?? []
  const history = jobs.data?.filter((job) => !active(job)) ?? []
  const refresh = async () => { await jobs.refetch() }
  const maxSize = inputs.data?.max_size ?? 64

  return (
    <div className="page">
      <AutoCrumbs />
      <header className="page-head head-row">
        <div>
          <h1>進度中心</h1>
          <p>查看深度筆記、論文收錄、主題整合與會議匯入的進度。</p>
        </div>
        <button type="button" className="btn btn-ghost" disabled={jobs.isFetching || gcc.isFetching}
          onClick={() => void Promise.all([jobs.refetch(), gcc.refetch(), inputs.refetch(), conferences.refetch()])}>
          <ArrowClockwise size={16} />重新整理
        </button>
      </header>
      {jobs.data && <JobsSection title="進行中" rows={current} empty="目前沒有由 Paper Atlas 進度中心啟動的工作"
        maxSize={maxSize} refresh={refresh} standalone={inputs.data?.standalone}
        refreshStandalone={async () => { await inputs.refetch() }} />}
      {inputs.data && conferences.data && <StartBatch conferences={conferences.data}
        occupied={inputs.data.occupied_conferences} maxSize={inputs.data.max_size}
        blocked={!jobs.data || current.length > 0} refresh={refresh} />}
      <NoteDemand blocked={!jobs.data || current.length > 0} onStarted={() => void refresh()} />
      {conferences.isPending && <Spinner label="正在取得會議清單…" />}
      {conferences.isError && <ErrorState error={conferences.error} onRetry={() => void conferences.refetch()} />}
      {inputs.isError && <ErrorState error={inputs.error} onRetry={() => void inputs.refetch()} />}
      {jobs.isPending && <Spinner />}
      {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
      <section className="jobs-section">
        <h2 className="section-title">GCC 推論{gcc.data ? ` · ${gcc.data.length} 筆` : ''}</h2>
        {gcc.isPending && <Spinner />}
        {gcc.isError && <ErrorState error={gcc.error} onRetry={() => void gcc.refetch()} />}
        {gcc.data && <GccJobs jobs={gcc.data} />}
      </section>
      {jobs.data && <JobsSection title="最近工作" rows={history} empty="尚無工作紀錄" maxSize={maxSize} refresh={refresh} />}
    </div>
  )
}
