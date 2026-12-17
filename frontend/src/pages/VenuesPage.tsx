import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowClockwise, ArrowRight, Plus, Trash } from '@phosphor-icons/react'
import { deleteVenue, getVenues, resumeVenue } from '../api/client'
import JobProgress from '../components/JobProgress'
import { ErrorState, TextSkeleton, fmt } from '../components/ui'
import type { Venue } from '../types'
import { AutoCrumbs } from '../components/Crumbs'

const STATUS: Record<Venue['status'], { text: string; cls: string }> = {
  ready: { text: '已上線', cls: 'tag-ok' },
  importing: { text: '匯入中', cls: 'tag-acc' },
  failed: { text: '匯入失敗', cls: 'tag-bad' },
  cancelled: { text: '已取消', cls: '' },
  pending: { text: '尚未匯入', cls: '' },
  done: { text: '待上線', cls: 'tag-acc' },
}

const KIND_TEXT = { virtual: '虛擬會議網站', anthology: 'ACL Anthology', aaai: 'AAAI OJS' }
const byName = new Intl.Collator('zh-Hant', { sensitivity: 'base', numeric: true })

function venueYear({ year, label, key }: Venue) {
  const yearPattern = /(?:^|\D)((?:19|20)\d{2})(?!\d)/
  return year ?? Number(label.match(yearPattern)?.[1] ?? key.match(yearPattern)?.[1] ?? 0)
}

const detail = (e: unknown) =>
  (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? '操作失敗，請稍後再試。'

export default function VenuesPage() {
  const qc = useQueryClient()
  const nav = useNavigate()
  const [sp, setSp] = useSearchParams()
  const q = useQuery({
    queryKey: ['venues'], queryFn: getVenues,
    // 有匯入在跑時定期更新清單狀態
    refetchInterval: (query) => (query.state.data?.active ? 5000 : false),
  })
  const resumeM = useMutation({
    mutationFn: resumeVenue,
    onSuccess: (d) => { qc.invalidateQueries({ queryKey: ['venues'] }); setSp({ job: d.job.id }) },
  })
  const deleteM = useMutation({
    mutationFn: deleteVenue,
    onSuccess: () => qc.invalidateQueries({ queryKey: ['venues'] }),
  })

  const data = q.data
  const venues = [...(data?.venues ?? [])].sort((a, b) =>
    venueYear(b) - venueYear(a) || byName.compare(a.label, b.label) || byName.compare(a.key, b.key),
  )
  const jobId = sp.get('job') ?? data?.active?.id ?? ''

  return (
    <div className="page">
      <AutoCrumbs />
      <header className="page-head head-row">
        <div>
          <h1>會議管理</h1>
          <p>論文庫收錄的會議。新增會議後，系統會在背景抓取論文、分類、建立索引，完成後自動上線。</p>
        </div>
        <Link className="btn btn-primary" to="/venues/new"><Plus size={16} weight="bold" />新增會議</Link>
      </header>

      {jobId && (
        <JobProgress key={jobId} jobId={jobId} onJobChange={(id) => setSp({ job: id })}
          onClose={sp.get('job') ? () => setSp({}) : undefined} />
      )}

      {(resumeM.error || deleteM.error) && (
        <div className="form-err" role="alert" style={{ marginBottom: 16 }}>{detail(resumeM.error ?? deleteM.error)}</div>
      )}

      {q.isLoading && <div className="panel" style={{ padding: 20 }}><TextSkeleton lines={6} /></div>}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}

      {data && (
        <div className="panel venue-list" role="table" aria-label="會議清單">
          <div className="venue-row venue-head" role="row">
            <span role="columnheader">會議</span>
            <span role="columnheader" className="num-col">論文</span>
            <span role="columnheader" className="num-col">LLM 相關</span>
            <span role="columnheader" className="num-col">深度筆記</span>
            <span role="columnheader">狀態</span>
            <span role="columnheader"><span className="sr-only">操作</span></span>
          </div>
          {venues.map((v) => {
            const st = STATUS[v.status]
            const busy = data.active?.venue === v.key
            return (
              <div key={v.key} className="venue-row" role="row">
                <div role="cell" className="venue-name">
                  <b>{v.label}</b>
                  <span>{v.kind ? KIND_TEXT[v.kind] : '命令列匯入'}<span className="num"> {v.key}</span></span>
                </div>
                <span role="cell" className="num-col num" data-label="論文">{v.papers ? fmt(v.papers) : '-'}</span>
                <span role="cell" className="num-col num" data-label="LLM 相關">{v.papers ? fmt(v.llm) : '-'}</span>
                <span role="cell" className="num-col num" data-label="深度筆記">{v.papers ? fmt(v.noted) : '-'}</span>
                <span role="cell"><span className={`tag ${st.cls}`}>{busy && <span className="spinner" aria-hidden />}{st.text}</span></span>
                <span role="cell" className="venue-actions">
                  {v.status === 'ready' && (
                    <Link className="btn btn-quiet btn-sm" to={`/browse?confs=${encodeURIComponent(v.label)}`}>
                      瀏覽<ArrowRight size={14} />
                    </Link>
                  )}
                  {v.job && v.status !== 'ready' && !busy && (
                    <button className="btn btn-quiet btn-sm" onClick={() => setSp({ job: v.job!.id })}>查看記錄</button>
                  )}
                  {v.managed && (v.status === 'failed' || v.status === 'cancelled' || v.status === 'pending') && (
                    <>
                      <button className="btn btn-ghost btn-sm" disabled={!!data.active || resumeM.isPending}
                        onClick={() => resumeM.mutate(v.key)}>
                        <ArrowClockwise size={14} />{v.status === 'pending' ? '開始匯入' : '續跑'}
                      </button>
                      <button className="icon-btn" aria-label={`移除 ${v.label}`} title="從清單移除"
                        onClick={() => {
                          if (window.confirm(`從清單移除「${v.label}」?已下載的檔案會保留在 ${v.root}。`)) deleteM.mutate(v.key)
                        }}>
                        <Trash size={16} />
                      </button>
                    </>
                  )}
                </span>
              </div>
            )
          })}
        </div>
      )}

      {data && data.presets.length > 0 && (
        <section style={{ marginTop: 32 }}>
          <h2 className="section-title">管線已支援、尚未匯入的會議</h2>
          <div className="preset-list">
            {data.presets.map((p) => (
              <button key={p.key} className="preset" onClick={() => nav(`/venues/new?preset=${p.key}`)}>
                <b>{p.label}</b>
                <span>{KIND_TEXT[p.kind]}</span>
                <Plus size={14} className="go" />
              </button>
            ))}
          </div>
        </section>
      )}

      <p className="footnote">
        新會議上線後即可搜尋、篩選並出現在研究地圖與統計。分類樹與概念整合需要另外重建才會納入新論文。
      </p>
    </div>
  )
}
