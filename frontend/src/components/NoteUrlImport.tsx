import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../api/client'

const endpoint = '/api/library/digest/import'
const storageKey = 'atlas-note-import-url'
const labels = {
  queued: '排隊中', running: '正在生成筆記', syncing: '筆記已生成，正在加入筆記專區',
  done: '已完成', failed: '生成失敗', limited: '目前額度已用完，請稍後再試',
  none: '找不到工作，請重新送出', removed: '這篇筆記已取消收藏',
}
type Job = { status: keyof typeof labels; error?: string; title?: string; kind?: string; key?: string }
const active = (job?: Job) => !!job && ['queued', 'running', 'syncing'].includes(job.status)

export default function NoteUrlImport() {
  const qc = useQueryClient()
  const [last, setLast] = useState(() => sessionStorage.getItem(storageKey) || '')
  const [input, setInput] = useState('')
  const progress = useQuery({
    queryKey: ['note-import', last], enabled: !!last,
    queryFn: async () => (await api.get<Job>(endpoint, { params: { url: last } })).data,
    refetchInterval: q => active(q.state.data) ? 4000 : false, retry: 1,
  })
  const job = progress.data
  const submit = useMutation({
    mutationFn: async (url: string) => (await api.post<Job>(endpoint, { url })).data,
    onSuccess: (result, url) => {
      qc.setQueryData(['note-import', url], result)
      setLast(url)
      sessionStorage.setItem(storageKey, url)
      if (active(result) || result.status === 'done') setInput('')
    },
  })
  useEffect(() => {
    if (job?.status === 'done') void qc.invalidateQueries({ queryKey: ['library'] })
  }, [job, qc])
  const detail = (submit.error as { response?: { data?: { detail?: unknown } } } | null)?.response?.data?.detail
  const busy = submit.isPending || (active(job) && !progress.isError)
  return (
    <form className="panel paper-import" onSubmit={e => {
      e.preventDefault()
      if (input.trim() && !busy) submit.mutate(input.trim())
    }}>
      <div className="field">
        <label htmlFor="note-url">貼上網址生成筆記</label>
        <div className="paper-import-controls">
          <input id="note-url" className="input" type="url" required maxLength={2048}
            placeholder="https://…" aria-describedby="note-url-help" value={input}
            disabled={submit.isPending} onChange={e => { setInput(e.target.value); submit.reset() }} />
          <button className="btn btn-primary" type="submit" disabled={!input.trim() || busy}>
            {submit.isPending ? '送出中…' : '生成筆記'}
          </button>
        </div>
        <p id="note-url-help" className="helper">支援公開文章與 GitHub 專案。arXiv 論文會加入共享收藏。</p>
      </div>
      {submit.isError ? <p className="field-err" role="alert">{typeof detail === 'string' ? detail : '無法送出網址，請稍後再試。'}</p>
        : progress.isError ? <button type="button" className="link-btn" onClick={() => void progress.refetch()}>無法讀取生成進度，點此重試</button>
        : job && !submit.isPending && (
          <div role="status" style={{ overflowWrap: 'anywhere' }}>
            {labels[job.status]} · {job.title || last}
            {job.status === 'done' && (job.key
              ? <Link className="link-btn" to={'/notes?entry=' + encodeURIComponent(job.key)}> 開啟筆記</Link>
              : <Link className="link-btn" to="/library?digest=1"> 查看論文收藏</Link>)}
            {job.error && <p className="field-err">{job.error}</p>}
            {['failed', 'limited', 'none'].includes(job.status) &&
              <button type="button" className="link-btn" onClick={() => submit.mutate(last)}>重新送出</button>}
          </div>
        )}
    </form>
  )
}
