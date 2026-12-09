import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { getPaperImport, startPaperImport } from '../api/client'
import type { Job } from '../types'
import { paperHref } from './PaperCard'

const inProgress = (job: Job | null | undefined) => job?.status === 'queued' || job?.status === 'running'

export default function PaperUrlImport() {
  const qc = useQueryClient()
  const queryKey = ['paper-import']
  const [url, setUrl] = useState<string>()
  const status = useQuery({
    queryKey, queryFn: getPaperImport,
    refetchInterval: (query) => inProgress(query.state.data) ? 2000 : false,
  })
  const { data: job } = status
  const running = inProgress(job)
  const failed = job?.status === 'failed' || job?.status === 'cancelled'
  const input = url ?? (running || failed ? job?.source_url ?? '' : '')
  const result = job?.status === 'done' ? job.result_paper : undefined
  const start = useMutation({
    mutationFn: startPaperImport,
    onSuccess: (data) => { setUrl(undefined); qc.setQueryData(queryKey, data) },
  })

  useEffect(() => {
    if (result) {
      void qc.invalidateQueries({ queryKey: ['library'] })
      void qc.invalidateQueries({ queryKey: ['paper', result.conf, result.id] })
      void qc.invalidateQueries({ queryKey: ['note-index'] })
    }
  }, [qc, result])

  const detail = (start.error as { response?: { data?: { detail?: unknown } } } | null)?.response?.data?.detail
  return (
    <form className="panel paper-import" onSubmit={(e) => {
      e.preventDefault()
      if (input.trim() && !running && !start.isPending) start.mutate(input.trim())
    }}>
      <div className="field">
        <label htmlFor="paper-import-url">單篇論文網址</label>
        <div className="paper-import-controls">
          <input id="paper-import-url" className="input" type="url" required maxLength={2048}
            placeholder="https://arxiv.org/abs/…" aria-describedby="paper-import-help" value={input}
            disabled={running || start.isPending} onChange={(e) => { setUrl(e.target.value); start.reset() }} />
          <button type="submit" className="btn btn-primary"
            disabled={!input.trim() || running || start.isPending}>
            {start.isPending ? '送出中…' : '收錄並生成深度筆記'}
          </button>
        </div>
        <p id="paper-import-help" className="helper">
          支援 arXiv、ACL Anthology、CVF Open Access、OpenReview 的公開論文頁或 PDF。深度筆記會加入共享論文庫，並嵌入可擷取的原文圖表。
        </p>
      </div>
      {running && <p role="status">{job?.status === 'queued' ? '論文收錄已排入佇列。' : '正在讀取論文與原文圖表並生成深度筆記，可以稍後回到這裡查看。'}</p>}
      {start.isError && <p className="field-err" role="alert">{typeof detail === 'string' ? detail : '無法送出論文網址，請重試。'}</p>}
      {!start.isError && failed && <p className="field-err" role="alert">{job.error}</p>}
      {status.isError && <button type="button" className="link-btn" onClick={() => void status.refetch()}>無法讀取收錄進度，點此重試</button>}
      {result && (
        <div role="status">
          <Link className="pcard-link" to={paperHref(result.conf, result.id)}>{result.title} · 查看筆記</Link>
          <p className="helper"><code>{result.note_path.startsWith('vault:') ? result.note_path : `notes/${result.note_path}`}</code></p>
        </div>
      )}
    </form>
  )
}
