import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowClockwise, NotePencil, StopCircle } from '@phosphor-icons/react'
import { cancelJob, getNoteModels, getPaperNoteJob, startPaperNote } from '../api/client'
import { noteProgressLabel } from "../jobProgress"
import NoteModelSelect from './NoteModelSelect'
import type { Job } from '../types'

const isRunning = (job?: Job | null) => job?.status === 'queued' || job?.status === 'running'

export default function PaperNoteGenerator({ conf, id }: { conf: string; id: string }) {
  const qc = useQueryClient()
  const jobKey = ['paper-note-job', conf, id]
  const [chat, setChat] = useState<string>()
  const [vision, setVision] = useState<string>()
  const job = useQuery({
    queryKey: jobKey, queryFn: () => getPaperNoteJob(conf, id),
    refetchInterval: (query) => isRunning(query.state.data) ? 2000 : false,
  })
  const running = isRunning(job.data)
  const models = useQuery({ queryKey: ['gcc-note-models'], queryFn: getNoteModels, staleTime: 30_000, retry: false })
  const selected = {
    chat: chat ?? models.data?.defaults.chat ?? '',
    vision: vision ?? models.data?.defaults.vision ?? '',
  }
  const canGenerate = models.data?.chat.some((m) => m.id === selected.chat)
    && models.data.vision.some((m) => m.id === selected.vision)
  const generate = useMutation({
    mutationFn: () => startPaperNote(conf, id, selected),
    onSuccess: (data) => qc.setQueryData(jobKey, data),
  })
  const cancel = useMutation({
    mutationFn: async (jobId: string) => {
      await cancelJob(jobId)
      return jobId
    },
    onSuccess: (jobId) => {
      qc.setQueryData<Job | null>(jobKey, (current) =>
        current?.id === jobId && isRunning(current) ? { ...current, cancel_requested: true } : current)
      void job.refetch()
    },
  })

  const done = job.data?.status === 'done'
  useEffect(() => {
    if (done) void qc.invalidateQueries({ queryKey: ['paper', conf, id] })
  }, [done, qc, conf, id])

  const detail = (generate.error as { response?: { data?: { detail?: unknown } } } | null)?.response?.data?.detail
  return (
    <section>
      <h2><NotePencil size={16} />深度筆記</h2>
      {running && job.data ? (
        <>
          <p className="helper" role="status">{noteProgressLabel(job.data)}</p>
          <div className="probe-bar">
            <button type="button" className="btn btn-ghost btn-sm"
              disabled={cancel.isPending || job.data.cancel_requested}
              onClick={() => cancel.mutate(job.data!.id)}>
              <StopCircle size={16} />取消生成
            </button>
          </div>
          {cancel.isError && <p className="field-err" role="alert">取消請求未成功，請重試。</p>}
        </>
      ) : (
        <form onSubmit={(e) => { e.preventDefault(); if (canGenerate && !generate.isPending) generate.mutate() }}>
          {models.isPending && <p className="helper" role="status">正在取得 GCC 可用模型…</p>}
          {models.isError && (
            <p className="helper" role="status">
              GCC 目前未連線，暫時無法生成深度筆記；不影響瀏覽既有筆記與其他功能。
            </p>
          )}
          {models.data && (
            <div className="field-grid">
              <NoteModelSelect label="文字模型" models={models.data.chat} value={selected.chat}
                onChange={setChat} />
              <NoteModelSelect label="圖表模型" models={models.data.vision} value={selected.vision}
                onChange={setVision} />
            </div>
          )}
          <div className="probe-bar">
            <button type="submit" className="btn btn-primary btn-sm"
              disabled={!canGenerate || models.isError || job.isPending || generate.isPending}>
              {generate.isPending ? '正在送出…' : '生成深度筆記'}
            </button>
            <button type="button" className="btn btn-ghost btn-sm" disabled={models.isFetching}
              onClick={() => void models.refetch()}>
              <ArrowClockwise size={14} />更新模型
            </button>
          </div>
          {generate.isError && <p className="field-err" role="alert">{typeof detail === 'string' ? detail : '無法啟動筆記生成。'}</p>}
          {job.data?.status === 'cancelled' && <p className="helper" role="status">筆記生成已取消。</p>}
          {!generate.isError && job.data?.status === 'failed' && <p className="field-err" role="alert">{job.data.error}</p>}
        </form>
      )}
    </section>
  )
}
