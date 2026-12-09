import { useEffect, useId, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowClockwise, NotePencil, StopCircle } from '@phosphor-icons/react'
import { cancelJob, getNoteModels, getPaperNoteJob, startPaperNote, type NoteModel } from '../api/client'
import { noteProgressLabel } from "../jobProgress"
import type { Job } from '../types'

const isRunning = (job?: Job | null) => job?.status === 'queued' || job?.status === 'running'

function ModelSelect({ label, models, value, preferred, onChange }: {
  label: string; models: NoteModel[]; value: string; preferred: string; onChange: (id: string) => void
}) {
  const id = useId()
  const available = models.some((model) => model.id === value)
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} className="input" value={available ? value : ''} onChange={(e) => onChange(e.target.value)}>
        <option value="" disabled>{value ? `${value} 暫時無法使用` : '請選擇模型'}</option>
        {models.map((model) => (
          <option key={model.id} value={model.id}>
            {model.label} · GCC 自動調度{model.runtimes?.length ? `（${model.runtimes.join('/')}）` : ''}{model.id === preferred ? '（預設）' : ''}
          </option>
        ))}
      </select>
    </div>
  )
}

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
  const models = useQuery({ queryKey: ['gcc-note-models'], queryFn: getNoteModels, staleTime: 30_000 })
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
          {models.isError && <p className="field-err" role="alert">無法取得 GCC 模型清單。</p>}
          {models.data && (
            <div className="field-grid">
              <ModelSelect label="文字模型" models={models.data.chat} value={selected.chat}
                preferred={models.data.defaults.chat} onChange={setChat} />
              <ModelSelect label="圖表模型" models={models.data.vision} value={selected.vision}
                preferred={models.data.defaults.vision} onChange={setVision} />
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
