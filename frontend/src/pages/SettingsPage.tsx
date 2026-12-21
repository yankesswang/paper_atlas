import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowsClockwise, CheckCircle, Play } from '@phosphor-icons/react'
import { getEmbeddingSettings, startEmbeddingReindex, switchEmbedding } from '../api/client'
import { ErrorState, PageHead, Spinner, fmt } from '../components/ui'
import './SettingsPage.css'
import NotePreferences from '../components/NotePreferences'

export default function SettingsPage() {
  const qc = useQueryClient()
  const [errMsg, setErrMsg] = useState('')

  const q = useQuery({
    queryKey: ['settings-embeddings'],
    queryFn: getEmbeddingSettings,
    refetchInterval: (query) => (query.state.data?.reindex?.running ? 2000 : false),
    staleTime: 10_000,
  })

  const switchMut = useMutation({
    mutationFn: (id: string) => switchEmbedding(id),
    onMutate: () => setErrMsg(''),
    onSuccess: (data) => {
      qc.setQueryData(['settings-embeddings'], data)
      qc.invalidateQueries({ queryKey: ['map'] })
    },
    onError: (e: Error) => setErrMsg(e.message || '切換失敗'),
  })

  const reindexMut = useMutation({
    mutationFn: ({ id, force }: { id: string; force?: boolean }) =>
      startEmbeddingReindex(id, { force, activateOnDone: true }),
    onMutate: () => setErrMsg(''),
    onSuccess: (data) => {
      qc.setQueryData(['settings-embeddings'], data)
      setTimeout(() => qc.invalidateQueries({ queryKey: ['settings-embeddings'] }), 1200)
    },
    onError: (e: Error) => setErrMsg(e.message || '啟動索引建置失敗'),
  })

  const data = q.data
  const reindex = data?.reindex
  const anyRunning = Boolean(reindex?.running)

  return (
    <div className="page">
      <PageHead title="系統設定">管理筆記偏好、改動紀錄與向量模型</PageHead>

      <NotePreferences />

      <h2 className="section-title" style={{ marginBottom: 12 }}>Embedding 向量模型</h2>

      {(errMsg || reindex?.error) && (
        <div className="serr">{errMsg || `索引建置錯誤：${reindex?.error}`}</div>
      )}

      {q.isLoading && <Spinner label="讀取設定…" />}
      {q.error && <ErrorState error={q.error} onRetry={() => q.refetch()} />}

      {data && (
        <div className="slist">
          {data.profiles.map((p) => {
            const isReindexingThis = anyRunning && reindex?.profile === p.id
            const indexed = isReindexingThis && reindex?.done != null ? Math.max(p.indexed, reindex.done) : p.indexed
            const total = p.total || data.total_papers
            const pct = total > 0 ? Math.min(100, Math.round((indexed / total) * 100)) : 0
            const etaSec = isReindexingThis && reindex?.rate && reindex.rate > 0
              ? Math.max(0, Math.round((total - indexed) / reindex.rate))
              : null
            return (
              <article key={p.id} className={`scard ${p.active ? 'is-active' : ''}`}>
                <div className="scard-top">
                  <div>
                    <div className="scard-title">
                      <span className={`sdot ${p.online ? 'on' : 'off'}`} title={p.online ? '端點在線' : '端點離線'} />
                      <h3>{p.label}</h3>
                      {p.active && (
                        <span className="sbadge" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                          <CheckCircle size={13} weight="fill" /> 目前使用中
                        </span>
                      )}
                      <span className="sbadge muted">{p.dim} 維</span>
                      {!p.online && <span className="sbadge muted">端點離線</span>}
                    </div>
                    <div className="scard-meta">{p.model} · {p.api}</div>
                  </div>

                  <div className="scard-actions">
                    {!p.active && (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={!p.ready || !p.online || switchMut.isPending}
                        title={!p.ready ? '請先建立索引' : !p.online ? '端點目前離線' : '切換為此模型'}
                        onClick={() => switchMut.mutate(p.id)}
                      >
                        {switchMut.isPending && switchMut.variables === p.id ? '切換中…' : '切換使用'}
                      </button>
                    )}
                    {p.id !== 'nomic-v1.5' && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!p.online || anyRunning || reindexMut.isPending}
                        onClick={() => reindexMut.mutate({ id: p.id, force: false })}
                        style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                      >
                        {p.ready ? <ArrowsClockwise size={13} /> : <Play size={13} weight="fill" />}
                        {isReindexingThis
                          ? '建置中…'
                          : p.ready
                            ? '補齊新論文'
                            : indexed > 0
                              ? '繼續建置並切換'
                              : '建立索引並切換'}
                      </button>
                    )}
                  </div>
                </div>

                <p className="scard-note">{p.note}</p>

                <div className="sprog">
                  <div className="sprog-row">
                    <span>
                      索引進度：{fmt(indexed)} / {fmt(total)} 篇（{pct}%）
                      {isReindexingThis && reindex?.rate ? ` · ${reindex.rate} 篇/秒` : ''}
                      {etaSec != null ? ` · 預估剩餘 ${etaSec} 秒` : ''}
                    </span>
                    <span>{p.ready ? '可切換' : isReindexingThis ? '建置中' : '尚未完成'}</span>
                  </div>
                  <div className="sbar"><div className="sbar-fill" style={{ width: `${pct}%` }} /></div>
                </div>
              </article>
            )
          })}
        </div>
      )}
    </div>
  )
}
