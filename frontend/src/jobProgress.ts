import type { Job } from "./types"

const STAGE_LABELS = {
  prepare: '準備深度筆記',
  extract: '擷取全文與驗證概念',
  figures: '分析圖表',
  compose: '撰寫筆記',
  relate: '比對相關論文',
  save: '儲存筆記',
}

export function noteProgressLabel(job: Job) {
  if (job.cancel_requested) return '正在取消，等待 GCC 確認停止…'
  if (job.status === 'queued') return '筆記生成已排入佇列。'
  const progress = job.note_progress
  if (!progress) return '正在準備深度筆記…'
  const count = progress.stage === 'figures' ? ` ${progress.figures_done}/${progress.figures_total}` : ''
  const queued = progress.gcc_jobs.filter((item) => item.status === 'queued').length
  const running = progress.gcc_jobs.filter((item) => item.status === 'running')
  const suffix = [
    queued > 0 && `GCC 排隊中（${queued} 筆）`,
    running.length === 1 && running[0].percent > 0
      ? `GCC 推論 ${Math.round(running[0].percent)}%`
      : running.length > 0 && `GCC 推論中（${running.length} 筆）`,
  ].filter(Boolean)
  return [STAGE_LABELS[progress.stage] + count, ...suffix].join(' · ')
}
