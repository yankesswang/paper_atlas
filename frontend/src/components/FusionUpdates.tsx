import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { BellRinging } from '@phosphor-icons/react'
import { getFusionUpdates, markFusionUpdatesSeen } from '../api/client'
import { paperHref } from './PaperCard'
import { track } from '../track'

/** 問題融合頁的回訪提醒：有和研究問題相關、比融合裡論文更新的已筆記論文時出現。 */
export default function FusionUpdates({ tid, onAdd }: { tid: string; onAdd: (ids: string[]) => void }) {
  const qc = useQueryClient()
  const q = useQuery({ queryKey: ['fusion-updates', tid], queryFn: () => getFusionUpdates(tid), staleTime: 5 * 60_000 })
  const seen = useMutation({
    mutationFn: () => markFusionUpdatesSeen(tid),
    onSuccess: () => {
      track('fusion_updates_dismiss')
      qc.setQueryData(['fusion-updates', tid], [])
      void qc.invalidateQueries({ queryKey: ['fusion-update-counts'] })
    },
  })
  const items = q.data ?? []
  if (items.length === 0) return null
  return (
    <div className="panel fusion-updates" role="status">
      <div className="fu-head">
        <BellRinging size={16} weight="fill" aria-hidden />
        <b>有 {items.length} 篇新論文可能改變這個結論</b>
        <span className="dim">和研究問題相關、且比目前收錄的論文更新，都已有深度筆記。</span>
      </div>
      <ul className="fu-list">
        {items.map((p) => (
          <li key={p.id}><Link to={paperHref(p.conf, p.pid)}>{p.title_zh || p.title}</Link><span className="tag">{p.venue}</span></li>
        ))}
      </ul>
      <div className="fu-actions">
        <button type="button" className="btn btn-primary btn-sm"
          onClick={() => { track('fusion_updates_add', { n: items.length }); onAdd(items.map((p) => p.id)) }}>
          加入並更新結論
        </button>
        <button type="button" className="btn btn-ghost btn-sm" disabled={seen.isPending} onClick={() => seen.mutate()}>
          先不加入
        </button>
      </div>
    </div>
  )
}
