import type { ReactNode } from 'react'
import { AutoCrumbs, type CrumbItem } from './Crumbs'
import { ArrowClockwise, MagnifyingGlass, WarningCircle } from '@phosphor-icons/react'

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-busy" role="status">
      <span className="spinner" aria-hidden /> {label ?? '載入中…'}
    </span>
  )
}

/** 與論文卡片同形狀的骨架，避免載入完成時版面跳動 */
export function CardSkeleton({ count = 4 }: { count?: number }) {
  return (
    <div className="plist" aria-busy="true" aria-label="載入中">
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="pcard no-idx">
          <div className="sk sk-title" />
          <div style={{ display: 'flex', gap: 6, marginTop: 10 }}>
            <div className="sk" style={{ width: 70, height: 20 }} />
            <div className="sk" style={{ width: 52, height: 20 }} />
          </div>
          <div className="sk sk-line" style={{ width: '92%', marginTop: 12 }} />
          <div className="sk sk-line" style={{ width: '64%' }} />
        </div>
      ))}
    </div>
  )
}

export function TextSkeleton({ lines = 6 }: { lines?: number }) {
  const widths = [96, 88, 92, 72, 85, 60, 90, 78]
  return (
    <div aria-busy="true" aria-label="載入中">
      {Array.from({ length: lines }, (_, i) => (
        <div key={i} className="sk sk-line" style={{ width: `${widths[i % widths.length]}%` }} />
      ))}
    </div>
  )
}

export function Empty({ icon, title, children, action }: {
  icon?: ReactNode; title: string; children?: ReactNode; action?: ReactNode
}) {
  return (
    <div className="state">
      <div className="state-icon">{icon ?? <MagnifyingGlass size={22} />}</div>
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action}
    </div>
  )
}

export function errMsg(error: unknown) {
  const e = error as { response?: { status?: number; data?: { detail?: string } }; message?: string }
  if (e?.response?.data?.detail) return String(e.response.data.detail)
  if (e?.response?.status) return `伺服器回應 ${e.response.status}`
  if (e?.message === 'Network Error') return '無法連線到後端服務，請確認 API 是否啟動。'
  return e?.message ?? String(error)
}

export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  return (
    <div className="state state-err" role="alert">
      <div className="state-icon"><WarningCircle size={22} /></div>
      <h3>載入失敗</h3>
      <p>{errMsg(error)}</p>
      {onRetry && (
        <button className="btn btn-ghost btn-sm" onClick={onRetry}>
          <ArrowClockwise size={16} /> 重試
        </button>
      )}
    </div>
  )
}

/** 頁首;預設在標題上方自動顯示完整路徑(分組 › 頁面 › 子頁)。
 *  crumbs 傳陣列 = 額外子頁層級;傳 false = 頁面自己畫麵包屑 */
export function PageHead({ title, children, crumbs, actions }: { title: string; children?: ReactNode; crumbs?: CrumbItem[] | false; actions?: ReactNode }) {
  return (
    <>
    {crumbs !== false && <AutoCrumbs extra={crumbs || undefined} />}
    <header className={`page-head${actions ? ' head-row' : ''}`}>
      <div>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {actions}
    </header>
    </>
  )
}

export const fmt = (n: number) => n.toLocaleString('zh-Hant')
