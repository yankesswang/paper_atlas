import { useMemo, useState } from 'react'
import { ArrowSquareOut, ArrowClockwise } from '@phosphor-icons/react'
import { useTheme } from '../theme'

// ── AI Digest 整合（第一階段：前端嵌入）──────────────────────────────────────
// AI Digest 是另一個服務（arthur_knowledge_assistant/digest/ai/web，預設 :1710），
// 這裡用 iframe 整頁嵌入，主題跟著 Atlas 走（?theme=）。
// 網址可用 VITE_DIGEST_URL 覆寫；沒設就用「目前這台主機:1710」，區網開 Atlas 也連得到。

const VIEWS = [
  { key: 'news', label: '每日新聞', hash: '#news' },
  { key: 'models', label: '模型庫', hash: '#models' },
  { key: 'library', label: '收藏庫', hash: '#library' },
] as const

function digestBase(): string {
  const env = (import.meta.env.VITE_DIGEST_URL as string | undefined)?.trim()
  if (env) return env.replace(/\/$/, '')
  return `${window.location.protocol}//${window.location.hostname}:1710`
}

export default function DigestPage() {
  const { resolved } = useTheme()
  const [view, setView] = useState<(typeof VIEWS)[number]['key']>('news')
  const [nonce, setNonce] = useState(0)
  const base = useMemo(digestBase, [])
  const hash = VIEWS.find((v) => v.key === view)!.hash
  // atlas=：讓 Digest 裡「在 Paper Atlas 開啟」連回目前這個 Atlas（區網／本機都對）
  const atlas = encodeURIComponent(window.location.origin)
  const src = `${base}/?embed=1&theme=${resolved}&atlas=${atlas}${hash}`

  return (
    <div className="digest-embed">
      <div className="digest-embed-bar">
        <strong>AI Digest</strong>
        <div className="digest-embed-tabs" role="tablist" aria-label="AI Digest 檢視">
          {VIEWS.map((v) => (
            <button key={v.key} role="tab" aria-selected={view === v.key} onClick={() => setView(v.key)}>
              {v.label}
            </button>
          ))}
        </div>
        <span className="digest-embed-spacer" />
        <button className="digest-embed-icon" onClick={() => setNonce((n) => n + 1)} title="重新載入" aria-label="重新載入">
          <ArrowClockwise size={16} />
        </button>
        <a className="digest-embed-icon" href={`${base}/${hash}`} target="_blank" rel="noreferrer" title="在新分頁開啟" aria-label="在新分頁開啟">
          <ArrowSquareOut size={16} />
        </a>
      </div>
      <iframe key={`${src}|${nonce}`} className="digest-embed-frame" src={src} title="AI Digest" />
    </div>
  )
}
