import { digestBase } from '../api/digestBase'
import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowSquareOut, ArrowClockwise } from '@phosphor-icons/react'
import { useTheme } from '../theme'

export default function DigestFrame({ view, title, percent }: { view: string; title: string; percent: number }) {
  const { resolved } = useTheme()
  const [nonce, setNonce] = useState(0)
  const base = useMemo(digestBase, [])
  const frame = useRef<HTMLIFrameElement>(null)
  const atlas = encodeURIComponent(window.location.origin)
  const params = new URLSearchParams(location.search)
  const filters = new URLSearchParams()
  for (const key of ['story', 'day', 'model', 'source']) {
    const value = params.get(key)
    if (value) filters.set(key, value)
  }
  const src = `${base}/?embed=1&theme=${resolved}&atlas=${atlas}&notesTab=external&${filters}#${view}`

  function syncFont() {
    frame.current?.contentWindow?.postMessage({ type: 'atlas:reading-size', percent }, new URL(src, location.href).origin)
  }
  useEffect(syncFont, [percent, src])

  return (
    <>
      <button className="digest-embed-icon" onClick={() => setNonce(n => n + 1)} title="重新載入" aria-label="重新載入">
        <ArrowClockwise size={16} />
      </button>
      <a className="digest-embed-icon" href={`${base}/?${filters}#${view}`} target="_blank" rel="noreferrer" title="在新分頁開啟" aria-label="在新分頁開啟">
        <ArrowSquareOut size={16} />
      </a>
      <iframe ref={frame} onLoad={syncFont} key={`${src}|${nonce}`} className="news-frame" src={src} title={title} />
    </>
  )
}
