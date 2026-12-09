import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { MagnifyingGlassMinus, MagnifyingGlassPlus, X } from '@phosphor-icons/react'

export default function ImagePreview({ src, alt, onClose }: { src: string; alt: string; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const close = useRef<HTMLButtonElement>(null)
  const image = useRef<HTMLImageElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const [zoomWidth, setZoomWidth] = useState<number | null>(null)

  useLayoutEffect(() => {
    const el = dialog.current!
    el.showModal()
    close.current?.focus()
    return () => el.close()
  }, [])

  const toggleZoom = () => {
    const img = image.current!
    setZoomWidth(zoomWidth ? null : Math.max(img.clientWidth * 2, img.naturalWidth))
    viewport.current?.scrollTo(0, 0)
  }

  return createPortal(
    <dialog
      ref={dialog}
      className="image-preview"
      aria-label="圖片預覽"
      onCancel={(event) => {
        event.preventDefault()
        onClose()
      }}
      onKeyDown={(event) => event.stopPropagation()}
      onClick={(event) => {
        event.stopPropagation()
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div className="image-preview-tools" onClick={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}>
        <button type="button" className="btn btn-ghost btn-sm" onClick={toggleZoom}>
          {zoomWidth ? <MagnifyingGlassMinus size={18} aria-hidden /> : <MagnifyingGlassPlus size={18} aria-hidden />}
          {zoomWidth ? '符合畫面' : '放大'}
        </button>
        <button ref={close} type="button" className="btn btn-ghost btn-sm" aria-label="關閉圖片預覽" onClick={onClose}>
          <X size={18} aria-hidden />
        </button>
      </div>
      <div ref={viewport} className={`image-preview-viewport${zoomWidth ? ' is-zoomed' : ''}`} onClick={(event) => {
        if (event.target === image.current) toggleZoom()
        else onClose()
      }}>
        <img ref={image} src={src} alt={alt} draggable={false} style={zoomWidth ? { width: zoomWidth } : undefined} />
      </div>
    </dialog>,
    document.body,
  )
}
