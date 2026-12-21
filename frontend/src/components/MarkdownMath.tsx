import DOMPurify from 'dompurify'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Marked, type MarkedExtension } from 'marked'
import katex from 'katex'
import ImagePreview from './ImagePreview'
import { renderMermaid } from './mermaid'
import { useTheme } from '../theme'

/* 從舊 index.html 的 mdWithMath / texFixup / renderMath 移植。
   marked 會把 $...$ 內的 LaTeX 當 Markdown 破壞 → 先把數學片段換成純字母數字占位符
   (marked 不動它),parse 後換回 <span class="mx">,再逐顆 katex.render。 */

const escapeHtml = (t: string) =>
  t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

// 中文引號與標點緊鄰 **、或模型在 ** 內多放空白時，仍辨識成粗體。
// 交由 inline tokenizer 處理，讓程式碼、HTML 屬性與已暫存的公式保持原樣。
const cjkStrong: MarkedExtension = {
  extensions: [{
    name: 'cjkStrong',
    level: 'inline',
    start: (src) => src.indexOf('**'),
    tokenizer(src) {
      const match = /^\*\*(?!\*)([^*\n]+?)\*\*(?!\*)/.exec(src)
      const text = match?.[1].trim()
      if (!match || !text) return
      return { type: 'cjkStrong', raw: match[0], tokens: this.lexer.inlineTokens(text) }
    },
    renderer(token) {
      return `<strong>${this.parser.parseInline(token.tokens ?? [])}</strong>`
    },
  }],
}
const defaultMarked = new Marked(cjkStrong)

// 問答與個人筆記：僅允許無屬性的 HTML 換行，其餘原始 HTML 轉成文字。
const safeMarked = new Marked(cjkStrong, {
  renderer: {
    html: (html: string) => /^<br\s*\/?>\s*$/i.test(html) ? '<br>' : escapeHtml(html),
    link: (href: string, title: string | null | undefined, text: string) => {
      const ok = /^(https?:|mailto:|\/|#)/i.test(href ?? '')
      if (!ok) return text
      const t = title ? ` title="${escapeHtml(title)}"` : ''
      return `<a href="${escapeHtml(href)}"${t} target="_blank" rel="noopener noreferrer">${text}</a>`
    },
    image: (_href: string, _title: string | null, text: string) => escapeHtml(text),
  },
})

function mdWithMath(src: string, safe = false): string {
  if (!src) return ''
  const store: { tex: string; display: boolean }[] = []
  const stash = (tex: string, display: boolean) => {
    const key = 'zZmathZz' + store.length + 'zZendZz'
    store.push({ tex, display })
    return key
  }
  const s = src
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => stash(m, true))
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, m) => stash(m, true))
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, m) => stash(m, false))
    .replace(/(?<!\\)\$(?!\s)([^$\n]+?)(?<![\s\\])\$/g, (_, m) => stash(m, false))
  let html = (safe ? safeMarked : defaultMarked).parse(s, { async: false }) as string
  html = html.replace(/zZmathZz(\d+)zZendZz/g, (_, i) => {
    const { tex, display } = store[+i]
    const esc = tex.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    return `<span class="mx" data-d="${display ? 1 : 0}">${esc}</span>`
  })
  return callouts(html).replace(/<img src="/g, '<img loading="lazy" decoding="async" src="')
}

// Obsidian callout:> [!warning] 標題 → <blockquote class="callout callout-warning">
const CALLOUT_LABEL: Record<string, string> = {
  abstract: '摘要', info: '說明', tip: '提示', note: '註記', warning: '注意', danger: '風險', quote: '引用',
}
function callouts(html: string): string {
  return html.replace(
    /<blockquote>\s*<p>\[!(\w+)\][ \t]*([^\n<]*)/g,
    (_, type: string, title: string) => {
      const t = type.toLowerCase()
      const label = title.trim() || CALLOUT_LABEL[t] || t
      return `<blockquote class="callout callout-${t}"><p><strong class="callout-title">${label}</strong>`
    },
  )
}

// LLM 生成筆記常見的 LaTeX 筆誤:text mode 底線未轉義
function texFixup(tex: string): string {
  return tex.replace(
    /(\\(?:text|texttt|textbf|textit|textsf|mathrm|operatorname)\{[^{}]*\})/g,
    (seg) => seg.replace(/\\_/g, '\x00').replace(/_/g, '\\_').replace(/\x00/g, '\\_'),
  )
}

function renderMath(root: HTMLElement) {
  root.querySelectorAll<HTMLElement>('span.mx').forEach((n) => {
    const tex = n.textContent ?? ''
    const opts = (strict: boolean) => ({
      displayMode: n.dataset.d === '1',
      throwOnError: strict,
      strict: 'ignore' as const,
    })
    try { katex.render(tex, n, opts(true)) }
    catch {
      try { katex.render(texFixup(tex), n, opts(true)) }
      catch {
        try { katex.render(tex, n, opts(false)) }
        catch { n.classList.add('mx-err') }
      }
    }
    n.classList.remove('mx')
  })
}

// 圖說以分號分隔的說明各自換行；保留行內格式、公式與程式碼。
function splitFigureCaption(caption: HTMLElement) {
  const walker = document.createTreeWalker(caption, NodeFilter.SHOW_TEXT)
  const nodes: Text[] = []
  while (walker.nextNode()) {
    const node = walker.currentNode as Text
    if (!node.parentElement?.closest('code, pre, .mx, .katex') && /[；;]\s*\S/.test(node.data)) nodes.push(node)
  }
  for (const node of nodes) {
    const fragment = document.createDocumentFragment()
    node.data.split(/(?<=[；;])\s*/).forEach((part, index) => {
      if (index) fragment.append(document.createElement('br'))
      fragment.append(document.createTextNode(part))
    })
    node.replaceWith(fragment)
  }
  if (nodes.length) caption.classList.add('figure-caption-split')
}

export default function MarkdownMath({ src, className, safe }: { src: string; className?: string; safe?: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  const [image, setImage] = useState<{ src: string; alt: string } | null>(null)
  const html = useMemo(() => ({ __html: DOMPurify.sanitize(mdWithMath(src, safe), { USE_PROFILES: { html: true }, ADD_ATTR: ['target', 'loading', 'decoding'] }) }), [src, safe])
  const { resolved: theme } = useTheme()

  useEffect(() => {
    if (!ref.current) return
    ref.current.querySelectorAll<HTMLElement>('p > img + em').forEach(splitFigureCaption)
    renderMath(ref.current)
    ref.current.querySelectorAll<HTMLImageElement>('img[src]').forEach((img) => {
      const paper = /^https:\/\/arxiv\.org\/html\/(\d{4}\.\d{4,5}(?:v\d+)?)\//.exec(img.src)?.[1]
      if (paper) {
        const original = () => {
          const link = document.createElement('a')
          link.href = 'https://arxiv.org/html/' + paper
          link.textContent = img.alt + ' 載入失敗，查看 arXiv 原文'
          link.target = '_blank'
          link.rel = 'noopener noreferrer'
          img.replaceWith(link)
        }
        img.onerror = original
        if (img.complete && !img.naturalWidth) original()
      }
      img.classList.add('md-image-zoom')
      img.tabIndex = 0
      img.setAttribute('role', 'button')
      img.setAttribute('aria-haspopup', 'dialog')
      img.setAttribute('aria-label', img.alt ? `放大圖片：${img.alt}` : '放大圖片')
    })
  }, [html])

  // 放在獨立 effect:切換主題只重畫圖,不重跑 KaTeX
  useEffect(() => {
    if (ref.current) renderMermaid(ref.current, theme)
  }, [html, theme])

  const openImage = (img: HTMLImageElement) => {
    img.focus({ preventScroll: true })
    setImage({ src: img.currentSrc || img.src, alt: img.alt })
  }

  return (
    <>
      <div
        ref={ref}
        className={`md ${className ?? ''}`}
        dangerouslySetInnerHTML={html}
        onClick={(event) => {
          const img = event.target
          if (!(img instanceof HTMLImageElement) || !img.classList.contains('md-image-zoom')) return
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
          event.preventDefault()
          event.stopPropagation()
          openImage(img)
        }}
        onKeyDown={(event) => {
          const img = event.target
          if (!(img instanceof HTMLImageElement) || !img.classList.contains('md-image-zoom')) return
          if (event.key !== 'Enter' && event.key !== ' ') return
          event.preventDefault()
          openImage(img)
        }}
      />
      {image && <ImagePreview {...image} onClose={() => setImage(null)} />}
    </>
  )
}
