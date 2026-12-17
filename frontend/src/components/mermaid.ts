/* Markdown 內的 ```mermaid 區塊 → SVG 圖。
   mermaid 體積大，第一次遇到圖才動態載入；原始碼存在 data-src，切換深淺色主題時可重畫。
   securityLevel: 'strict' 會清理標籤內的 HTML 並停用 click 回呼(內容來自 LLM/外部服務)。 */
import type { Mermaid } from 'mermaid'

type Theme = 'light' | 'dark'

let loader: Promise<Mermaid> | null = null
let inited: Theme | null = null
let seq = 0
let queue: Promise<void> = Promise.resolve()

async function load(theme: Theme): Promise<Mermaid> {
  loader ??= import('mermaid').then((m) => m.default)
  const m = await loader
  if (inited !== theme) {
    m.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: theme === 'dark' ? 'dark' : 'default',
      fontFamily: '"Geist Variable", "Noto Sans TC", system-ui, sans-serif',
      flowchart: { htmlLabels: true, curve: 'basis' },
    })
    inited = theme
  }
  return m
}

/** 把 <pre><code class="language-mermaid"> 換成待繪製的 .mmd 容器 */
function collect(root: HTMLElement): HTMLElement[] {
  root.querySelectorAll<HTMLElement>('pre > code.language-mermaid').forEach((code) => {
    const box = document.createElement('div')
    box.className = 'mmd'
    box.dataset.src = code.textContent ?? ''
    box.setAttribute('role', 'img')
    box.setAttribute('aria-label', '架構圖')
    code.parentElement!.replaceWith(box)
  })
  return Array.from(root.querySelectorAll<HTMLElement>('.mmd'))
}

const escapeHtml = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

async function renderAll(boxes: HTMLElement[], theme: Theme) {
  const m = await load(theme)
  for (const box of boxes) {
    if (!box.isConnected || box.dataset.theme === theme) continue
    const src = box.dataset.src ?? ''
    const id = `mmd-${++seq}`
    try {
      const { svg } = await m.render(id, src)
      if (!box.isConnected) continue
      box.innerHTML = svg
      // mermaid 預設把圖縮到容器寬；寬圖（長時序圖）縮下去字會太小，改為原尺寸並橫向捲動
      const el = box.querySelector('svg')
      const natural = parseFloat(el?.style.maxWidth ?? '')
      if (el && natural > box.clientWidth) el.style.minWidth = `${natural}px`
      box.classList.remove('mmd-err')
    } catch (e) {
      document.getElementById(`d${id}`)?.remove()  // mermaid 失敗時殘留在 body 的暫存節點
      box.classList.add('mmd-err')
      box.innerHTML = `<div class="mmd-err-msg">圖表語法無法解析，顯示原始碼</div><pre><code>${escapeHtml(src)}</code></pre>`
      console.warn('mermaid render failed', e)
    }
    box.dataset.theme = theme
  }
}

export function renderMermaid(root: HTMLElement, theme: Theme): void {
  const boxes = collect(root)
  if (!boxes.length) return
  // mermaid.initialize 是全域設定，串成佇列避免不同主題的繪製交錯
  queue = queue.then(() => renderAll(boxes, theme)).catch((e) => console.warn('mermaid load failed', e))
}
