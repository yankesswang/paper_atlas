import { useEffect } from 'react'

/* 在論文 / 主題整合 / 概念整合 / 知識網 裡點「論文筆記」(/paper/...)→ 開新分頁,
   原本讀到一半的頁面(與捲動位置)留著不動。其他連結(子主題、概念、主題…)照常在原分頁。
   例外(仍在原分頁):麵包屑、側欄導覽、主題清單、返回鈕、分頁切換,以及同一頁內的連結。
   用 document 的 capture 階段攔截:比 React Router <Link> 與 ObsidianNote 的 onClick 早一步。 */
const SECTIONS = ['paper', 'topics', 'fusions', 'concepts', 'knowledge']
const CHROME = '.topic-crumbs, .sidebar, .topics-rail, .rail-back, .rail-open, .topics-back, [role="tablist"], .back'

const sectionOf = (path: string) => {
  const s = path.split('/')[1] ?? ''
  return SECTIONS.includes(s) ? s : ''
}

export function useNewTabLinks() {
  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
      const a = (e.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null
      if (!a || a.target === '_blank' || a.hasAttribute('download') || a.closest(CHROME)) return
      const href = a.getAttribute('href') ?? ''
      if (!href.startsWith('/') || href.startsWith('//')) return
      const here = window.location
      if (!sectionOf(here.pathname)) return
      const dest = new URL(href, here.origin)
      if (!dest.pathname.startsWith('/paper/') || dest.pathname === here.pathname) return
      e.preventDefault()
      e.stopPropagation()
      window.open(dest.pathname + dest.search + dest.hash, '_blank', 'noopener')
    }
    document.addEventListener('click', onClick, true)
    return () => document.removeEventListener('click', onClick, true)
  }, [])
}

/** 程式觸發的「打開」(按鈕)用:在新分頁開站內網址 */
export const openInNewTab = (path: string) => window.open(path, '_blank', 'noopener')
