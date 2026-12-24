import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  Notebook, SidebarSimple, ChatCircleText, Funnel, MapTrifold, TreeStructure, Lightbulb, ChartBar,
  Sun, Moon, Desktop, Compass, Buildings, CalendarDots, BookmarksSimple, Sparkle, Graph, Books, List, X, NewspaperClipping, Newspaper, ListChecks, NotePencil, GithubLogo, Intersect, Gear, PenNib, type Icon,
} from '@phosphor-icons/react'
import { useTheme, type ThemePref } from '../theme'
import { useNewTabLinks } from './newTabLinks'
import CompareTray from './CompareTray'

const NAV: { label: string; items: { to: string; label: string; icon: Icon }[] }[] = [
  { label: '每日動態', items: [
    { to: '/digest', label: 'AI Digest', icon: NewspaperClipping },
    { to: '/notes', label: '筆記專區', icon: Notebook },
    { to: '/news', label: '新聞庫', icon: Newspaper },
    { to: '/repos', label: 'Repo 解析', icon: GithubLogo },
  ] },
  { label: '論文探索', items: [
    { to: '/', label: '搜尋問答', icon: ChatCircleText },
    { to: '/browse', label: '篩選瀏覽', icon: Funnel },
    { to: '/recommend', label: '興趣推薦', icon: Sparkle },
    { to: '/library', label: '共享收藏', icon: BookmarksSimple },
  ] },
  { label: '研究脈絡', items: [
    { to: '/topics', label: '主題整合', icon: Books },
    { to: '/fusions', label: '問題融合', icon: Intersect },
    { to: '/knowledge', label: '知識網', icon: Graph },
    { to: '/concepts', label: '概念整合', icon: Lightbulb },
    { to: '/tree', label: '分類樹', icon: TreeStructure },
    { to: '/map', label: '研究地圖', icon: MapTrifold },
  ] },
  { label: '會議與統計', items: [
    { to: '/calendar', label: '會議時程', icon: CalendarDots },
    { to: '/venues', label: '會議管理', icon: Buildings },
    { to: '/stats', label: '統計全景', icon: ChartBar },
  ] },
  { label: '工作', items: [
    { to: '/writing', label: '寫作助手', icon: PenNib },
    { to: '/x-articles', label: 'X 長文工作台', icon: NotePencil },
    { to: '/jobs', label: '進度中心', icon: ListChecks },
    { to: '/settings', label: '系統設定', icon: Gear },
  ] },
]

const THEMES: { v: ThemePref; label: string; icon: Icon }[] = [
  { v: 'light', label: '淺色', icon: Sun },
  { v: 'system', label: '跟隨系統', icon: Desktop },
  { v: 'dark', label: '深色', icon: Moon },
]

export default function Layout() {
  const { pref, setPref } = useTheme()
  const loc = useLocation()
  useNewTabLinks()
  const [menuOpen, setMenuOpen] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
    try { return localStorage.getItem('paperatlas_sidebar_collapsed') === '1' } catch { return false }
  })
  useEffect(() => {
    try { localStorage.setItem('paperatlas_sidebar_collapsed', sidebarCollapsed ? '1' : '0') } catch { /* Keep the toggle usable when storage is unavailable. */ }
  }, [sidebarCollapsed])
  const menuToggle = useRef<HTMLButtonElement>(null)
  const mainRef = useRef<HTMLElement>(null)
  const first = useRef(true)

  // 換頁後把焦點移到主內容(螢幕閱讀器友善),並回到頂端
  useEffect(() => {
    if (first.current) { first.current = false; return }
    setMenuOpen(false)
    window.scrollTo(0, 0)
    mainRef.current?.focus({ preventScroll: true })
  }, [loc.pathname])

  const closeMenuOnCurrentPage = (to: string) => {
    if (!menuOpen || loc.pathname !== to) return
    setMenuOpen(false)
    mainRef.current?.focus({ preventScroll: true })
  }

  return (
    <div className={`app-shell${sidebarCollapsed ? ' sidebar-collapsed' : ''}`}>
      <a href="#main" className="skip-link">跳至主要內容</a>
      <aside className="sidebar"
        onBlur={(event) => {
          if (menuOpen && event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setMenuOpen(false)
        }}
        onKeyDown={(event) => {
          if (event.key !== 'Escape' || !menuOpen) return
          event.stopPropagation()
          setMenuOpen(false)
          menuToggle.current?.focus()
        }}>
        <div className="sidebar-head">
          <Link className="brand" to="/" aria-label="Paper Atlas" title="Paper Atlas" onClick={() => closeMenuOnCurrentPage('/')}>
            <span className="brand-mark"><Compass size={19} weight="bold" aria-hidden="true" /></span>
            <span className="brand-name">Paper Atlas</span>
          </Link>
          <button type="button" className="icon-btn sidebar-collapse" aria-label={sidebarCollapsed ? '展開側欄' : '收合側欄'}
            title={sidebarCollapsed ? '展開側欄' : '收合側欄'} aria-expanded={!sidebarCollapsed}
            aria-controls="sidebar-panel" onClick={() => setSidebarCollapsed(value => !value)}>
            <SidebarSimple size={19} aria-hidden="true" />
          </button>
        </div>
        <button className="nav-toggle" type="button" ref={menuToggle} aria-expanded={menuOpen}
          aria-controls="sidebar-panel" onClick={() => setMenuOpen(!menuOpen)}>
          {menuOpen ? <X size={18} aria-hidden="true" /> : <List size={18} aria-hidden="true" />}導覽
        </button>
        <div className="sidebar-panel" id="sidebar-panel" data-open={menuOpen}>
          <nav className="nav" aria-label="主要導覽">
            {NAV.map(({ label, items }, index) => (
              <div className="nav-group" key={label}>
                <div className="nav-group-label" id={`nav-group-${index}`}>{label}</div>
                <ul className="nav-list" aria-labelledby={`nav-group-${index}`}>
                  {items.map(({ to, label: itemLabel, icon: I }) => (
                    <li key={to}>
                      <NavLink to={to} end={to === '/'} className="nav-item" aria-label={itemLabel} title={itemLabel} onClick={() => closeMenuOnCurrentPage(to)}>
                        <I size={18} aria-hidden="true" /><span className="nav-item-label">{itemLabel}</span>
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </nav>
          <div className="sidebar-foot">
            <div className="theme-switch" role="group" aria-label="主題">
              {THEMES.map(({ v, label, icon: I }) => (
                <button key={v} aria-pressed={pref === v} aria-label={label} title={label}
                  onClick={() => setPref(v)}>
                  <I size={16} aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>
        </div>
      </aside>
      <main id="main" className="app-main" ref={mainRef} tabIndex={-1}>
        <Outlet />
        <CompareTray />
      </main>
    </div>
  )
}
