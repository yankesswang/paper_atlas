import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'

export type ThemePref = 'system' | 'light' | 'dark'
type Resolved = 'light' | 'dark'

const KEY = 'paperatlas_theme'
const mq = () => window.matchMedia('(prefers-color-scheme: dark)')

function readPref(): ThemePref {
  try {
    const v = localStorage.getItem(KEY)
    return v === 'light' || v === 'dark' ? v : 'system'
  } catch {
    return 'system'
  }
}

const Ctx = createContext<{ pref: ThemePref; resolved: Resolved; setPref: (p: ThemePref) => void } | null>(null)

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [pref, setPrefState] = useState<ThemePref>(readPref)
  const [sysDark, setSysDark] = useState(() => mq().matches)

  useEffect(() => {
    const m = mq()
    const on = (e: MediaQueryListEvent) => setSysDark(e.matches)
    m.addEventListener('change', on)
    return () => m.removeEventListener('change', on)
  }, [])

  useEffect(() => {
    const root = document.documentElement
    if (pref === 'system') delete root.dataset.theme
    else root.dataset.theme = pref
    try {
      if (pref === 'system') localStorage.removeItem(KEY)
      else localStorage.setItem(KEY, pref)
    } catch { /* 私密模式等：僅當次有效 */ }
  }, [pref])

  const resolved: Resolved = pref === 'system' ? (sysDark ? 'dark' : 'light') : pref
  return <Ctx.Provider value={{ pref, resolved, setPref: setPrefState }}>{children}</Ctx.Provider>
}

export function useTheme() {
  const v = useContext(Ctx)
  if (!v) throw new Error('useTheme must be used within ThemeProvider')
  return v
}

/* ECharts 無法讀 CSS 變數，這裡維護與 index.css 對齊的圖表色票。 */
const CHART = {
  light: {
    text: '#4a5565', faint: '#6b7685', line: '#e3e7ec', axis: '#cfd6de',
    accent: '#2557d6', tooltipBg: '#ffffff', tooltipBorder: '#cfd6de', tooltipText: '#18202b',
    // 類別色：色盲友善、在淺底上皆 ≥3:1
    cat: ['#2557d6', '#c2570c', '#0f7d73', '#a3368f', '#6b7a12', '#6b5bd2', '#b42d3c'],
  },
  dark: {
    text: '#b3bcc8', faint: '#8792a1', line: '#242b35', axis: '#333c48',
    accent: '#6d9bff', tooltipBg: '#1a2028', tooltipBorder: '#333c48', tooltipText: '#e8ecf1',
    cat: ['#6d9bff', '#f0923f', '#3cc4b4', '#e07ad0', '#b6c64a', '#a597ff', '#f07080'],
  },
}

export const CHART_FONT = '"Geist Variable", "Noto Sans TC", system-ui, sans-serif'

/** 會議代碼 → 顯示名稱:icml2026 → ICML 2026、neurips2025 → NeurIPS 2025 */
export function confLabel(code: string) {
  const m = /^([a-z]+)(\d{4})$/i.exec(code)
  if (!m) return code.toUpperCase()
  const name = m[1].toLowerCase() === 'neurips' ? 'NeurIPS' : m[1].toUpperCase()
  return `${name} ${m[2]}`
}

export function useChartTokens() {
  return CHART[useTheme().resolved]
}
