import { Link, useLocation } from 'react-router-dom'
import { CaretRight } from '@phosphor-icons/react'

/* 會議 scope → 顯示名稱(主題整合、論文頁共用) */
export const SCOPE_LABEL: Record<string, string> = {
  emnlp2026: 'EMNLP 2026', neurips2026: 'NeurIPS 2026', cvpr2026: 'CVPR 2026', icml2026: 'ICML 2026',
  iclr2026: 'ICLR 2026', acl2026: 'ACL 2026', all: '跨會議（全部）', synthesis: '問題融合',
}

/* 主題頁麵包屑:主題整合 › 會議 / 問題融合 › 大主題 › 目前頁面(最後一段不可點) */
export type CrumbItem = { label: string; to?: string }

/** linkLast:最後一段也做成連結(頁面標題已在下方大標題顯示時,路徑只列到上一層) */
export default function Crumbs({ items, className = '', linkLast = false }: { items: CrumbItem[]; className?: string; linkLast?: boolean }) {
  return (
    <nav className={`topic-crumbs ${className}`.trim()} aria-label="目前位置">
      <ol>
        {items.map((it, i) => {
          const last = i === items.length - 1 && !linkLast
          return (
            <li key={i}>
              {i > 0 && <CaretRight size={11} aria-hidden />}
              {it.to && !last
                ? <Link to={it.to}>{it.label}</Link>
                : <span className={last ? 'is-current' : ''} aria-current={last ? 'page' : undefined} title={it.label}>{it.label}</span>}
            </li>
          )
        })}
      </ol>
    </nav>
  )
}

/* 側欄導覽:網址開頭 → [分組, 頁名](與 Layout 的 NAV 同步;越長的前綴放越前面) */
const NAV_TRAIL: [string, string, string][] = [
  ['/digest', '每日動態', 'AI Digest'],
  ['/news', '每日動態', '新聞庫'],
  ['/repos', '每日動態', 'Repo 解析'],
  ['/browse', '論文探索', '篩選瀏覽'],
  ['/recommend', '論文探索', '興趣推薦'],
  ['/notes', '每日動態', '筆記專區'],
  ['/library', '論文探索', '共享收藏'],
  ['/topics', '研究脈絡', '主題整合'],
  ['/fusions', '研究脈絡', '問題融合'],
  ['/knowledge', '研究脈絡', '知識網'],
  ['/concepts', '研究脈絡', '概念整合'],
  ['/tree', '研究脈絡', '分類樹'],
  ['/map', '研究脈絡', '研究地圖'],
  ['/calendar', '會議與統計', '會議時程'],
  ['/venues', '會議與統計', '會議管理'],
  ['/stats', '會議與統計', '統計全景'],
  ['/x-articles', '工作', 'X 長文工作台'],
  ['/writing', '工作', '寫作助手'],
  ['/jobs', '工作', '進度中心'],
]

/** 某個頁面在側欄中的位置:[頁面(可點回該頁首頁)];側欄分組名(研究脈絡…)不列入路徑 */
export function navTrail(path: string): CrumbItem[] {
  if (path === '/' || path === '') return [{ label: '搜尋問答', to: '/' }]
  const hit = NAV_TRAIL.find(([pre]) => path === pre || path.startsWith(pre + '/'))
  return hit ? [{ label: hit[2], to: hit[0] }] : []
}

/* 依網址自動產生完整路徑:分組 › 頁面 › (子頁)。子頁可由 extra 指定,
   否則依網址推得(/repos/:owner/:name → owner/name;/venues/new → 新增會議) */
export function AutoCrumbs({ extra }: { extra?: CrumbItem[] }) {
  const { pathname } = useLocation()
  const base = navTrail(pathname)
  if (!base.length) return null
  let more = extra
  if (!more) {
    const seg = pathname.split('/').filter(Boolean).map(decodeURIComponent)
    if (seg[0] === 'repos' && seg.length >= 3) more = [{ label: `${seg[1]}/${seg[2]}` }]
    else if (seg[0] === 'venues' && seg[1] === 'new') more = [{ label: '新增會議' }]
    else more = []
  }
  // 只有一層(頁面本身)時,路徑和下方大標題重複 → 不顯示
  if (!more.length) return null
  return <Crumbs className="crumbs-auto" items={[...base, ...more]} />
}
