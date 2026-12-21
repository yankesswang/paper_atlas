import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { CaretDown, CaretUp, Intersect, X } from '@phosphor-icons/react'
import { COMPARE_MAX, COMPARE_MIN, compareHref } from '../compareLink'
import { tray, useTray, type TrayItem } from '../compareTray'
import { track } from '../track'

/** 「加入比較」切換鈕，用在論文卡片與研究地圖側欄。 */
export function CompareToggle({ item, size = 'sm' }: { item: TrayItem; size?: 'sm' | 'xs' }) {
  const items = useTray()
  const on = items.some((x) => x.id === item.id)
  const full = !on && items.length >= COMPARE_MAX
  return (
    <button type="button" className={`btn btn-${size} cmp-toggle${on ? ' on' : ''}`} aria-pressed={on}
      disabled={full} title={full ? `比較籃最多 ${COMPARE_MAX} 篇` : undefined}
      onClick={(e) => { e.preventDefault(); e.stopPropagation(); tray.toggle(item) }}>
      <Intersect size={13} />{on ? '已加入比較' : '加入比較'}
    </button>
  )
}

/** 畫面右下角的比較籃；有論文時才出現，在問題融合頁不顯示（避免和建立視窗重疊）。 */
export default function CompareTray() {
  const items = useTray()
  const nav = useNavigate()
  const { pathname } = useLocation()
  const [open, setOpen] = useState(false)
  if (items.length === 0 || pathname.startsWith('/fusions')) return null
  const go = () => {
    track('compare_open', { n: items.length, from: 'tray' })
    nav(compareHref('', items.map((x) => x.id)))
    tray.clear()
  }
  return (
    <aside className="cmp-tray" aria-label="比較籃">
      <div className="cmp-tray-bar">
        <button type="button" className="cmp-tray-toggle" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          <Intersect size={15} />比較籃 <b>{items.length}</b> 篇{open ? <CaretDown size={12} /> : <CaretUp size={12} />}
        </button>
        <button type="button" className="btn btn-primary btn-sm" disabled={items.length < COMPARE_MIN} onClick={go}
          title={items.length < COMPARE_MIN ? `至少選 ${COMPARE_MIN} 篇` : undefined}>
          比較所選論文
        </button>
      </div>
      {open && (
        <ul className="cmp-tray-list">
          {items.map((x) => (
            <li key={x.id}>
              <span>{x.title}</span>
              <button type="button" className="icon-btn" aria-label={`移除 ${x.title}`} onClick={() => tray.remove(x.id)}><X size={12} /></button>
            </li>
          ))}
          <li className="cmp-tray-clear"><button type="button" className="btn btn-quiet btn-sm" onClick={() => tray.clear()}>清空</button></li>
        </ul>
      )}
    </aside>
  )
}
