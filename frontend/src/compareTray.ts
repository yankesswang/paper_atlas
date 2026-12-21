import { useSyncExternalStore } from 'react'
import { COMPARE_MAX } from './compareLink'

/* 比較籃：在篩選瀏覽、研究地圖、搜尋結果勾選論文，最後一起帶進問題融合。
   存在 sessionStorage，換頁不會消失，關掉分頁就清空。 */
export type TrayItem = { id: string; title: string }

const KEY = 'pa.compareTray'
const listeners = new Set<() => void>()
let items: TrayItem[] = (() => {
  try { return JSON.parse(sessionStorage.getItem(KEY) || '[]') as TrayItem[] } catch { return [] }
})()

function commit(next: TrayItem[]) {
  items = next
  try { sessionStorage.setItem(KEY, JSON.stringify(next)) } catch { /* 無痕模式 */ }
  listeners.forEach((l) => l())
}

export const tray = {
  has: (id: string) => items.some((x) => x.id === id),
  /** 加入或移除；滿 15 篇時回傳 false 不加入。 */
  toggle(item: TrayItem): boolean {
    if (tray.has(item.id)) { commit(items.filter((x) => x.id !== item.id)); return true }
    if (items.length >= COMPARE_MAX) return false
    commit([...items, item])
    return true
  },
  remove: (id: string) => commit(items.filter((x) => x.id !== id)),
  clear: () => commit([]),
}

export function useTray(): TrayItem[] {
  return useSyncExternalStore(
    (l) => { listeners.add(l); return () => { listeners.delete(l) } },
    () => items,
  )
}
