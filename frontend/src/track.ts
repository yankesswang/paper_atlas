import { api } from './api/client'

/* 產品指標：記錄關鍵操作（比較、補筆記、寫作工具），失敗時靜默忽略，不影響使用。
   只送事件名稱與少量數值，不送問題內容或論文全文。 */
export type TrackProps = Record<string, string | number | boolean | null | undefined>

const SESSION_KEY = 'pa.session'
function session(): string {
  try {
    let s = sessionStorage.getItem(SESSION_KEY)
    if (!s) { s = Math.random().toString(36).slice(2, 12); sessionStorage.setItem(SESSION_KEY, s) }
    return s
  } catch { return 'anon' }
}

export function track(name: string, props: TrackProps = {}) {
  void api.post('/api/events', { name, props, session: session() }).catch(() => undefined)
}
