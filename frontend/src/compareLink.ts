/* 「比較引用論文」：從問答回答帶著原問題與引用論文進入問題融合。
   帶入的論文在網址上（/fusions?compare=…&q=…），重新整理頁面也能接著做。 */

export const COMPARE_MIN = 2
export const COMPARE_MAX = 15

type SourceLike = { conf: string; id: string | number }

/** 依引用編號順序取出論文 id（conf:id），重複引用只算一篇。 */
export function citedPaperIds(sources: SourceLike[], cited: Iterable<number>): string[] {
  const nums = [...cited].filter((n) => n >= 1 && n <= sources.length).sort((a, b) => a - b)
  const ids: string[] = []
  for (const n of nums) {
    const p = sources[n - 1]
    const key = `${p.conf}:${p.id}`
    if (!ids.includes(key)) ids.push(key)
  }
  return ids
}

export function compareHref(question: string, ids: string[]): string {
  const sp = new URLSearchParams()
  sp.set('compare', ids.slice(0, COMPARE_MAX).join(','))
  if (question.trim()) sp.set('q', question.trim())
  return `/fusions?${sp.toString()}`
}

export type ComparePreset = { question: string; ids: string[]; dropped: number }

/** 解析網址上的比較預設；沒有 compare 參數時回傳 null。 */
export function parseCompare(sp: URLSearchParams): ComparePreset | null {
  const raw = sp.get('compare')
  if (!raw) return null
  const all = [...new Set(raw.split(',').map((s) => s.trim()).filter((s) => s.includes(':')))]
  if (all.length === 0) return null
  return {
    question: (sp.get('q') || '').slice(0, 500),
    ids: all.slice(0, COMPARE_MAX),
    dropped: Math.max(0, all.length - COMPARE_MAX),
  }
}
