// 完整版筆記:<conf>_<id>.md 放在這個資料夾,論文頁就會出現「原始版 / 完整版 / 左右對照」切換。
// 同一篇有兩種做法要比較時,另存一份 <conf>_<id>.full.md:原本那份改標「補丁版」,.full.md 是「完整版」。
// 完整版要沿用原始版的標題與順序,只在原位置擴充:讀者不必重新熟悉格式,左右對照也靠標題對齊。
// 不放在 notes/:那裡的每個 .md 都會被知識圖、索引與去重當成一篇獨立的論文筆記。
const files = import.meta.glob<string>('./*.md', { query: '?raw', import: 'default' })

export type NoteVersion = { key: 'patch' | 'full'; label: string; load: () => Promise<string> }

export function noteVersions(conf: string, id: string): NoteVersion[] {
  const main = files[`./${conf}_${id}.md`]
  const second = files[`./${conf}_${id}.full.md`]
  if (!main) return []
  if (!second) return [{ key: 'full', label: '完整版', load: main }]
  return [{ key: 'patch', label: '補丁版', load: main }, { key: 'full', label: '完整版', load: second }]
}
