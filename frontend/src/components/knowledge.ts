// 關係類型 → 中文標籤 / 顏色索引(對應 useChartTokens().cat)
export const REL_LABEL: Record<string, string> = {
  builds_on: '延伸自', same_problem_diff_method: '同問題不同方法', contradicts: '結論相左',
  complementary: '互補', applies: '應用了',
}
export const REL_LABEL_INV: Record<string, string> = { builds_on: '被延伸於', applies: '被應用於' }
export const REL_COLOR_IDX: Record<string, number> = {
  builds_on: 0, same_problem_diff_method: 2, contradicts: 6, complementary: 5, applies: 1,
}
export const relLabel = (rel: string, outgoing = true) =>
  (!outgoing && REL_LABEL_INV[rel]) || REL_LABEL[rel] || rel
export const shortTitle = (t: string) => t.split(/[:：]/)[0].trim().slice(0, 48)
