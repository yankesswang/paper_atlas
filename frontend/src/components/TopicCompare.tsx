import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getTopicSnapshots, type TopicCompareMetrics, type TopicSnapshotItem } from '../api/client'
import ObsidianNote from './ObsidianNote'
import { ErrorState, TextSkeleton, fmt } from './ui'

type Mode = 'pair' | 'diff'
type Section = { key: string; title: string; md: string }
type PairedRow = { key: string; title: string; before: string; after: string; same: boolean }
type DiffLine = { kind: 'same' | 'add' | 'del'; text: string }

const stripHead = (md: string) =>
  (md || '').replace(/^---\n[\s\S]*?\n---\n\s*(?:# [^\n]*\n+)?(?:> [^\n]*\n)*/, '').trim()

const normHeading = (h: string) =>
  h.replace(/[（(][^）)]*[）)]/g, '').replace(/\s+/g, '').trim()

function splitSections(rawMd: string): Section[] {
  const body = stripHead(rawMd)
  if (!body) return []
  const parts = body.split(/^(?=## )/m)
  const out: Section[] = []
  parts.forEach((part, idx) => {
    const trimmed = part.trim()
    if (!trimmed) return
    const m = trimmed.match(/^##\s+([^\n]+)/)
    if (m) {
      const title = m[1].trim()
      out.push({ key: normHeading(title) || `sec-${idx}`, title, md: trimmed })
    } else {
      out.push({ key: '__intro__', title: '前言', md: trimmed })
    }
  })
  return out
}

function alignSections(beforeMd: string, afterMd: string): PairedRow[] {
  const left = splitSections(beforeMd)
  const right = splitSections(afterMd)
  const leftMap = new Map<string, Section>()
  for (const s of left) leftMap.set(s.key, s)
  const usedLeft = new Set<string>()
  const rows: PairedRow[] = []

  // 先依改後章節順序對齊，再把只在舊版出現的章節穿插補上
  for (const r of right) {
    const l = leftMap.get(r.key)
    if (l) usedLeft.add(l.key)
    const lmd = l?.md ?? ''
    const rmd = r.md
    rows.push({ key: r.key, title: r.title, before: lmd, after: rmd, same: lmd.trim() === rmd.trim() })
  }
  for (const l of left) {
    if (usedLeft.has(l.key)) continue
    rows.push({ key: `old:${l.key}`, title: l.title, before: l.md, after: '', same: false })
  }
  return rows
}

function lineDiff(beforeText: string, afterText: string): DiffLine[] {
  const a = beforeText ? beforeText.split('\n') : []
  const b = afterText ? afterText.split('\n') : []
  // 若超過 700 行，避免 O(N*M) 記憶體膨脹，退回逐行對照
  if (a.length * b.length > 490_000) {
    const out: DiffLine[] = []
    const maxLen = Math.max(a.length, b.length)
    for (let i = 0; i < maxLen; i++) {
      if (a[i] === b[i]) {
        if (a[i] !== undefined) out.push({ kind: 'same', text: a[i] })
      } else {
        if (a[i] !== undefined) out.push({ kind: 'del', text: a[i] })
        if (b[i] !== undefined) out.push({ kind: 'add', text: b[i] })
      }
    }
    return out
  }
  const n = a.length
  const m = b.length
  const dp: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1])
    }
  }
  const out: DiffLine[] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      out.push({ kind: 'same', text: a[i++] })
      j++
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      out.push({ kind: 'del', text: a[i++] })
    } else {
      out.push({ kind: 'add', text: b[j++] })
    }
  }
  while (i < n) out.push({ kind: 'del', text: a[i++] })
  while (j < m) out.push({ kind: 'add', text: b[j++] })
  return out
}

function fmtDate(iso?: string | null): string {
  if (!iso) return ''
  return String(iso).slice(0, 10)
}

function metricDeltas(before: TopicCompareMetrics, after: TopicCompareMetrics): string[] {
  const out: string[] = []
  if (before.style !== after.style) {
    out.push(`風格 ${before.style} → ${after.style}`)
  } else if (before.revision && after.revision && before.revision !== after.revision) {
    out.push(`版本 v${before.revision} → v${after.revision}`)
  }
  if (before.md_chars !== after.md_chars) {
    out.push(`字數 ${fmt(before.md_chars)} → ${fmt(after.md_chars)}`)
  }
  if (before.section_count !== after.section_count) {
    out.push(`章節 ${before.section_count} → ${after.section_count}`)
  }
  if (before.wiki_links !== after.wiki_links) {
    out.push(`引用 ${before.wiki_links} → ${after.wiki_links}`)
  }
  if (after.papers_read != null) {
    const deep = after.deep_read != null ? `（深讀 ${after.deep_read}）` : ''
    out.push(`細讀 ${after.papers_read} 篇${deep}`)
  }
  if (after.outliers != null && after.outliers > 0) {
    out.push(`離群分流 ${after.outliers} 篇`)
  }
  if (before.single_source_relations != null || after.single_source_relations != null) {
    out.push(`單篇假關係 ${before.single_source_relations ?? 0} → ${after.single_source_relations ?? 0}`)
  }
  if (before.sparse_cells != null || after.sparse_cells != null) {
    out.push(`稀疏矩陣格 ${before.sparse_cells ?? 0} → ${after.sparse_cells ?? 0}`)
  }
  if (after.unsupported_after != null) {
    out.push(`未佐證數字 ${after.unsupported_after}`)
  }
  if (after.critic_applied != null && after.critic_applied > 0) {
    out.push(`審稿修正 ${after.critic_applied} 處`)
  }
  return out
}

export default function TopicCompare({ topicId }: { topicId: string }) {
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['topic-snapshots', topicId],
    queryFn: () => getTopicSnapshots(topicId),
  })
  const [snapId, setSnapId] = useState<string>('')
  const [mode, setMode] = useState<Mode>('pair')
  const [onlyChanged, setOnlyChanged] = useState(false)

  const snapshots = data?.snapshots ?? []
  useEffect(() => {
    setSnapId(snapshots[0]?.id ?? '')
  }, [topicId, snapshots])

  const picked: TopicSnapshotItem | undefined =
    snapshots.find((s) => s.id === snapId) ?? snapshots[0]

  const rows = useMemo(
    () => (picked && data ? alignSections(picked.md, data.current.md) : []),
    [picked, data],
  )
  const visibleRows = useMemo(
    () => (onlyChanged ? rows.filter((r) => !r.same) : rows),
    [rows, onlyChanged],
  )
  const changedCount = useMemo(() => rows.filter((r) => !r.same).length, [rows])
  const deltas = useMemo(
    () => (picked && data ? metricDeltas(picked.metrics, data.current.metrics) : []),
    [picked, data],
  )

  if (isLoading) return <TextSkeleton lines={10} />
  if (error) return <ErrorState error={error} onRetry={() => refetch()} />
  if (!data) return null

  // 尚無全文快照（例如快照機制上線前已完成升級的融合頁）：改顯示版本演進對照
  if (!picked) {
    const revs = data.revisions ?? []
    return (
      <section className="tc-wrap tc-empty">
        <p className="dim">
          此筆記尚無升級前的全文快照（舊版在啟用快照封存前已覆寫）；下次重跑或增量更新時會自動保留前後版本供並排對照。
        </p>
        {revs.length > 0 && (
          <div className="tc-revs">
            {revs.map((rv) => (
              <div key={rv.revision} className="tc-rev-row">
                <div className="tc-rev-meta">
                  <b>v{rv.revision}</b>
                  <span>{fmtDate(rv.created_at)}</span>
                  <span>{rv.paper_count} 篇</span>
                </div>
                <div className="tc-rev-body">
                  <strong>{rv.change_summary}</strong>
                  {rv.belief_shift && <p>{rv.belief_shift}</p>}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    )
  }

  const beforeLabel = `${picked.label}${fmtDate(picked.source_updated_at || picked.captured_at) ? ` · ${fmtDate(picked.source_updated_at || picked.captured_at)}` : ''}`
  const afterLabel = `${data.current.label}${fmtDate(data.current.updated_at) ? ` · ${fmtDate(data.current.updated_at)}` : ''}`

  return (
    <section className="tc-wrap">
      <div className="tc-bar">
        <div className="tc-pick">
          {snapshots.length > 1 ? (
            <label className="tc-select-wrap">
              <span className="dim">改前版本</span>
              <select value={picked.id} onChange={(e) => setSnapId(e.target.value)} aria-label="選擇改前快照">
                {snapshots.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}（{fmtDate(s.source_updated_at || s.captured_at)}）
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <span className="dim">{beforeLabel} → {afterLabel}</span>
          )}
        </div>
        <div className="tc-controls">
          <label className="tc-check">
            <input type="checkbox" checked={onlyChanged} onChange={(e) => setOnlyChanged(e.target.checked)} />
            僅看變更（{changedCount}/{rows.length}）
          </label>
          <div className="seg" role="group" aria-label="對比模式">
            <button type="button" className={mode === 'pair' ? 'on' : ''} aria-pressed={mode === 'pair'} onClick={() => setMode('pair')}>
              並排對照
            </button>
            <button type="button" className={mode === 'diff' ? 'on' : ''} aria-pressed={mode === 'diff'} onClick={() => setMode('diff')}>
              文字差異
            </button>
          </div>
        </div>
      </div>

      {deltas.length > 0 && (
        <div className="tc-metrics" aria-label="前後指標變化">
          {deltas.map((d, i) => <span key={i}>{d}</span>)}
        </div>
      )}

      {visibleRows.length === 0 ? (
        <p className="dim" style={{ marginTop: 16 }}>前後版本正文內容完全一致。</p>
      ) : mode === 'pair' ? (
        <div className="note-pair tc-pair">
          <div className="note-pair-head">改前 · {beforeLabel}</div>
          <div className="note-pair-head">改後 · {afterLabel}</div>
          {visibleRows.map((row) => (
            <div key={row.key} style={{ display: 'contents' }}>
              <div className={`note-pair-cell${row.same ? ' tc-same' : ''}`} data-label={`改前 · ${picked.label}`}>
                {row.before ? <ObsidianNote src={row.before} /> : <p className="tc-missing">（舊版無「{row.title}」章節）</p>}
              </div>
              <div className={`note-pair-cell${row.same ? ' tc-same' : ''}`} data-label={`改後 · ${data.current.label}`}>
                {row.after ? <ObsidianNote src={row.after} /> : <p className="tc-missing">（新版已移除「{row.title}」章節）</p>}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="tc-diff-list">
          {visibleRows.map((row) => {
            const lines = lineDiff(row.before, row.after)
            return (
              <div key={row.key} className="tc-diff-sec">
                <div className="tc-diff-h">
                  <span>{row.title}</span>
                  {row.same && <span className="dim">無變更</span>}
                </div>
                {!row.same && (
                  <div className="tc-diff-lines">
                    {lines.map((ln, idx) => (
                      <div key={idx} className={`tc-diff-ln is-${ln.kind}`}>
                        <span className="tc-diff-sign" aria-hidden>
                          {ln.kind === 'add' ? '+' : ln.kind === 'del' ? '−' : ' '}
                        </span>
                        <span className="tc-diff-txt">{ln.text || '\u00A0'}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}
