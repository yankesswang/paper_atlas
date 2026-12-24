import { Fragment, type ReactNode } from 'react'
import ObsidianNote, { splitFrontmatter, type NotePaperRef } from './ObsidianNote'

// 完整版沿用原始版的標題與順序再擴充,所以用標題編號(30 秒、一、2.1…)就能逐段對齊
const SECTION = /^(?=#{1,2} (?:[一二三四五六七八九十]+、|\d))/m

function sections(md: string): Map<string, string> {
  const out = new Map<string, string>()
  for (const part of splitFrontmatter(md).body.split(SECTION)) {
    const key = /^#{1,2} ([一二三四五六七八九十]+|[\d.]+)/.exec(part)?.[1] ?? ''
    if (part.trim()) out.set(key, (out.get(key) ?? '') + part)
  }
  return out
}

type Side = { label: string; head: ReactNode; md: string }

/** 兩個版本左右對照:同一標題放在同一列,只有一邊有的段落,另一邊留白 */
export default function NotePair({ sides, papers }: { sides: [Side, Side]; papers?: NotePaperRef[] }) {
  const left = sections(sides[0].md)
  const right = sections(sides[1].md)
  const keys = [...right.keys()]
  let at = 0
  for (const key of left.keys()) {
    const found = keys.indexOf(key)
    if (found < 0) keys.splice(at, 0, key)
    at = (found < 0 ? at : found) + 1
  }
  return (
    <div className="note-pair">
      {sides.map((side, i) => <div key={i} className="note-pair-head">{side.head}</div>)}
      {keys.map((key) => (
        <Fragment key={key}>
          {[left, right].map((parts, i) => (
            <div key={i} className="note-pair-cell" data-label={sides[i].label}>
              {parts.has(key) && <ObsidianNote src={parts.get(key)!} meta={false} papers={papers} />}
            </div>
          ))}
        </Fragment>
      ))}
    </div>
  )
}
