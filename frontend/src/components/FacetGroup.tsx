import { useState } from 'react'
import { CaretDown } from '@phosphor-icons/react'
import type { FacetValue } from '../types'
import { fmt } from './ui'

export default function FacetGroup({ title, items, selected, onToggle, initial = 8, defaultOpen = true }: {
  title: string; items: FacetValue[]; selected: string[]; onToggle: (v: string) => void
  initial?: number; defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(defaultOpen || selected.length > 0)
  const [all, setAll] = useState(false)
  if (!items.length) return null
  // 依計數排序後,已勾選的項目可能掉到後面;摺疊時仍要顯示,才能取消勾選
  const shown = all ? items : items.filter((it, i) => i < initial || selected.includes(it.v))
  return (
    <div className="fgroup">
      <button type="button" className="fgroup-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        {title}{selected.length > 0 && <span className="tag tag-acc" style={{ marginLeft: 8 }}>{selected.length}</span>}
        <CaretDown size={14} style={{ marginLeft: 'auto' }} />
      </button>
      {open && (
        <div>
          {shown.map((it) => (
            <label key={it.v} className={`fopt ${it.n === 0 && !selected.includes(it.v) ? 'fopt-zero' : ''}`}>
              <input type="checkbox" checked={selected.includes(it.v)} onChange={() => onToggle(it.v)} />
              <span className="lbl" title={it.v}>{it.v}</span>
              <span className="cnt">{fmt(it.n)}</span>
            </label>
          ))}
          {items.length > initial && (
            <button type="button" className="fmore" onClick={() => setAll(!all)}>
              {all ? '收合' : `顯示全部 ${items.length} 項`}
            </button>
          )}
        </div>
      )}
    </div>
  )
}
