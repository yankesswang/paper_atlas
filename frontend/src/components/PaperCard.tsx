import { Link } from 'react-router-dom'
import { NotePencil } from '@phosphor-icons/react'
import type { Paper } from '../types'
import { PaperLibraryActions } from './library'

export const paperHref = (conf: string, id: string | number) =>
  `/paper/${encodeURIComponent(conf)}/${encodeURIComponent(String(id))}`

const HIGHLIGHT_TYPES = new Set(['oral', 'spotlight', 'highlight'])

export function PaperMeta({ venue, type, topic, llm, note }: {
  venue: string; type: string; topic?: string; llm?: boolean; note?: boolean
}) {
  return (
    <div className="meta">
      <span className="tag tag-venue">{venue}</span>
      {type && <span className={`tag ${HIGHLIGHT_TYPES.has(type) ? 'tag-hl' : ''}`}>{type}</span>}
      {llm && <span className="tag tag-acc">LLM</span>}
      {note && <span className="tag tag-ok"><NotePencil size={13} weight="bold" />筆記</span>}
      {topic && <span className="tag tag-plain">{topic.split('->')[0]}</span>}
    </div>
  )
}

export default function PaperCard({ p, index }: { p: Paper; index?: number }) {
  const tags = Array.isArray(p.tech_tags) ? p.tech_tags : []
  // 標題連結覆蓋整張卡片，操作按鈕放在連結上方。
  return (
    <article className={`pcard ${index == null ? 'no-idx' : ''}`}>
      {index != null && <span className="pcard-idx" aria-label={`來源 ${index}`}>{index}</span>}
      <Link to={paperHref(p.conf, p.id)} className="pcard-title pcard-link">{p.title_zh || p.title}</Link>
      {p.title_zh && <div className="pcard-en">{p.title}</div>}
      <PaperLibraryActions paper={p} />
      <PaperMeta venue={p.venue} type={p.type} topic={p.category ? (p.subcategory ? `${p.category} · ${p.subcategory}` : p.category) : p.topic}
        llm={p.llm_related === 'yes'} note={!!p.note_path} />
      {p.insight
        ? <p className="pcard-body">{p.insight}</p>
        : p.abstract && <p className="pcard-body dim">{p.abstract}</p>}
      {tags.length > 0 && (
        <div className="pcard-tags">
          {tags.slice(0, 5).map((t) => <span key={t}>{t}</span>)}
        </div>
      )}
    </article>
  )
}
