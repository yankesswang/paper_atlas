import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import { paperHref } from './PaperCard'

type RepoPaper = { conf: string; id: string; title: string; title_zh: string; venue: string; has_note: boolean }

/** 論文對照程式碼：列出 code_url 指向這個 repo 的論文。沒有就不顯示。 */
export default function RepoPapers({ repo }: { repo: string }) {
  const q = useQuery({
    queryKey: ['repo-papers', repo.toLowerCase()],
    queryFn: async () => (await api.get<{ items: RepoPaper[] }>(`/api/repos/${repo}/papers`)).data.items,
    staleTime: 10 * 60_000,
  })
  if (!q.data?.length) return null
  return (
    <div className="repo-papers">
      <span className="dim">對應論文：</span>
      {q.data.map((p) => (
        <Link key={`${p.conf}:${p.id}`} to={paperHref(p.conf, p.id)} className="tag">
          {p.title_zh || p.title} · {p.venue}{p.has_note ? ' · 有筆記' : ''}
        </Link>
      ))}
    </div>
  )
}
