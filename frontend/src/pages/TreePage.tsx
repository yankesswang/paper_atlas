import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { CaretRight, TreeStructure } from '@phosphor-icons/react'
import { getNode, getTree } from '../api/client'
import PaperCard from '../components/PaperCard'
import { CardSkeleton, Empty, ErrorState, PageHead, TextSkeleton, fmt } from '../components/ui'
import type { TreeNode } from '../types'

/** 找出從根到目標節點的路徑 */
function findPath(nodes: TreeNode[], id: string): TreeNode[] {
  for (const n of nodes) {
    if (n.id === id) return [n]
    const sub = n.children ? findPath(n.children, id) : []
    if (sub.length) return [n, ...sub]
  }
  return []
}

function Node({ node, selected, open, onToggle, onPick }: {
  node: TreeNode; selected: string; open: Set<string>
  onToggle: (id: string) => void; onPick: (id: string) => void
}) {
  const hasKids = !!node.children?.length
  const isOpen = open.has(node.id)
  return (
    <li role="treeitem" aria-expanded={hasKids ? isOpen : undefined} aria-selected={selected === node.id}>
      <button className={`tnode-row ${selected === node.id ? 'on' : ''}`}
        onClick={() => { if (hasKids) onToggle(node.id); onPick(node.id) }}>
        <span className={`caret ${isOpen ? 'open' : ''}`} aria-hidden>
          {hasKids && <CaretRight size={12} weight="bold" />}
        </span>
        <span className="name" title={node.name}>{node.name}</span>
        <span className="cnt">{fmt(node.count)}</span>
      </button>
      {hasKids && isOpen && (
        <ul role="group" className="tkids" style={{ listStyle: 'none' }}>
          {node.children!.map((c) => (
            <Node key={c.id} node={c} selected={selected} open={open} onToggle={onToggle} onPick={onPick} />
          ))}
        </ul>
      )}
    </li>
  )
}

export default function TreePage() {
  const [sp, setSp] = useSearchParams()
  const nodeId = sp.get('node') ?? ''
  const treeQ = useQuery({ queryKey: ['tree'], queryFn: getTree, staleTime: 10 * 60_000 })
  const papersQ = useQuery({ queryKey: ['node', nodeId], queryFn: () => getNode(nodeId), enabled: !!nodeId })

  const path = useMemo(() => (treeQ.data && nodeId ? findPath(treeQ.data, nodeId) : []), [treeQ.data, nodeId])
  // 返回此頁時自動展開到已選節點
  const [open, setOpen] = useState<Set<string>>(new Set())
  const [seeded, setSeeded] = useState(false)
  if (!seeded && path.length) {
    setSeeded(true)
    setOpen(new Set(path.slice(0, -1).map((n) => n.id).concat(path[path.length - 1].children?.length ? [nodeId] : [])))
  }
  const toggle = (id: string) => setOpen((s) => {
    const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n
  })
  const current = path[path.length - 1]
  const resultsRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (nodeId && window.innerWidth <= 900) resultsRef.current?.scrollIntoView({ block: "start" })
  }, [nodeId])

  return (
    <div className="split">
      <aside className="side" style={{ display: 'block' }} aria-label="分類樹">
        <div className="section-title" style={{ marginTop: 6 }}>分類樹</div>
        {treeQ.isLoading && <TextSkeleton lines={12} />}
        {treeQ.error && <ErrorState error={treeQ.error} onRetry={() => treeQ.refetch()} />}
        {treeQ.data && (
          <ul role="tree" className="tree" style={{ listStyle: 'none' }}>
            {treeQ.data.map((n) => (
              <Node key={n.id} node={n} selected={nodeId} open={open} onToggle={toggle}
                onPick={(id) => setSp({ node: id })} />
            ))}
          </ul>
        )}
      </aside>

      <div style={{ minWidth: 0, scrollMarginTop: 16 }} ref={resultsRef}>
        {!nodeId && (
          <>
            <PageHead title="分類樹">依研究主題逐層展開，選一個節點查看該分類（含子分類）下的論文。</PageHead>
            <Empty icon={<TreeStructure size={22} />} title="尚未選擇節點">
              從左側的分類樹點選任一主題開始。
            </Empty>
          </>
        )}
        {nodeId && (
          <>
            <header className="page-head">
              {path.length > 1 && (
                <nav className="crumbs" aria-label="路徑">
                  {path.slice(0, -1).map((n) => (
                    <span key={n.id} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      <button className="fmore" style={{ color: 'inherit', padding: 0 }}
                        onClick={() => setSp({ node: n.id })}>{n.name}</button>
                      <CaretRight size={10} />
                    </span>
                  ))}
                </nav>
              )}
              <h1>{current?.name ?? nodeId}</h1>
              {current && <p><span className="num">{fmt(current.count)}</span> 篇論文</p>}
            </header>
            {papersQ.isLoading && <CardSkeleton count={5} />}
            {papersQ.error && <ErrorState error={papersQ.error} onRetry={() => papersQ.refetch()} />}
            {papersQ.data && papersQ.data.length === 0 && <Empty title="這個節點沒有論文" />}
            {papersQ.data && papersQ.data.length > 0 && (
              <>
                {current && papersQ.data.length < current.count && (
                  <div className="result-count" style={{ marginBottom: 12 }}>
                    顯示前 <b>{fmt(papersQ.data.length)}</b> 篇
                  </div>
                )}
                <div className="plist fade-in">
                  {papersQ.data.map((p, i) => <PaperCard key={`${p.conf}:${p.id}:${i}`} p={p} />)}
                </div>
              </>
            )}
          </>
        )}
      </div>
    </div>
  )
}
