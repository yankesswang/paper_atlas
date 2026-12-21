import { useState } from 'react'
import { ArrowUpRight, MagnifyingGlassMinus, MagnifyingGlassPlus } from '@phosphor-icons/react'
import './AtlasMindMaps.css'

const PALETTE = [
  '#2557d6',
  '#d95d39',
  '#12735a',
  '#8a56ac',
  '#b45309',
  '#0e7490',
  '#be185d',
  '#4f46e5',
  '#4d7c0f',
  '#c2410c',
  '#475569',
]

export type MindMapLeaf = {
  id: string
  title: string
  countLabel?: string
  meta?: string
  onClick: () => void
}

export type MindMapGroup = {
  id: string
  title: string
  countLabel: string
  color?: string
  onClick?: () => void
  items: MindMapLeaf[]
}

export function AtlasRadialMindMap({
  kicker,
  centerValue,
  centerSub,
  groups,
  forceExpandAll = false,
}: {
  kicker: string
  centerValue: string
  centerSub: string
  groups: MindMapGroup[]
  forceExpandAll?: boolean
}) {
  const [openIds, setOpenIds] = useState<Set<string>>(() => new Set(groups.slice(0, 2).map((g) => g.id)))
  const [zoom, setZoom] = useState(1)

  const toggle = (id: string) => {
    setOpenIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const expandAll = (all: boolean) => {
    setOpenIds(all ? new Set(groups.map((g) => g.id)) : new Set(groups.slice(0, 2).map((g) => g.id)))
  }

  const mid = Math.ceil(groups.length / 2)
  const left = groups.slice(0, mid)
  const right = groups.slice(mid)

  const renderSide = (list: MindMapGroup[], isLeft: boolean, offset: number) => (
    <div className={`amm-side ${isLeft ? 'is-left' : 'is-right'}`}>
      {list.map((g, i) => {
        const color = g.color || PALETTE[(offset + i) % PALETTE.length]
        const isOpen = forceExpandAll || openIds.has(g.id)
        return (
          <div key={g.id} className={`amm-branch ${isLeft ? 'is-left' : ''}`}>
            <button
              type="button"
              className="amm-domain-btn"
              style={{ borderLeftColor: color }}
              onClick={() => toggle(g.id)}
            >
              <span className="amm-dot" style={{ background: color }} />
              <span>{g.title}</span>
              <span className="amm-cnt">{g.countLabel}</span>
              <span className="amm-toggle">{isOpen ? '−' : '+'}</span>
            </button>

            {isOpen && g.items.length > 0 && (
              <div className={`amm-leaves ${isLeft ? 'is-left' : ''}`}>
                {g.items.map((leaf) => (
                  <button
                    key={leaf.id}
                    type="button"
                    className="amm-leaf-btn"
                    title={leaf.title}
                    onClick={leaf.onClick}
                  >
                    <span className="amm-leaf-txt">{leaf.title}</span>
                    {leaf.countLabel && <span className="amm-cnt">{leaf.countLabel}</span>}
                    <ArrowUpRight size={11} />
                  </button>
                ))}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )

  return (
    <div className="amm-shell">
      <div className="amm-bar">
        <div className="amm-bar-group">
          <span className="amm-title">中心放射心智圖</span>
          <span className="amm-hint">點領域展開／收合分支，點子題直接瀏覽</span>
          <button type="button" className="btn btn-quiet btn-sm" onClick={() => expandAll(true)}>
            全部展開
          </button>
          <button type="button" className="btn btn-quiet btn-sm" onClick={() => expandAll(false)}>
            只開前 2 領域
          </button>
        </div>
        <div className="amm-bar-group">
          <button
            type="button"
            className="btn btn-quiet btn-sm"
            aria-label="縮小"
            onClick={() => setZoom((z) => Math.max(0.6, Math.round((z - 0.1) * 10) / 10))}
          >
            <MagnifyingGlassMinus size={14} />
          </button>
          <span className="amm-zoom-val">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            className="btn btn-quiet btn-sm"
            aria-label="放大"
            onClick={() => setZoom((z) => Math.min(1.3, Math.round((z + 0.1) * 10) / 10))}
          >
            <MagnifyingGlassPlus size={14} />
          </button>
          {zoom !== 1 && (
            <button type="button" className="btn btn-quiet btn-sm" onClick={() => setZoom(1)}>
              重設
            </button>
          )}
        </div>
      </div>

      <div className="amm-canvas amm-radial-stage">
        <div className="amm-radial-grid" style={{ transform: `scale(${zoom})` }}>
          {renderSide(left, true, 0)}
          <div className="amm-hub">
            <span className="amm-hub-kicker">{kicker}</span>
            <strong className="amm-hub-num">{centerValue}</strong>
            <span className="amm-hub-sub">{centerSub}</span>
          </div>
          {renderSide(right, false, mid)}
        </div>
      </div>
    </div>
  )
}

export function AtlasLanesMindMap({ groups }: { groups: MindMapGroup[] }) {
  const [focusId, setFocusId] = useState<string | null>(null)

  return (
    <div className="amm-shell">
      <div className="amm-bar">
        <div className="amm-bar-group">
          <span className="amm-title">橫向架構泳道樹</span>
          <span className="amm-hint">左右滾動瀏覽所有領域；點領域標題聚焦該欄</span>
        </div>
        {focusId && (
          <button type="button" className="btn btn-quiet btn-sm" onClick={() => setFocusId(null)}>
            取消聚焦
          </button>
        )}
      </div>

      <div className="amm-canvas amm-lanes-stage">
        <div className="amm-lanes-track">
          {groups.map((g, i) => {
            const color = g.color || PALETTE[i % PALETTE.length]
            const dimmed = focusId !== null && focusId !== g.id
            return (
              <section key={g.id} className={`amm-lane${dimmed ? ' is-dim' : ''}`}>
                <button
                  type="button"
                  className="amm-lane-head"
                  style={{ borderBottomColor: color }}
                  onClick={() => setFocusId((cur) => (cur === g.id ? null : g.id))}
                >
                  <strong>{g.title}</strong>
                  <span className="amm-cnt">{g.countLabel}</span>
                </button>

                {g.onClick && (
                  <button
                    type="button"
                    className="amm-leaf-btn"
                    style={{ justifyContent: 'space-between', width: '100%' }}
                    onClick={g.onClick}
                  >
                    <span>查看整個「{g.title}」</span>
                    <ArrowUpRight size={12} />
                  </button>
                )}

                {g.items.map((leaf) => (
                  <button
                    key={leaf.id}
                    type="button"
                    className="amm-lane-card"
                    onClick={leaf.onClick}
                  >
                    <div className="amm-lane-card-top">
                      <span>{leaf.title}</span>
                      <ArrowUpRight size={13} style={{ flexShrink: 0, opacity: 0.65 }} />
                    </div>
                    {(leaf.countLabel || leaf.meta) && (
                      <div className="amm-lane-card-meta">
                        {[leaf.countLabel, leaf.meta].filter(Boolean).join(' · ')}
                      </div>
                    )}
                  </button>
                ))}
              </section>
            )
          })}
        </div>
      </div>
    </div>
  )
}
