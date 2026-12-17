import { lazy, Suspense, useMemo, useRef, useState } from 'react'
import HarnessDebugger from './HarnessDebugger'
import original from './harness_replay.py?raw'
import originalTrace from './harnessTrace.json'
import type { RunData } from './pythonSandbox'
import { timeline } from './harnessTimeline'
import { snapshotPath, read, edit, present } from './harnessSnapshot'
import type { FileTarget } from './RepoFileViewer'
import { Graph } from './HarnessMap'

const Editor = lazy(() => import('./HarnessEditor'))
const tools = [read,edit,present]
const names:Record<string,string> = {read:'Read Tool',edit:'Edit Tool',present:'Present Tool',reply:'Present Tool'}
const roles:Record<string,string> = {read:'讀取檔案',edit:'修改檔案',present:'列出交付',reply:'列出交付'}

export default function HarnessReplay({ lessons, onOpen, inspect }: {
  lessons: {name:string; role:string}[]
  onOpen:(target:FileTarget) => void
  inspect:(i:number) => void
}) {
  const [run, setRun] = useState<{source:string; trace:RunData; id:number}>({source:original,trace:originalTrace,id:0})
  const [editing, setEditing] = useState(false)
  const container = useRef<HTMLElement>(null)
  const {frames,phases} = useMemo(() => timeline(run.trace),[run])
  const [index, setIndex] = useState(0)
  const [playing, play] = useState(false)
  const [finished, finish] = useState(false)
  const [speed, setSpeed] = useState(1)
  const f = frames[index]
  const last = index === frames.length - 1
  const returning = [4,6,8,11,12,13].includes(f.edge)
  const nodes = [...lessons]
  nodes[7] = {name:names[f.tool] ?? 'Tool',role:roles[f.tool] ?? f.tool}
  const customize = () => {
    play(false)
    setEditing(true)
    container.current?.scrollIntoView({block:'start'})
  }
  const apply = (source:string, trace:RunData) => {
    setRun({source,trace,id:run.id+1})
    setEditing(false)
    setIndex(0)
    finish(false)
    play(true)
    container.current?.scrollIntoView({block:'start'})
  }
  const ref = tools[f.phase]
  const snapshotLine = f.edge <= 6 ? [10,19,28,42][f.phase] : ref?.line ?? 45
  const snapshotEnd = f.edge >= 9 ? ref?.end ?? snapshotLine : snapshotLine
  const seek = (i:number) => { play(false); finish(false); setIndex(i) }
  const open = () => {
    play(false)
    onOpen({matches:[snapshotPath],line:snapshotLine,lineEnd:snapshotEnd})
  }
  return (
    <figure ref={container} className="hs-architecture hm-replay">
      <div className="hm-task">
        <span>{String((run.trace.initial.session as {text?:string}[] | undefined)?.[0]?.text ?? 'Python 執行回放')}</span>
        <button className="btn btn-ghost btn-sm" onClick={editing ? () => setEditing(false) : customize}>{editing?'返回動畫':'編輯 Python'}</button>
      </div>
      {editing && <Suspense fallback={<p>載入編輯器…</p>}><Editor apply={apply} close={() => setEditing(false)} /></Suspense>}
      {run.id > 0 && <details className="hm-output">
        <summary>執行成功 · {frames.length} 步 · 查看 Python 輸出</summary>
        <pre>{run.trace.output || '沒有標準輸出'}</pre>
      </details>}
      <div className="hm-controls">
        <button className="btn btn-primary btn-sm" onClick={() => {
          if (finished) { setIndex(0); finish(false) }
          play(!playing)
        }}>{playing ? 'Ⅱ 暫停' : finished ? '↻ 重播' : '▶ 播放案例'}</button>
        <button className="btn btn-ghost btn-sm" disabled={!index} onClick={() => seek(index-1)}>上一步</button>
        <button className="btn btn-ghost btn-sm" disabled={last} onClick={() => seek(index+1)}>下一步</button>
        <select aria-label="播放速度" value={speed} onChange={e => setSpeed(Number(e.target.value))}>
          {[0.5,1,1.5,2].map(n => <option key={n} value={n}>{n}×</option>)}
        </select>
        <span>{index+1} / {frames.length}</span>
      </div>
      <div className="hm-stages">
        {phases.map((title,i) => <button key={i} aria-pressed={i===f.phase}
          onClick={() => seek(frames.findIndex(frame => frame.phase===i))}>{i+1} {title.label}</button>)}
      </div>
      <input className="hm-seek" aria-label="案例進度" type="range" min={0} max={frames.length-1}
        value={index} onChange={e => seek(Number(e.target.value))} />
      <div className="hm-crop">
        <Graph key={run.id} lessons={nodes} active={f.to} select={i => i === 7 && f.tool !== 'edit' ? (run.id ? customize() : open()) : inspect(i)}
          replay={{...f,index,playing,speed,advance:() => { if (last) { play(false); finish(true) } else setIndex(index+1) }}} />
      </div>
      <figcaption>
        <div className="hm-flow">
          <strong className={returning?'hm-green':''}>{nodes[f.from].name} → {nodes[f.to].name}</strong>
          <span>intro.md　{String(f.after.title ?? '—')}</span>
        </div>
        <p>{f.summary}</p>
        <HarnessDebugger key={run.id} edit={customize} code={run.source} frame={f} index={index} pause={() => play(false)} />
        <div className="hm-payload">
          <div className={!returning || f.edge===12 ? 'hm-send':''}><b>{f.edge===12 ? '寫入事件' : '傳入資料'}</b><pre>{f.sent}</pre></div>
          <div className={returning ? 'hm-return':''}><b>{f.edge===12 ? '紀錄狀態' : f.preview ? '回傳預覽' : '回傳結果'}</b><pre>{f.returned}</pre></div>
        </div>
        {run.id === 0 ? <>
        <button className="hm-source" onClick={open}>查閱快照 L{snapshotLine}{snapshotLine!==snapshotEnd && '–'+snapshotEnd} ↗</button>
        <small>取自 Web 測試快照，聚焦改標題。工具參數與結果取自紀錄，函式呼叫與歷史為簡化示意，省略並行工作與重複組裝。</small>
        </> : <small>本次回放來自瀏覽器執行的 Python 教學程式。</small>}
      </figcaption>
    </figure>
  )
}
