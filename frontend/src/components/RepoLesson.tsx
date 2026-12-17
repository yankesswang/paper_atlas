import { useQuery } from '@tanstack/react-query'
import { resolveRepoPaths } from '../api/client'
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import type { RepoLesson as Lesson } from '../api/client'
import type { FileTarget } from './RepoFileViewer'
import type { RunData } from './pythonSandbox'
import HarnessDebugger from './HarnessDebugger'
import './RepoLesson.css'

const Editor = lazy(() => import('./HarnessEditor'))
const display = (v:unknown) => typeof v === 'boolean' ? (v ? 'True' : 'False') : JSON.stringify(v) ?? '—'

function sequence(lesson:Lesson, trace?:RunData) {
  let state:Record<string, unknown> = trace?.initial ?? lesson.initial
  const events:RunData['steps'] = trace?.steps ?? lesson.modules.map(m => ({
    key:m.key, line:m.line, end:m.line, inputs:m.inputs, edge:0, delta:{[m.key]:m.value},
  }))
  return events.map(event => {
    const before = state
    state = {...before,...event.delta}
    for (const k of event.removed ?? []) delete state[k]
    const module = lesson.modules.find(m => m.key === event.key)
    return {...event, before, after:state, module, inputs:event.inputs ?? module?.inputs ?? []}
  })
}

export default function RepoLesson({lesson,repo,onOpen}:{
  lesson:Lesson; repo:string; onOpen:(target:FileTarget)=>void
}) {
  const [applied,apply] = useState<{source:string; trace:RunData}>()
  const steps = useMemo(() => sequence(lesson,applied?.trace),[lesson,applied])
  const [index, setIndex] = useState(0)
  const [playing, play] = useState(false)
  const [editing, edit] = useState(false)
  const [speed, setSpeed] = useState(1)
  const track = useRef<HTMLDivElement>(null)
  const paths = lesson.modules.flatMap(m => m.path ? [m.path, m.path.split('/').slice(-2).join('/')] : [])
  const files = useQuery({queryKey:['lesson-paths',repo,paths],enabled:paths.length>0,
    queryFn:()=>resolveRepoPaths(repo,[...new Set(paths)]),staleTime:600_000,retry:false})
  const top = useRef<HTMLElement>(null)
  const current = steps[index]
  const mod = current.module
  const path = mod?.path ?? ''
  const suffix = path.split('/').slice(-2).join('/')
  const alternate = files.data?.items[suffix]
  const hit = files.data?.items[path] ?? (suffix.includes('/') && alternate?.matches.length===1 ? alternate : undefined)
  const last = index === steps.length-1
  const stop = () => play(false)
  const seek = (n:number) => {stop(); setIndex(n)}
  const openEditor = () => {stop(); edit(true); top.current?.scrollIntoView()}
  useEffect(() => {
    const list = track.current
    const node = list?.querySelector<HTMLElement>('[aria-current=step]')
    if (!list || !node) return
    list.scrollLeft = node.offsetLeft - (list.clientWidth-node.offsetWidth)/2
    list.scrollTop = node.offsetTop - (list.clientHeight-node.offsetHeight)/2
  },[index,editing,steps])
  useEffect(() => {
    if (!playing) return
    const timer = window.setTimeout(() => last ? play(false) : setIndex(index+1), 3600/speed)
    return () => clearTimeout(timer)
  }, [index,playing,last,speed,steps])
  const lessonKey = repo + lesson.source
  return <section className="harness rl" aria-label="互動教學" ref={top}>
    <div className="rl-kicker">自動產生的教學模擬 · {steps.length} 步</div>
    <h2>{lesson.title}</h2>
    <p>{lesson.intro}</p>
    <div className="rl-task">
      <span><b>動手試試　</b>{lesson.exercise}</span>
      <button className="btn btn-primary btn-sm" onClick={editing ? ()=>edit(false) : openEditor}>
        {editing?'返回架構圖':'編輯 Python'}
      </button>
    </div>
    {editing && <Suspense fallback={<p>載入編輯器…</p>}>
      <Editor lesson={{source:lesson.source,repo:lessonKey,exercise:lesson.exercise}} close={()=>edit(false)}
        apply={(source,trace) => {apply({source,trace}); edit(false); setIndex(0); play(true); top.current?.scrollIntoView()}} />
    </Suspense>}
    {!editing && <>
      <div className="hm-controls">
        <button className="btn btn-ghost btn-sm" onClick={() => {if(last && !playing)setIndex(0); play(!playing)}}>
          {playing?'Ⅱ 暫停':last?'↻ 重播':'▶ 播放流程'}
        </button>
        <button className="btn btn-quiet btn-sm" disabled={index===0} onClick={()=>seek(index-1)}>上一步</button>
        <button className="btn btn-quiet btn-sm" disabled={last} onClick={()=>seek(index+1)}>下一步</button>
        <select aria-label="播放速度" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>
          {[0.5,1,1.5,2].map(n=><option key={n} value={n}>{n}×</option>)}
        </select>
        <span>{index+1} / {steps.length}</span>
      </div>
      <div className="rl-grid">
        <div ref={track} className="rl-track" aria-label="案例資料流">
          {steps.map((s,i) => <button key={i} className="rl-node" aria-current={i===index?'step':undefined}
              data-past={i<index} data-input={i<index && current.inputs.includes(s.key)} onClick={()=>seek(i)}>
            <span>{i+1}</span>
            <div><b>{s.module?.name ?? s.key}</b><small>{s.module?.role ?? '自訂運算'}</small>
              {i<=index && <code>{s.key} = {display(s.after[s.key])}</code>}</div>
            {i>0 && <i aria-hidden="true" style={{animationPlayState:playing?'running':'paused'}} />}
          </button>)}
        </div>
        <div className="rl-info">
          <h3>{mod?.role ?? current.key}</h3>
          <p>{mod?.detail ?? '這是你在 Python 範例裡新增的步驟。'}</p>
          {hit?.kind === 'file' && <button className="hm-source" onClick={()=>{stop();onOpen({matches:hit.matches,line:null,lineEnd:null})}}>
            {hit.matches[0]} ↗
          </button>}
          <div className="rl-data" key={index}>
            <strong>傳入</strong>
            {current.inputs.map(k => {
              const producer = steps.slice(0,index).map(s=>s.key).lastIndexOf(k)
              return <div key={k}>
                {producer<0 ? <span>{k}</span> : <button className="hm-source" onClick={()=>seek(producer)}>← {steps[producer].module?.name ?? producer+1} · {k}</button>}
                <b>{display(current.before[k])}</b>
              </div>
            })}
            {!current.inputs.length && <div>直接指定值</div>}
            <strong>輸出</strong>
            <div>{current.key} <b>{display(current.after[current.key])}</b></div>
          </div>
          <HarnessDebugger lesson index={index} frame={current} pause={stop} code={applied?.source ?? lesson.source} edit={openEditor}/>
        </div>
      </div>
      {applied && <details className="hm-output"><summary>本次 Python 執行結果</summary><pre>{applied.trace.output}</pre></details>}
      <small>箭頭表示案例中的處理順序。初始值與運算是教學簡化，實際實作請對照下方筆記與原始碼。</small>
    </>}
  </section>
}
