import { useLayoutEffect, useRef, useState } from 'react'
import type { Checkpoint } from './harnessTimeline'
import './HarnessDebugger.css'

type State = Record<string, unknown>
function valueText(value: unknown, key: string): string {
  if (value === undefined) return '未設定'
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  if (key === 'tools' && Array.isArray(value)) return '(' + value.map(v => JSON.stringify(v)).join(', ') + ')'
  return JSON.stringify(value, null, 2)
}

function summarize(key: string, value: unknown): string {
  if (Array.isArray(value) && (key === 'session' || key === 'messages')) {
    return value.length + ' 筆 · ' + (value[value.length-1]?.role ?? '—')
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const obj = value as State
    if (Array.isArray(obj.messages)) return obj.model + ' · ' + obj.messages.length + ' 筆訊息'
    if (typeof obj.name === "string") return obj.name + '(…)'
    if (obj.old_string) return obj.old_string + ' → ' + obj.new_string
    if (Array.isArray(obj.files)) return 'files · '+obj.files.length+' 個檔案'
    return JSON.stringify(obj)
  }
  if (typeof value === 'string') return value.replace(/\s+/g,' ').slice(0,68) + (value.length > 68 ? '…' : '')
  return valueText(value,key)
}

export default function HarnessDebugger({ index, pause, frame, code, edit, lesson }: {index:number; pause:()=>void; lesson?:boolean; frame:Pick<Checkpoint,'line'|'end'|'key'|'before'|'after'|'delta'>; code:string; edit:()=>void}) {
  const {line, end, before, after, key, delta} = frame
  const lines = code.trimEnd().split('\n')
  const [wide, expand] = useState(false)
  const [watch, setWatch] = useState<string | null>(null)
  const editor = useRef<HTMLDivElement>(null)
  const first = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (editor.current && first.current) {
      editor.current.scrollTop = first.current.offsetTop - (wide ? 86 : 26)
    }
  }, [index, line, wide])
  const changed = Object.keys(delta)
  const keys = [...new Set([key, ...changed])]
  const selected = watch ?? key
  return (
    <section className="hpy" aria-label="Python 執行紀錄">
      <header>
        <strong>Python · L{line}{end > line && '–'+end}</strong>
        <button onClick={edit}>編輯</button>
        <button onClick={() => {pause(); expand(!wide)}}>{wide ? '收合程式' : '完整程式'}</button>
        <a download={lesson?'repo_lesson.py':'harness_replay.py'} href={'data:text/plain;charset=utf-8,'+encodeURIComponent(code)}>下載 .py</a>
      </header>
      <div className={'hpy-editor'+(wide?' hpy-wide':'')} ref={editor}>
        {lines.map((text,i) =>
          <div key={i} ref={i+1===line ? first : null} data-current={i+1>=line && i+1<=end}
            className={text.trimStart().startsWith('#') ? 'hpy-comment' : ''}>
            <span>{i+1}</span><code>{wide ? text : text.replace(/^ {8}/, "")}</code>
          </div>)}
      </div>
      <div className="hpy-vars">
        {keys.map(name => <button key={name} onClick={() => {pause(); setWatch(watch===name ? null : name)}}>
          <b>{name}</b>
          <span>{summarize(name,before[name])}</span>
          <strong>{changed.includes(name) ? '→' : '='}</strong>
          <span>{summarize(name,after[name])}</span>
        </button>)}
      </div>
      <details open={watch !== null} onToggle={e => {
        if (e.currentTarget.open) { pause(); setWatch(prev => prev ?? key) }
        else setWatch(null)
      }}>
        <summary>檢視所有變數與完整值</summary>
        <div className="hpy-keys">
          {Object.keys(after).map(k => <button key={k} aria-pressed={selected===k}
            onClick={() => {pause(); setWatch(k)}}>{k}</button>)}
        </div>
        <div className="hm-payload">
          <div><b>執行前 · {selected}</b><pre>{valueText(before[selected],selected)}</pre></div>
          <div className="hm-return"><b>執行後 · {selected}</b><pre>{valueText(after[selected],selected)}</pre></div>
        </div>
      </details>
      <small>{lesson ? '標亮本步的 Python 運算，點變數可比較執行前後。' : 'Python 教學程式實跑紀錄 · 標亮 run() 已執行的關鍵行。模型與檔案均為模擬。'}</small>
    </section>
  )
}
