import { useEffect, useRef, useState } from 'react'
import CodeMirror from '@uiw/react-codemirror'
import { python } from '@codemirror/lang-python'
import { runPython, type RunData } from './pythonSandbox'
import harnessSource from './harness_replay.py?raw'

const extensions = [python()]
function readDraft(storageKey:string, original:string) {
  try { return sessionStorage.getItem(storageKey) ?? original } catch { return original }
}

export default function HarnessEditor({ apply, close, lesson }: {
  lesson?: {source:string; repo:string; exercise:string}
  apply:(source:string, result:RunData) => void; close:()=>void
}) {
  const original = lesson?.source ?? harnessSource
  const storageKey = lesson ? 'repo-lesson:' + lesson.repo : 'harness-python-draft-v1'
  const [draft, setDraft] = useState(() => readDraft(storageKey,original))
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const controller = useRef<AbortController>()
  useEffect(() => () => controller.current?.abort(), [])
  function change(value:string) {
    setDraft(value)
    try { sessionStorage.setItem(storageKey,value) } catch { /* storage disabled */ }
  }
  async function execute() {
    if (busy) return
    const job = new AbortController()
    controller.current = job
    setBusy(true)
    setMessage('')
    try {
      const result = await runPython(draft,job.signal,!!lesson)
      if (job.signal.aborted) return
      if ('error' in result) {
        setMessage((result.line ? '第 '+result.line+' 行 · ' : '')+result.error+'\n'+(result.output ?? ''))
      } else if (!result.steps?.length) {
        setMessage('程式執行完畢，沒有可回放的模組事件。請保留 run() 呼叫和範例的關鍵變數名稱。\n'+(result.output ?? ''))
      } else {
        apply(draft,result)
      }
    } catch (error) {
      setMessage(job.signal.aborted ? '已停止執行。' : String(error))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="hpy-edit" onKeyDown={e => {
      e.stopPropagation()
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); void execute() }
    }}>
      <p>{lesson ? lesson.exercise + "　保留 run()，每行 data['欄位'] = … 都會記為一步。" : "試著修改第 3 行的 TARGET，或讓 model() 在讀檔後直接回覆。保留 run() 的關鍵變數名稱，架構圖會追蹤對應的模組。"}</p>
      <CodeMirror value={draft} onChange={change} extensions={extensions} theme="dark" height="390px"
        editable={!busy} basicSetup={{autocompletion:false}} aria-label="編輯 Python" />
      <div className="hm-controls">
        {busy ? <button className="btn btn-ghost btn-sm" onClick={() => controller.current?.abort()}>停止執行</button>
          : <button className="btn btn-primary btn-sm" onClick={() => void execute()}>執行並回放</button>}
        <button className="btn btn-ghost btn-sm" disabled={busy} onClick={() => {
          if (draft === original || window.confirm('用原始範例取代目前的草稿？')) { change(original); setMessage('') }
        }}>還原範例</button>
        <button className="btn btn-quiet btn-sm" onClick={close}>收合編輯器</button>
        <a download={lesson?'repo_lesson.py':'harness_replay.py'} href={'data:text/plain;charset=utf-8,'+encodeURIComponent(draft)}>下載草稿</a>
      </div>
      <small>{busy ? '正在瀏覽器內執行 Python，首次載入需要幾秒鐘…' : 'Ctrl / ⌘ + Enter 執行 · 草稿暫存在本分頁 · 僅執行你信任的程式碼'}</small>
      {message && <pre role="alert">{message}</pre>}
    </div>
  )
}
