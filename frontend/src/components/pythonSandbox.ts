import loader from 'pyodide/pyodide.js?raw'
import runtime from 'pyodide/pyodide.asm.js?raw'
import wasm from 'pyodide/pyodide.asm.wasm?url'
import stdlib from 'pyodide/python_stdlib.zip?url'
import lock from 'pyodide/pyodide-lock.json?raw'
import runner from './harness_runner.py?raw'

// The worker inherits an opaque origin and restrictive CSP from this sandboxed
// frame. Pass the bundled runtime in memory, without giving it network access.
const frameHtml = `<!doctype html>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; worker-src blob:">
<script>
onmessage = ({data, ports}) => {
  const port = ports[0]
  const worker = new Worker(URL.createObjectURL(new Blob([data.script], {type:'text/javascript'})))
  worker.onerror = e => port.postMessage({error:e.message || '無法初始化 Python'})
  worker.onmessage = e => port.postMessage(e.data)
  worker.postMessage(data.input)
}
</script>`

const main = `
self.onmessage = async ({data}) => {
  try {
    self.fetch = async url => {
      const name = String(url).split('/').pop()
      if (!Object.hasOwn(data.files, name)) throw Error('僅支援內建 Python 標準函式庫')
      return new Response(data.files[name], {headers:{'Content-Type':name.endsWith('wasm')?'application/wasm':'application/octet-stream'}})
    }
    const py = await loadPyodide({indexURL:'https://runtime.invalid/'})
    py.globals.set('_lesson_source', data.source)
    py.globals.set('_lesson_mode', data.lesson)
    const result = py.runPython(data.runner + '\\njson.dumps(replay(_lesson_source, _lesson_mode), ensure_ascii=False)')
    self.postMessage(JSON.parse(result))
  } catch (error) { self.postMessage({error:String(error)}) }
}`

async function assets() {
  const responses = await Promise.all([wasm,stdlib].map(async url => {
    const res = await fetch(url)
    if (!res.ok) throw Error('Python 環境載入失敗 ' + res.status)
    return res
  }))
  const [binary,zip] = await Promise.all(responses.map(res => res.arrayBuffer()))
  return {script:[loader,runtime,main].join('\n'), files:{'pyodide.asm.wasm':binary,'python_stdlib.zip':zip,'pyodide-lock.json':lock}}
}
let cached: ReturnType<typeof assets> | undefined

export type RunData = {
  initial: Record<string,unknown>
  steps: {line:number; end:number; edge:number; key:string; delta:Record<string,unknown>; removed?:string[]; inputs?:string[]}[]
  output?:string
}

export async function runPython(source:string, signal:AbortSignal, lesson=false):Promise<RunData | {error:string; line?:number; output?:string}> {
  const {script,files} = await (cached ??= assets().catch(e => { cached = undefined; throw e }))
  signal.throwIfAborted()
  const frame = document.createElement('iframe')
  frame.hidden = true
  frame.setAttribute('sandbox','allow-scripts')
  frame.srcdoc = frameHtml
  const {port1,port2} = new MessageChannel()
  let timer: number | undefined
  try {
    return await new Promise((resolve,reject) => {
      timer = window.setTimeout(() => reject(Error('執行超過 15 秒，已停止。請檢查迴圈。')),15000)
      signal.addEventListener('abort',() => reject(signal.reason),{once:true})
      port1.onmessage = event => resolve(event.data)
      frame.onload = () => frame.contentWindow?.postMessage({script,input:{files,runner,source,lesson}},'*',[port2])
      document.body.append(frame)
    })
  } finally {
    clearTimeout(timer)
    port1.close()
    frame.remove()
  }
}
