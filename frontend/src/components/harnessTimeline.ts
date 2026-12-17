import type { RunData } from './pythonSandbox'

type State = Record<string,unknown>
const routes: Record<number,[number,number,string]> = {
  3:[2,4,'整理本次可用的工具。'], 4:[4,2,'取得可用工具清單。'],
  5:[2,3,'查詢會話中的訊息數量。'], 6:[3,2,'取出這一步要使用的歷史。'],
  7:[2,5,'把模型設定、歷史與工具清單組成請求。'], 8:[5,2,'模型回傳工具要求或文字。'],
  9:[2,6,'取得模型要求的工具名稱。'], 10:[6,7,'把參數交給工具。'],
  11:[7,6,'工具回傳執行結果。'], 12:[6,3,'將新事件加入會話。'], 13:[6,2,'工具服務回報批次狀態。'],
}
const labels:Record<string,string> = {read:'讀取原文', edit:'修改標題', present:'交付清單', reply:'回覆使用者'}
function text(value:unknown):string {
  return typeof value==='string' ? value : JSON.stringify(value,null,2) ?? '—'
}
export function timeline(trace: RunData) {
  let state:State = trace.initial
  let phase = 0
  const steps = trace.steps.map((item,i) => {
    if (item.edge === 5 && i && trace.steps.slice(0,i).some(s => s.edge === 5)) phase++
    const before = state
    state = {...state,...item.delta}
    for (const k of item.removed ?? []) delete state[k]
    return {...item,phase,before,after:state}
  })
  const phases = Array.from({length:phase+1},(_,p) => {
    const batch = steps.filter(s => s.phase === p)
    const response = batch.find(s => s.edge === 8)?.after.response
    const name = batch.find(s => s.edge === 9)?.after.name
    const tool = typeof name === 'string' ? name : typeof response === 'string' ? 'reply' : 'run'
    return {tool, label:labels[tool] ?? tool}
  })
  const frames = steps.map((s,i) => {
    const {edge,after:a,before:b} = s
    const [from,to,description] = routes[edge]
    const tool = phases[s.phase].tool
    const next = steps[i+1]
    const preview = next?.edge === edge+1 && [3,5,7,10].includes(edge)
    const values = preview ? next.after : a
    let sent:unknown, returned:unknown, summary=description
    switch(edge) {
      case 3: case 4: sent=a.available; returned=values.tools; break
      case 5: case 6: sent={history_size:a.history_size}; returned=values.messages; break
      case 7: case 8:
        sent=a.request; returned=values.response
        if (edge===8) summary=typeof returned==='string' ? '模型回覆文字。' : '模型提出工具要求，尚未執行。'
        break
      case 9: sent=a.response; returned='等待分派'; break
      case 10: case 11:
        sent=a.args; returned=values.result
        if (edge===11 && a.title!==b.title) summary='工具已將標題從「'+text(b.title)+'」改為「'+text(a.title)+'」。'
        break
      case 12: sent=a.result; returned=a.session; break
      case 13: sent=a.done; returned={concluded:a.concluded}; break
    }
    return {...s,from,to,tool,summary,preview,sent:text(sent),returned:text(returned)}
  })
  return {frames,phases}
}
export type Checkpoint = ReturnType<typeof timeline>['frames'][number]
