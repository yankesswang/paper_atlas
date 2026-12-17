// 教學版：用固定規則代替模型，每步最多呼叫一個工具，檔案只在記憶體裡。
export type Scenario = 'normal' | 'missing' | 'conflict'
type Call = { name: 'read' } | { name: 'edit'; old_string: string; new_string: string }
type Event = { role: 'user' | 'tool'; text: string } | { role: 'assistant'; call: Call }
const target = '# 项目说明'

function model(messages: Event[]): Call | string {
  // 這個簡化模型只看最後一筆訊息。第一次只有使用者要求，還不知道原標題。
  const last = messages[messages.length - 1]
  if (last.role !== 'tool') return { name: 'read' }
  if (last.text === 'UPDATED') return '已更新標題'
  if (last.text === target) return '標題已符合要求'
  // 舊值已經過期。再讀一次，避免用過期的文字做替換。
  if (last.text === 'STALE') return { name: 'read' }
  // 這裡只產生指令。真正改動 file 的程式在下方 run()。
  return { name: 'edit', old_string: last.text, new_string: target }
}

export function run(scenario: Scenario, initial = '# 示例项目') {
  // log 給模型看，trace 給學習者回放。畫面看得到的結果，模型未必收得到。
  const log: Event[] = [{ role: 'user', text: '把 intro.md 的標題改成「项目说明」' }]
  let file = initial
  const trace = []
  // 一次 run 代表一個 turn。教學版最多跑五步，防止漏記結果時無限重試。
  for (let step = 1; step <= 5; step++) {
    // 複製陣列，保留當時的輸入。否則後續 push 會讓第一步也看到未來的訊息。
    const messages = log.slice()
    const call = model(messages)
    // 這裡約定字串代表最終回答，物件才是待執行的工具呼叫。
    if (typeof call === 'string') {
      trace.push({ step, messages, call, file, result: '完成' })
      break
    }

    log.push({ role: 'assistant', call })
    // 模擬另一個人在 read 與 edit 之間更新檔案。
    if (scenario === 'conflict' && step === 2) file = '# 他人剛更新的標題'
    let result: string
    if (call.name === 'read') result = file
    // 比對讀到的舊值。比對失敗就回報衝突，這一步不寫入。
    else if (file !== call.old_string) result = 'STALE'
    else {
      file = call.new_string
      result = 'UPDATED'
    }
    // 關鍵回饋點：把工具結果交給下一步。missing 故意跳過這行，
    // 下一步看到的最後一筆仍是 assistant 的要求，所以模型會再次要求 read。
    if (scenario !== 'missing') log.push({ role: 'tool', text: result })
    trace.push({ step, messages, call, file, result })
  }
  return trace
}
