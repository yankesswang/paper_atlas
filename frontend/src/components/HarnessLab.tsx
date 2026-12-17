import { useState } from 'react'
import type { FileTarget } from './RepoFileViewer'
import { run, type Scenario } from './miniHarness'
import pythonSource from './mini_harness.py?raw'
import source from './miniHarness.ts?raw'

const agent = 'packages/core/agent-loop/src/agent.ts'
const edit = 'packages/fs/tool-fs/src/edit.ts'
const readings = [
  [agent, 332, 357, 'turn() 管理一輪工作', '同一句使用者要求可以跑很多個 step。每次先讀取待處理的輸入，記下 step/start，才進入 step()。'],
  [agent, 710, 725, 'buildRequest() 組裝歷史', 'session.deriveMessages() 取出本次要送出的訊息。程式凍結這批資料，並帶上工具歷史及可用工具，讓這次請求有固定的內容。'],
  [agent, 461, 476, 'step() 呼叫模型', 'buildRequest 組好請求後，stream(request) 開始回傳資料。for await 逐塊接收，模型可以回文字，也可以要求工具。'],
  [agent, 568, 579, 'tools.execute() 分派工具', '先篩出 tool-call。沒有呼叫就回傳 completed，有呼叫則整批交給工具層。工具批次若未宣告結束，這裡回傳 null。'],
  [edit, 118, 140, 'edit 外掛寫入檔案', '先解析參數與執行政策，再解析檔案路徑。fs/edit-intent 允許外掛提供讀取時的版本，交給 editText 檢查。預設不一定有版本保護。'],
  [agent, 375, 384, 'turn() 判斷是否繼續', 'step/end 只代表這一步結束。當 turnEnds 有值且下一步沒有待處理輸入，才跳出迴圈。否則回到開頭，重新組裝請求。'],
] as const

// 每個註解都附上原始碼片段，避免檔案改版後把說明套到錯誤的行。
const comments: Record<number, [string, string]> = {
  332: ['while (true)', '一個 turn 可以有多個 step。往下找 break 和 return，就能知道這個迴圈什麼時候停。'],
  335: ['this.preStep', '先處理待辦輸入。若這一步被拒絕，會在呼叫模型前結束，避免浪費一次請求。'],
  348: ["append('step/start'", '先記錄步驟編號。日後回放時，能用 turn 和 step 找到同一次工作的事件。'],
  350: ['new ToolCallRecovery', '監聽工具事件。如果步驟中途發生例外，後面的 catch 可以補記尚未配對的工具結果。'],
  357: ['await this.step', '等待這一步完成。stepEnd 帶回結束原因，或用 null 表示仍要繼續。'],
  710: ['session.deriveMessages()', '從會話紀錄整理出這次模型會看到的訊息。第二次請求要靠這裡帶回第一次讀到的標題。'],
  712: ['this.frozenMessages.has', '舊訊息若已凍結就跳過，避免每次請求都重新走訪整份歷史的巢狀資料。'],
  716: ['Object.freeze(boundaryMessages)', '先凍結每筆訊息，再凍結外層陣列。只凍結陣列仍允許修改裡面的物件。'],
  719: ['messages: boundaryMessages', 'messages 是對話內容，toolHistory 是過去的工具紀錄，tools 則是這次可用的工具清單。'],
  461: ['this.buildRequest', '把設定和這一步可以用的工具組成請求。此時還沒有送到模型。'],
  472: ['preparedCall?.stream', '優先用已準備好的呼叫。若結果是 null 或 undefined，才使用右邊的預設模型服務。'],
  476: ['for await', '逐塊等待串流資料。單一片段可能只有半個參數，後續會從組好的訊息取出工具指令。'],
  568: ['message.content.filter', '一則回覆可以混有文字與多個工具呼叫。只把 tool-call 區塊交給執行器。'],
  569: ['toolCalls.length === 0', '沒有工具要跑，這一步就回報完成。外層 turn 還要檢查有沒有新輸入。'],
  572: ['this.loopCtx.tools.execute', '把整批呼叫交給工具層。signal 用來傳遞取消要求，maxParallelToolCalls 限制同時執行的數量。'],
  576: ['result.additionalContexts', '把工具提供的額外資訊排入下一步。這裡處理的是補充內容，工具結果另有事件紀錄。'],
  579: ['result.concluded', '工具跑完不一定代表任務完成。回傳 null 時，外層還會繼續，讓模型讀取這次的結果。'],
  119: ['parseEditArgs', '檢查路徑和替換字串，並把 old_string 轉成內部使用的 oldString。新舊文字相同時會提早報錯。'],
  122: ['sandbox.resolvePolicy', '先取得這次編輯適用的政策，再解析檔案路徑。模型提供的路徑本身不代表寫入權限。'],
  133: ["ctx.waterfall('fs/edit-intent'", '外掛可以提供上次讀檔的版本，或拒絕修改未讀過的檔案。預設回傳 undefined，不會自動產生版本。'],
  134: ['files.fs.editText', '實際寫入由檔案系統實作。舊文字用來定位替換範圍，intent 則可能額外要求檢查檔案版本。'],
  375: ["append('step/end'", '這行在 finally 裡。即使 step 拋出例外，也會記下這一步已結束，不能把它當成成功訊號。'],
  378: ['turnEnds &&', '看似可以結束時，先通知外掛。等待外掛完成期間，仍可能有新的輸入排進來。'],
  382: ['nextStep.length === 0', '因此要再檢查一次佇列。若已有新訊息，就算先前收到完成訊號，也要繼續處理。'],
  383: ["target = 'next-step'", '下一圈 preStep 會查看同一輪的新輸入，沿用原本的 turn 編號。'],
}

const scenarios = {
  normal: '正常執行',
  missing: '漏記工具結果',
  conflict: '讀完被別人改檔',
}

export default function HarnessLab({ onOpen }: { onOpen: (target: FileTarget) => void }) {
  const [python, setPython] = useState(true)
  const [scenario, setScenario] = useState<Scenario>('normal')
  const [index, setIndex] = useState(0)
  const trace = run(scenario)
  const { step, messages, call, result, file } = trace[index]
  const done = typeof call === 'string'
  const stale = result === 'STALE'
  const missing = scenario === 'missing'
  const end = index === trace.length - 1
  return (
    <section className="hs-lab">
      <h2>一句「改標題」，為什麼要問模型三次？</h2>
      <p>一次使用者任務叫做 <b>turn</b>。在這個例子裡，每個 <b>step</b> 問模型一次。第一次請求讀檔，第二次根據原文提出修改，第三次看到寫入結果才回報完成。</p>
      <div className="hs-demo">
        <div className="hs-task">
          <small>三步教學範例 · 省略動畫中的交付清單 · 固定規則模擬模型，檔案只存在記憶體</small>
          <div className="hs-options">
            {Object.entries(scenarios).map(([key, label]) =>
              <button key={key} aria-pressed={key === scenario} onClick={() => { setScenario(key as Scenario); setIndex(0) }}>{label}</button>)}
          </div>
        </div>
        <div className="hs-trace">
          <div className="hs-steps">
            {trace.map((frame, i) => <button key={i} aria-current={i === index ? 'step' : undefined} onClick={() => setIndex(i)}>
              {frame.step} · {typeof frame.call === 'string' ? '回覆' : frame.call.name}
            </button>)}
          </div>
          <div aria-live="polite">
            <h3>Step {step}　{done ? '模型回覆文字' : call.name === 'read' ? '取得目前的標題' : '比對舊值後寫入'}</h3>
            <div className="hs-state">
              <div><b>送給模型的 messages</b><pre>{messages.map(m => m.role + '  ' + (m.role === 'assistant' ? m.call.name : m.text)).join('\n')}</pre></div>
              <div><b>模型回傳</b><pre>{JSON.stringify(call, null, 2)}</pre></div>
            </div>
            <div className="hs-result">
              <div>執行結果　<b>{result}</b></div>
              <div>檔案內容　<b>{file}</b></div>
            </div>
            <p>{missing
              ? end ? '教學版達到 5 步上限，強制停止。檔案沒有改變。' : 'read 有回傳，但日誌漏掉了 tool 訊息。點下一步，看這個模型收到什麼，為什麼又要求 read。'
              : stale ? '別人在讀取後改了檔案，舊值已對不上。這次寫入失敗，模型得重新讀檔。'
              : done ? '模型沒有要求新工具，也沒有排隊中的輸入，這輪工作結束。'
              : result === 'UPDATED' ? '檔案已更新。下一步會把 UPDATED 交給模型，讓它知道這次寫入成功。'
              : '注意 read 回傳的字串。下一步會把它放進 messages，模型才能填出 old_string。'}</p>
          </div>
          <div className="hs-nav">
            <button className="btn btn-ghost btn-sm" disabled={!index} onClick={() => setIndex(index - 1)}>上一步</button>
            <button className="btn btn-primary btn-sm" onClick={() => setIndex(end ? 0 : index + 1)}>{end ? '從頭看' : '下一步 →'}</button>
          </div>
        </div>
      </div>
      <details>
        <summary>看 Python 範例與 TypeScript 對照，找出漏記結果的那一行</summary>
        <p>找出把 tool 訊息放入 log 的條件。若每次都記錄結果，下一次 model(messages) 就能拿到讀檔內容。這裡的 STALE、UPDATED 與五步上限都是教學設定。正式系統可能拒絕不完整的工具紀錄。</p>
        <div className="hs-options">
          <button aria-pressed={python} onClick={() => setPython(true)}>Python</button>
          <button aria-pressed={!python} onClick={() => setPython(false)}>TypeScript</button>
        </div>
        {python ? <>
          <a download="mini_harness.py" href={'data:text/plain;charset=utf-8,' + encodeURIComponent(pythonSource)}>下載 mini_harness.py</a>
          <pre>python3 mini_harness.py {scenario}</pre>
          <pre>{pythonSource}</pre>
        </> : <>
        <pre>{source}</pre>
        <a download="miniHarness.ts" href={'data:text/plain;charset=utf-8,' + encodeURIComponent(source)}>下載 miniHarness.ts</a>
        <pre>{'node --experimental-strip-types --input-type=module -e "import {run} from \'./miniHarness.ts\'; console.dir(run(\'' + scenario + '\'), {depth:null})"'}</pre>
        </>}
      </details>
      <h3>對照 DeepSeek Harness 原始碼</h3>
      <p>依呼叫順序打開下列檔案，查看逐行中文註解。正式版支援一個步驟執行多個工具，也會處理取消與錯誤。</p>
      {readings.map(([path, line, lineEnd, name, explanation]) =>
        <div className="hs-reading" key={line}>
          <b>{name}</b>
          <button onClick={() => onOpen({ matches: [path], line, lineEnd, comments })}>讀註解 · {path.split('/').pop()} L{line}–{lineEnd} ↗</button>
          <p>{explanation}</p>
        </div>)}
    </section>
  )
}
