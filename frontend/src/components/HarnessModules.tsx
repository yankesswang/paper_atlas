import HarnessReplay from './HarnessReplay'
import HarnessMap from './HarnessMap'
import { useState } from 'react'
import type { FileTarget } from './RepoFileViewer'

interface Lesson {
  name: string
  role: string
  concept: string
  explanation: string
  input: string
  output: string
  question: string
  answer: string
  path: string
  range: [number, number]
  comments: NonNullable<FileTarget['comments']>
}

const lessons: Lesson[] = [
  {
    name: 'Base Bundle', role: '組裝外掛', concept: '組態與依賴',
    explanation: '啟動時，載入器依照設定組合外掛。基礎設定把工具服務、提示詞和 Agent Loop 分開宣告，所以能依部署環境調整組合。從這份清單可以找到各個套件的入口。',
    input: '基礎設定與所選 profile 的調整', output: '本次啟動要載入的外掛組合',
    question: '設定檔中列出了某個外掛，就代表它已經在執行嗎？',
    answer: '先看 disabled，再查 profile 有沒有覆寫設定。例如基礎設定列出 tool-registry-ptc，但預設將它停用。最後還要確認載入是否成功。',
    path: 'bundle/base/cordis.patch.yml', range: [541, 561],
    comments: {541: ['id: tools', 'id 用來識別這個設定項目，下一行 name 指向要載入的套件。'], 549: ['disabled: true', '這個工具註冊外掛預設關閉。'], 560: ['id: agent-loop', '載入這個外掛後，它會提供建立 Agent 的工廠。']},
  },
  {
    name: 'Agent Registry', role: '建立代理', concept: '工廠模式',
    explanation: '網頁或 SDK 透過 ctx.agents.create() 取得 Agent。Agent Loop 外掛啟動時用 setFactory() 註冊建立方法。Registry 只需要知道這個方法的介面，呼叫端也就不必自行組裝整套執行環境。',
    input: '建立選項與呼叫端的環境', output: '用來操作 Agent 的 AgentHandle',
    question: '程式在 requireFactory() 就失敗，該先查模型金鑰嗎？',
    answer: '先檢查 Agent Loop 外掛是否完成載入與 setFactory() 註冊。此處還在找建立 Agent 的方法，尚未發送模型請求。',
    path: 'core/agent/src/index.ts', range: [451, 460],
    comments: {452: ['this.ctx', '保留呼叫端的環境，讓新 Agent 的資源有明確歸屬。'], 457: ['requireFactory', '取得已註冊的工廠，具體建立方式由外掛提供。'], 460: ['target.createAgent', '呼叫工廠的 createAgent，把環境和建立選項一起交給它。']},
  },
  {
    name: 'Agent Loop', role: '控制下一步', concept: '控制流程',
    explanation: '它決定一個任務要繼續還是結束。改標題時，模型第一次要求 read，第二次要求 edit。每次工具執行完，迴圈都要判斷是否再問一次模型。一次任務叫 turn，其中可以有多個 step。',
    input: '模型回覆中的文字與工具要求', output: '呼叫工具後繼續，或回傳結束原因',
    question: 'edit 已成功寫入，為什麼還要問模型一次？',
    answer: '檔案已更新，但模型還沒收到這個結果。若工具批次沒有宣告結束，step 回傳 null，迴圈就能帶著寫入結果再問一次，讓模型整理回覆。',
    path: 'core/agent-loop/src/agent.ts', range: [568, 579],
    comments: {568: ['message.content.filter', '從回覆中找出所有工具要求。'], 572: ['tools.execute', '迴圈把整批要求交給工具服務，自己不用實作讀寫檔案。'], 579: ['result.concluded', 'null 代表這一步沒有提出結束原因，外層可以繼續。']},
  },
  {
    name: 'Session', role: '保存歷史', concept: '事件紀錄與訊息投影',
    explanation: 'Session 依序記下發生的事。模型需要的是其中一部分，所以 deriveMessages() 會依規則挑出模型可見的訊息。例如讀到的舊標題會影響下一步，步驟開始的時間點則不必變成對話內容。',
    input: '使用者要求、模型回覆、工具結果等事件', output: '下一次請求使用的 messages 快照',
    question: '日誌裡有 read 結果，模型卻一直重讀。要查哪裡？',
    answer: '比對工具事件與 deriveMessages() 的輸出，確認結果有進入模型可見的歷史，再檢查 buildRequest() 收到的 messages。日誌有紀錄只證明事件發生過。',
    path: 'core/session/src/session.ts', range: [215, 223],
    comments: {215: ['CACHED', '只在尾端增加資料時可以沿用快取，歷史被替換時則需重建。'], 223: ['deriveMessages()', '這裡定義介面。每次拿到新的陣列，裡面的訊息物件可以共用，因為已經凍結。']},
  },
  {
    name: 'System Prompt', role: '組合指示', concept: '作用域與覆寫',
    explanation: '不同外掛可以提供不同的指示段落。assemble() 從全域一路讀到目前的作用域，整理這次請求適用的規則。Session 提供過去發生的事，這個模組提供這次應遵循的指示。',
    input: '已註冊的指示段落與當前作用域', output: '供 Agent Loop 組裝請求的提示內容',
    question: '同一個模型在兩個專案遵循不同規則，怎麼追查？',
    answer: '先比較實際送出的系統指示，再沿 scope 找同名段落，確認專案層有沒有覆寫全域定義。',
    path: 'core/system-prompt/src/index.ts', range: [696, 715],
    comments: {696: ['async assemble', '一次組裝會取得當前的 scope 和 session。'], 709: ['this.layers.global', '全域放在前面，接著依序處理更靠近目前任務的作用域。'], 715: ['inherited.concat', '保留同名段落的註冊順序，供後續決定有效內容。']},
  },
  {
    name: 'LLM Runtime', role: '連接模型', concept: '轉接器模式',
    explanation: 'Agent Loop 用同一套介面提出請求。LLM Runtime 依 provider 找到對應的轉接器，由它處理模型服務的差異。模型回傳的工具要求還得交給工具層，才會真的執行。',
    input: '供應商、模型名稱與請求設定', output: '可用來串流回覆的 PreparedLlmCall',
    question: '想接入另一家模型服務，需要重寫 turn() 嗎？',
    answer: '先從供應商註冊與轉接器著手。只要轉接器能把供應商的串流和工具要求轉成共用格式，原本的迴圈就能沿用。',
    path: 'llm/llm/src/index.ts', range: [955, 965],
    comments: {961: ['provider, model', '供應商和模型名稱分別決定使用哪個轉接器與模型。'], 963: ['adapter.prepareCall', '在這裡準備呼叫。真正讀取回覆是後面的 stream。'], 964: ['throwIfAborted', '等待期間使用者可能已取消，所以回來後再確認一次。']},
  },
  {
    name: 'Tool Pipeline', role: '分派工具', concept: '共用執行流程',
    explanation: 'read 和 edit 做的事不同，但都要經過準備、執行、整理結果三個階段。工具層集中處理共用規則，讓個別工具專心處理自身的工作。',
    input: '工具名稱、參數、執行環境', output: '標準化的工具結果與額外上下文',
    question: '模型提出 edit，卻沒進入寫檔函式，該在哪裡設中斷點？',
    answer: '先看 prepare() 是否通過檢查，再追 dispatch() 的 tools/execute 擴充點，確認有沒有進入 dispatchToolBody()。',
    path: 'core/tools/src/pipeline.ts', range: [421, 430],
    comments: {424: ['scopeTarget', '依目前 Agent 決定哪些處理器適用。'], 425: ['waterfall', '讓外掛參與執行流程，預設路徑會呼叫 dispatchToolBody。'], 429: ['normalizeDispatchResult', '整理成一致的結果格式，讓上層不必認識每一種工具。']},
  },
  {
    name: 'Edit Tool', role: '修改檔案', concept: '舊值比對與版本檢查',
    explanation: 'edit 把模型給的路徑和替換字串轉成檔案系統能接受的參數。檔案系統用舊文字定位修改位置。若外掛另有提供版本，還可以檢查檔案是否在讀取後被改過。',
    input: 'file_path、old_string、new_string', output: '寫入結果或可交給模型的錯誤',
    question: '舊標題仍然存在，就代表檔案沒有被別人動過嗎？',
    answer: '別人可能只改了內文，標題依然相符。要偵測這類修改，還要看 fs/edit-intent 是否提供先前版本，以及檔案系統是否檢查它。',
    path: 'fs/tool-fs/src/edit.ts', range: [118, 140],
    comments: {119: ['parseEditArgs', '先排除空字串等無效參數。'], 133: ['fs/edit-intent', '這裡可以由外掛提供已觀察的版本，預設為 undefined。'], 134: ['files.fs.editText', '把舊值、新值和版本條件交給檔案系統。']},
  },
]

export default function HarnessModules({ onOpen }: { onOpen: (target: FileTarget) => void }) {
  const [replay, setReplay] = useState(true)
  const [active, select] = useState(2)
  const lesson = lessons[active]
  const [line, lineEnd] = lesson.range
  return (
    <section className="hs-modules">
      <div className="hm-heading">
        <h2>{replay ? '追蹤一次改標題的完整流程' : '一個 Agent 怎麼組起來，又怎麼跑起來？'}</h2>
        <button className="btn btn-ghost btn-sm" onClick={() => setReplay(!replay)}>{replay ? '查看完整架構' : '播放案例圖解'}</button>
      </div>
      {replay ? <HarnessReplay lessons={lessons} onOpen={onOpen} inspect={i => { select(i); setReplay(false) }} /> : <>
      <HarnessMap lessons={lessons} active={active} select={select} />
      <article key={active} aria-live="polite">
        <h3>{lesson.name} <span>／ {lesson.concept}</span></h3>
        <p>{lesson.explanation}</p>
        <dl><dt>輸入</dt><dd>{lesson.input}</dd><dt>輸出</dt><dd>{lesson.output}</dd></dl>
        <button className="btn btn-ghost btn-sm" onClick={() => onOpen({ matches: ['packages/' + lesson.path], line, lineEnd, comments: lesson.comments })}>
          讀中文註解 · {lesson.path.split('/').pop()} L{line}–{lineEnd} ↗
        </button>
        <details><summary>練習　{lesson.question}</summary><p>{lesson.answer}</p></details>
      </article>
      </>}
    </section>
  )
}
