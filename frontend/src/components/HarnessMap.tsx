import { useId, useState } from 'react'
import './HarnessMap.css'

const points = [[110,58],[400,58],[400,218],[110,402],[110,218],[690,218],[400,402],[690,402]]
const stages = [
  ['啟動', '載入器依 Base Bundle 掛載外掛。Agent Loop 外掛用 setFactory() 向 Agent Registry 註冊工廠。網頁呼叫 create() 時，Registry 委派工廠建立 Agent。'],
  ['組裝指示', 'Agent Loop 呼叫 systemPrompt.assemble()，取得這次適用的系統指示與工具定義。假設你要求「修改標題」，這時模型還沒看到檔案。'],
  ['讀取歷史', 'Agent Loop 把要求記入 Session，再呼叫 deriveMessages()。第一次只有任務，後續還會看到已記錄的讀檔或寫入結果。'],
  ['詢問模型', 'Agent Loop 送出訊息與工具定義，透過 stream() 取得串流回覆。第一次模型要求 read；讀到原文後，下一次才能提出 edit。'],
  ['分派工具', '若回覆包含 tool-call，Agent Loop 就用 tools.execute() 把名稱與參數交給工具服務。工具管線先做檢查，再分派給對應的外掛。若只有文字且沒有待辦，這輪就能結束。'],
  ['修改檔案', '這裡放大第二次呼叫。工具管線將檔案路徑、原標題與新標題交給 Edit Tool。它呼叫 editText()，將成功或失敗的結果交回工具層。'],
  ['結果回流', '工具執行結果以 tool/result 記入 Session。下一步重新組裝請求時，deriveMessages() 會帶回結果，模型才知道能否回報完成。'],
]

// 各邊的步驟、路徑、標籤座標、文字與方向類型。虛線表示回傳或事件資料。
const shortLabels: Record<string, string> = {
  'setFactory()': '註冊工廠', 'assemble()': '組裝', 'stream()': '請求',
  'deriveMessages()': '讀取歷史', 'messages': '訊息', 'tools.execute()': '分派工具',
  'tool/result': '結果事件', '文字或指令': '回覆', '指示與工具': '指示',
}

const edges = [
  [0,'M194 58H316',255,43,'載入外掛',false],
  [0,'M380 184V92',302,138,'setFactory()',false],
  [0,'M420 92V184',500,138,'建立 Agent',false],
  [1,'M316 204H194',255,189,'assemble()',false],
  [1,'M194 232H316',255,254,'指示與工具',true],
  [2,'M344 252V282H92V368',213,282,'deriveMessages()',false],
  [2,'M128 368V320H365V252',226,320,'messages',true],
  [3,'M484 204H606',545,189,'stream()',false],
  [3,'M606 232H484',545,254,'文字或指令',true],
  [4,'M420 252V368',496,311,'tools.execute()',false],
  [5,'M484 388H606',545,373,'edit',false],
  [5,'M606 416H484',545,437,'寫入結果',true],
  [6,'M316 402H194',255,387,'tool/result',true],
  [4,'M390 368V252',461,344,'批次結果',true],
] as const

type Props = { lessons: {name:string; role:string}[]; active:number; select:(i:number) => void }

export default function HarnessMap({ lessons, active, select }: Props) {
  const [step, setStep] = useState<number | null>(null)
  const focus = [0,4,3,5,6,7,3]
  const jump = (n: number | null) => {
    setStep(n)
    if (n !== null) select(focus[n])
  }
  return (
    <figure className="hs-architecture">
      <div className="hm-legend">
        <b>模組架構與資料流</b><span>→ 呼叫與組裝</span><span>⇢ 回傳與事件</span>
      </div>
      <Graph lessons={lessons} active={active} step={step} select={i => { select(i); setStep(null) }} />
      <figcaption>
        <div className="hm-stages">
          <button aria-pressed={step === null} onClick={() => jump(null)}>全圖</button>
          {stages.map(([title],i) => <button key={title} aria-pressed={i===step} onClick={() => jump(i)}>{i || ''} {title}</button>)}
        </div>
        <p aria-live="polite">{step === null ? '點模組看下方的設計與註解，或依序點「啟動」到「結果回流」，追蹤改標題時的資料流。' : stages[step][1]}</p>
      </figcaption>
    </figure>
  )
}

type Replay = { index:number; edge:number; from:number; playing:boolean; speed:number; advance:() => void }

export function Graph({ lessons, active, select, step = null, replay }: Props & {step?:number | null; replay?:Replay}) {
  const marker = useId().replace(/:/g, '')
  const lit = (n:number, i:number) => replay ? replay.edge === i : step === null || step === n || (step === 6 && n === 2)
  const caption = (i:number, label:string) => {
    if (!replay) return label
    if (i === 10) return lessons[7].name.split(' ')[0].toLowerCase()
    if (i === 11) return '工具結果'
    return label
  }
  return (
      <div className="hm-board">
        <svg viewBox="0 0 800 464" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            {['call','data'].map(kind => <marker key={kind} id={marker+kind} viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M0 0L10 5L0 10Z" fill={kind === 'call' ? 'var(--acc)' : 'var(--ok)'} />
            </marker>)}
          </defs>
          {edges.map(([n,d,,,,data],i) => replay && n === 0 ? null : <path key={d} d={d} fill="none" strokeLinejoin="round"
            stroke={data ? 'var(--ok)' : 'var(--acc)'} strokeWidth={(replay ? replay.edge === i : step === n) ? 3 : 1.7}
            strokeDasharray={data ? '5 4' : undefined} vectorEffect="non-scaling-stroke"
            opacity={lit(n,i) ? 1 : .18} markerEnd={'url(#'+marker+(data?'data':'call')+')'} />)}
          {replay && <circle key={replay.index} r="8" className="hm-packet"
            fill={edges[replay.edge][5] ? 'var(--ok)' : 'var(--acc)'}
            style={{offsetPath:'path("'+edges[replay.edge][1]+'")', animationDuration: 3400/replay.speed+'ms',
              animationPlayState: replay.playing ? 'running' : 'paused'}}
            onAnimationEnd={replay.advance} />}
        </svg>
        {edges.map(([n,d,x,y,label,data],i) => replay && n === 0 ? null : <span key={d} className={'hm-label'+(data?' hm-data':'')}
          style={{left:x/8+'%',top:y/4.64+'%',opacity:lit(n,i) ? 1 : .35}}><span>{caption(i,label)}</span><span>{shortLabels[caption(i,label)] ?? caption(i,label)}</span></span>)}
        {!replay && <div className="hm-start">啟動與註冊</div>}
        <div className="hs-module-list">
          {lessons.map(({name,role},i) => replay && i < 2 ? null : <button key={name} type="button" aria-pressed={active === i}
            onClick={() => select(i)} data-sender={replay?.from === i}
            style={{left:points[i][0]/8+'%',top:points[i][1]/4.64+'%'}}>
            <b>{name}</b><span>{role}</span>
          </button>)}
        </div>
      </div>
  )
}
