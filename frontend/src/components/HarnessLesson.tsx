import { useState } from 'react'
import { ArrowLeft, ArrowRight, Brain, FileText, SlidersHorizontal } from '@phosphor-icons/react'
import type { FileTarget } from './RepoFileViewer'
import HarnessModules from './HarnessModules'
import HarnessLab from './HarnessLab'
import './HarnessLesson.css'

export default function HarnessLesson({ sectionKeys, onOpen }: { sectionKeys: string[]; onOpen: (target: FileTarget) => void }) {
  const [mode, setMode] = useState<'intro' | 'modules' | 'lab'>('modules')
  const [source, setSource] = useState('示例项目')
  const [locked, setLocked] = useState(false)
  const old = '# ' + source
  const target = '# 项目说明'
  const same = old === target
  const changed = !locked && !same

  return (
    <section className="harness" aria-label="DeepSeek Harness 運作圖解">
      <div className="hs-options">
        <button aria-pressed={mode === 'intro'} onClick={() => setMode('intro')}>觀念圖解</button>
        <button aria-pressed={mode === 'modules'} onClick={() => setMode('modules')}>核心模組</button>
        <button aria-pressed={mode === 'lab'} onClick={() => setMode('lab')}>工程實驗與原始碼</button>
      </div>
      {mode === 'modules' ? <HarnessModules onOpen={onOpen} /> : mode === 'lab' ? <HarnessLab onOpen={onOpen} /> : <>
      <h2>模型只會回傳文字和指令，誰來改你的檔案？</h2>
      <p>DeepSeek Harness 是模型與電腦之間的程式。它把可用工具的清單交給模型，收到指令後檢查權限、執行工具，再把結果送回模型。這個循環叫做 <b>AgentLoop</b>。</p>
      <div className="hs-demo">
        <div className="hs-task">
          <small>互動模擬 · 改編自筆記中的檔案修改紀錄</small>
          <h3>你說「把 intro.md 的標題改成『项目说明』」</h3>
          <div className="hs-controls">
            <label>試改原標題<input value={source} maxLength={28} onChange={e => setSource(e.target.value)} /></label>
            <label><input type="checkbox" checked={locked} onChange={e => setLocked(e.target.checked)} />拒絕寫入</label>
            <button className="btn btn-quiet btn-sm" onClick={() => { setSource('示例项目'); setLocked(false) }}>重設</button>
          </div>
        </div>
        <div className="hs-actors">
          <div><Brain size={24} weight="duotone" /><b>模型</b><span>決定做什麼</span></div>
          <div className="hs-pair">工具請求<ArrowRight /><ArrowLeft />任務與結果</div>
          <div><SlidersHorizontal size={24} weight="duotone" /><b>Harness</b><span>執行與記錄</span></div>
          <div className="hs-pair">執行指令<ArrowRight /><ArrowLeft />讀寫結果</div>
          <div><FileText size={24} weight="duotone" /><b>檔案工具</b><span>實際讀寫</span></div>
        </div>
        <ol aria-live="polite">
          <li><b>模型 → Harness</b> 模型要先知道原文，於是要求讀檔。<samp>read("intro.md")</samp></li>
          <li><b>Harness → 工具</b> Harness 執行 read，取得第一行。<samp>{old}</samp></li>
          <li><b>Harness → 模型</b> Harness 把讀取結果寫進會話日誌，再連同原始要求一起送給模型。<samp>現在是「{old}」，目標是「{target}」</samp></li>
          <li><b>模型 → Harness</b> {same ? '標題已符合要求，模型直接回覆。' : '模型把剛讀到的原文填進替換指令。這時檔案還沒變。'}
            <samp>{same ? '不需要修改' : 'edit("intro.md", ' + JSON.stringify(old) + ', "' + target + '")'}</samp>
          </li>
          {!same && <li className={locked ? 'hs-block' : ''}>
            <b>{locked ? 'Harness 攔下指令' : 'Harness → 工具'}</b>
            {locked ? '寫入被拒絕，edit 沒有執行。' : '允許寫入，edit 找到原文並替換。'}
            <samp>intro.md　{changed && <><del>{old}</del> → </>}{changed ? target : old}</samp>
          </li>}
          <li><b>模型 → 你</b> {!same && 'Harness 把執行結果送回模型，模型才能回報進度。'}
            <samp>{same ? '標題原本就是「项目说明」。' : changed ? '已把標題改為「项目说明」。' : '未取得寫入權限，標題保持原樣。'}</samp>
          </li>
        </ol>
      </div>
      <details>
        <summary>想一想，如果只送出 read 指令，卻沒把結果傳回模型，會怎樣？</summary>
        <p>工具讀得到檔案，模型仍不知道舊標題。它缺少 edit 要比對的原文，只能再查或猜。這就是 Harness 每次都要把工具結果帶回下一次模型請求的原因。</p>
      </details>
      <details>
        <summary>這和專案強調的「一切皆外掛」有什麼關係？</summary>
        <p>模型看到的是 read 的名稱和參數格式。真正打開檔案的程式由外掛提供，Harness 負責把請求交給它。只要介面相容，就能換掉讀檔的實作，沿用同一套工作循環。模型服務和網頁介面也能用外掛組裝。</p>
      </details>
      </>}
      <footer>
        {sectionKeys.includes('example') && <a href="#sec-example">對照原始工具紀錄 <ArrowRight /></a>}
        {sectionKeys.includes('core') && <a href="#sec-core">深入 AgentLoop <ArrowRight /></a>}
      </footer>
    </section>
  )
}
