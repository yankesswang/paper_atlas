import HarnessLesson from './HarnessLesson'
import { useState } from 'react'
import {
  ArrowRight, ArrowDown, BookOpenText, ChartLineUp, ChatCircleDots,
  FileText, MagnifyingGlass, ShieldCheck,
} from '@phosphor-icons/react'

const trading = {
  heading: '用 AI 學量化交易，或讓它幫你分析一檔股票',
  routes: [
    {
      label: '學量化交易',
      steps: [
        [ChatCircleDots, '問 AI 導師', '什麼是動能？', '從一個問題開始。請 AI 用例子解釋，為什麼有些策略會挑選近期漲幅較大的股票。'],
        [BookOpenText, '讀策略範例', '看懂選股規則', '從策略庫找到動能策略，看看它用多長的時間比較漲幅，以及多久重新選一次股票。'],
        [ChartLineUp, '動手回測', '用歷史資料驗證', '用 Python 範例模擬策略過去的表現，觀察報酬和期間內最大的跌幅。'],
      ],
    },
    {
      label: '分析一檔股票',
      steps: [
        [MagnifyingGlass, '輸入 AAPL', '蒐集股價與新聞', '輸入「Run the desk on AAPL」，讓交易助手整理蘋果公司的歷史股價和相關新聞。'],
        [ShieldCheck, '審查 AI 提案', '多空辯論與風控', 'AI 分別提出看多和看空的理由。接著 Python 程式檢查部位大小與停損條件，只能縮小或否決提案。'],
        [FileText, '取得報告', '通過、縮小或否決', '報告列出審查結果和理由。這裡示範的是模擬流程，產生報告不代表已向券商下單。'],
      ],
    },
  ],
  links: [null, ['example', '看完整 AAPL 實例']],
} as const

export function getRepoOverview(repo: string) {
  switch (repo.toLowerCase()) {
    case '51bodila/awesome-chatgpt-trading': return TradingMap
    case 'deepseek-ai/deepseek-harness': return HarnessLesson
  }
}

function TradingMap({ sectionKeys }: { sectionKeys: string[] }) {
  const { heading, routes, links } = trading
  const [active, select] = useState<readonly [number, number]>([1, 1])
  const [row, col] = active
  const link = links[row]
  const [, title,, detail] = routes[row].steps[col]
  return (
    <section className="repo-map" aria-label="專案圖解">
      <h2>{heading}</h2>
      {routes.map(({ label, steps }, i) => (
        <div className="repo-map-route" key={label}>
          <h3>{label}</h3>
          {steps.map(([Icon, name, caption], j) => (
            <button key={name} type="button" aria-pressed={i === row && j === col}
              onClick={() => select([i, j])}>
              <Icon size={32} weight="duotone" />
              <strong>{name}</strong>
              <span>{caption}</span>
              {j < steps.length - 1 && <ArrowRight className="repo-map-arrow" size={18} />}
            </button>
          ))}
        </div>
      ))}
      <div className="repo-map-detail" aria-live="polite">
        <p><strong>{title}</strong>　{detail}</p>
        {link && sectionKeys.includes(link[0]) && <a href={`#sec-${link[0]}`}>{link[1]} <ArrowDown size={14} /></a>}
      </div>
    </section>
  )
}
