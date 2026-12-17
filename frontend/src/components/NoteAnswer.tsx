import type { Turn } from '../api/conversations'
import MarkdownMath from './MarkdownMath'
import './NoteAnswer.css'

export default function NoteAnswer({ turn }: { turn: Turn }) {
  const { pdf, answer } = turn
  const url = (n: number) => `/api/original/${pdf?.key}.pdf#page=${n}`
  const text = answer.replace(/[【\[]原文\s*(?:p\.?\s*|第\s*)(\d+)\s*頁?[】\]](?:\([^)]*\))?/gi,
    (_, page) => pdf?.pages.includes(+page)
      ? `[原文 p.${+page}](${url(+page)})`
      : '（頁碼未核對）')
  return <>
    {pdf !== undefined && <div className="note-evidence">
      {pdf ? <>筆記＋原文
        {pdf.pages.map(n => <a key={n} href={url(n)} target="_blank" rel="noreferrer"
          aria-label={`開啟 PDF 第 ${n} 頁`}>p.{n}</a>)}
      </> : '僅使用筆記 · 未取得可讀的 PDF 原文'}
    </div>}
    {text && <MarkdownMath src={text} safe />}
  </>
}
