import { useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowSquareOut, CaretDown } from '@phosphor-icons/react'
import { getTopic, topicHref } from '../api/client'
import ObsidianNote from './ObsidianNote'
import { splitSections } from './TopicDigest'
import { dedupeLabels, parseFinding, semisToBullets, splitSemis } from './findingParse'
import { paperHref } from './PaperCard'
import { ErrorState, TextSkeleton } from './ui'

/* 關係網右側面板:點子主題時直接展開它的整合筆記精簡版,不用再按按鈕跳頁。
   一句話 → 重點發現(依種類標示)→ 論文清單;沒有結構化發現的舊版筆記改列章節(可收合)。
   完整版(依方法 / 依發現 / 整合摘要)仍可從最下方的連結開。 */

const KIND_LABEL: Record<string, string> = {
  core: '核心問題', consensus: '多篇一致', conflict: '看似矛盾', insight: '合看洞見', open: '尚未解決',
}
// 數字(百分比、倍數、A→B)加粗,方便掃讀。直接用 React 包 <strong>:
// markdown 的 ** 緊貼中文標點(、。)時常常不被認成粗體,會把星號原樣顯示出來
const NUM = /([<>≥≤]?\d+(?:\.\d+)?(?:[–~-]\d+(?:\.\d+)?)?\s?(?:%|x|×|倍)?\s?→\s?\d+(?:\.\d+)?\s?(?:%|x|×|倍)?|[<>≥≤+]?\d+(?:\.\d+)?(?:[–~-]\d+(?:\.\d+)?)?\s?(?:%|x|×|倍))/g
// 用分號串起來的長句改成列點;每一點內容照 RichLine 處理
export function Rich({ text }: { text: string }) {
  const parts = splitSemis(text)
  if (parts.length < 2) return <RichLine text={text} />
  return <ul className="semi-list">{parts.map((x, i) => <li key={i}><RichLine text={x} /></li>)}</ul>
}

function RichLine({ text }: { text: string }) {
  // 句子裡還有連結 / markdown 時交給 ObsidianNote(不加粗);純文字才自己拆數字
  if (/\[\[|\]\(|[*`_]/.test(text)) return <ObsidianNote src={text} />
  const out: ReactNode[] = []
  let last = 0
  for (const m of text.matchAll(NUM)) {
    if (m.index! > last) out.push(text.slice(last, m.index))
    out.push(<strong key={m.index}>{m[0]}</strong>)
    last = m.index! + m[0].length
  }
  out.push(text.slice(last))
  return <p>{out}</p>
}

// 發現說明 → 結論 / 開放問題(最上面)、背景、依據逐條(說法 + 來源論文);拆不出來就照原文
export function FindingBody({ text }: { text: string }) {
  const p = parseFinding(text)
  if (!p) return <div className="tnote-text"><Rich text={dedupeLabels(text)} /></div>
  return (
    <div className="tnote-text">
      {p.take && (
        <div className={`tnote-take${p.take.label === '開放問題' ? ' is-open-q' : ''}`} data-label={p.take.label}>
          <Rich text={p.take.text} />
        </div>
      )}
      {p.context.map((c, i) => <div key={i} className="tnote-ctx"><Rich text={c} /></div>)}
      <ul className="tnote-ev">
        {p.items.map((e, i) => (
          <li key={i}>
            {e.claim && <div className="tnote-ev-claim"><Rich text={e.claim} /></div>}
            {e.srcs.length > 0 && (
              <div className="tnote-ev-src">{e.srcs.map((s2, j) => <ObsidianNote key={j} src={s2} />)}</div>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

// 標題偶爾夾著 [[論文檔名|名稱]] 原始連結,或整個是空的 → 只留名稱;空的就用說明的第一句
const unlink = (s: string) =>
  s.replace(/\[\[([^\]|]+)\|([^\]]+)\]\]/g, '$2').replace(/\[\[([^\]]+)\]\]/g, (_m, t: string) => t.split('/').pop()!.replace(/-/g, ' '))
export function findingTitle(title: string, text: string): string {
  const t = unlink(title ?? '').trim()
  if (t) return t
  const first = unlink(text ?? '').split(/[。；;？！]/)[0].trim()
  return first.length > 60 ? first.slice(0, 60) + '…' : first || '（未命名發現）'
}

const stripHead = (md: string) => md.replace(/^---\n[\s\S]*?\n---\n\s*(?:# [^\n]*\n+)?(?:> [^\n]*\n)*/, '')

export default function TopicNoteInline({ id, summary }: { id: string; summary?: string }) {
  const q = useQuery({ queryKey: ['topic', id], queryFn: () => getTopic(id), staleTime: 60_000 })
  const [allFindings, setAllFindings] = useState(false)
  const [openF, setOpenF] = useState<number | null>(null)  // 展開說明的那一條發現
  const [allPapers, setAllPapers] = useState(false)
  if (q.isLoading) return <div className="tnote"><TextSkeleton lines={6} /></div>
  if (q.error) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  const t = q.data
  if (!t) return null

  const body = stripHead(t.md ?? '')
  const lead = body.match(/^## 一句話[^\n]*\n+([\s\S]*?)(?=^## |$(?![\s\S]))/m)?.[1]?.trim()
  const sections = splitSections(body).filter((s) => !s.title.startsWith('一句話') && s.body)
  const FIRST = 6
  const findings = allFindings ? t.findings : t.findings.slice(0, FIRST)
  const papers = allPapers ? t.papers : t.papers.slice(0, 6)

  return (
    <div className="tnote fade-in">
      {lead && lead !== summary && <div className="tnote-lead"><ObsidianNote src={semisToBullets(lead)} /></div>}

      {t.findings.length > 0 ? (
        <>
          <h4>重點發現（{t.findings.length}）</h4>
          {/* 預設只列種類 + 標題,方便掃讀;點一條才展開它的說明與依據論文 */}
          <ol className="tnote-findings">
            {findings.map((f, i) => {
              const open = openF === i
              return (
                <li key={i} className={open ? 'is-open' : ''}>
                  <button type="button" className="tnote-f-head" aria-expanded={open} onClick={() => setOpenF(open ? null : i)}>
                    <span className={`tnote-kind k-${f.kind}`}>{KIND_LABEL[f.kind] ?? f.kind}</span>
                    <span className="tnote-f-title">{findingTitle(f.title, f.text)}</span>
                    <CaretDown size={12} className="tnote-f-caret" aria-hidden />
                  </button>
                  {open && f.text && <FindingBody text={f.text} />}
                </li>
              )
            })}
          </ol>
          {t.findings.length > FIRST && (
            <button type="button" className="tnote-more" onClick={() => setAllFindings((v) => !v)}>
              {allFindings ? '收起' : `顯示全部 ${t.findings.length} 條`}<CaretDown size={12} className={allFindings ? 'flip' : ''} />
            </button>
          )}
        </>
      ) : sections.length > 0 && (
        <>
          <h4>整合筆記</h4>
          {sections.map((s, i) => (
            <details key={s.title} className="tnote-sec" open={i === 0}>
              <summary>{s.title}</summary>
              <div className="tnote-text"><ObsidianNote src={semisToBullets(s.body)} /></div>
            </details>
          ))}
        </>
      )}

      {t.papers.length > 0 && (
        <>
          <h4>論文（{t.papers.length}）</h4>
          <ul className="tnote-papers">
            {papers.map((p) => (
              <li key={p.id}><Link to={paperHref(p.conf, p.pid)}>{p.title_zh || p.title}</Link></li>
            ))}
          </ul>
          {t.papers.length > 6 && (
            <button type="button" className="tnote-more" onClick={() => setAllPapers((v) => !v)}>
              {allPapers ? '收起' : `顯示全部 ${t.papers.length} 篇`}<CaretDown size={12} className={allPapers ? 'flip' : ''} />
            </button>
          )}
        </>
      )}

      <Link className="tnote-full" to={topicHref(id)}>完整筆記頁（依方法、依發現）<ArrowSquareOut size={13} /></Link>
    </div>
  )
}
