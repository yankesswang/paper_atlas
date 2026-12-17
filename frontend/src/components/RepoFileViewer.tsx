import { pythonExample } from './harnessPython'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, ArrowSquareOut, Copy, Check, FileText, X } from '@phosphor-icons/react'
import { getRepoFile } from '../api/client'
import MarkdownMath from './MarkdownMath'
import { ErrorState, TextSkeleton } from './ui'

/* Repo 解析頁：點文中的檔名後，右側滑出原始碼檢視。
   - 多個檔案符合（只寫了檔名）時先列出讓使用者選
   - 有行號（a.py:12-20）時捲到該處並標示
   - highlight.js 只在打開檢視器時才載入；超過 20 萬字元的檔案不上色，避免卡頓 */

const LINE_H = 20  // 與 CSS .rfv-code line-height 一致
const HL_LIMIT = 200_000

type HLJS = typeof import('highlight.js').default
let hljsLoader: Promise<HLJS> | null = null
const loadHljs = () => (hljsLoader ??= import('highlight.js/lib/common').then((m) => m.default))

const escapeHtml = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

function useHighlighted(content: string | undefined, language: string | undefined) {
  const [html, setHtml] = useState<string | null>(null)
  useEffect(() => {
    setHtml(null)
    if (content == null) return
    if (!language || content.length > HL_LIMIT) {
      setHtml(escapeHtml(content))
      return
    }
    let alive = true
    loadHljs()
      .then((hljs) => {
        if (!alive) return
        setHtml(hljs.getLanguage(language)
          ? hljs.highlight(content, { language, ignoreIllegals: true }).value
          : escapeHtml(content))
      })
      .catch(() => alive && setHtml(escapeHtml(content)))
    return () => { alive = false }
  }, [content, language])
  return html
}

export interface FileTarget { matches: string[]; line: number | null; lineEnd: number | null; comments?: Record<number, [string, string]> }

function AnnotatedLine({ number, code, comment, language }: {
  number: number; code: string; comment?: string; language?: string
}) {
  const html = useHighlighted(code, language)
  return (
    <>
      {comment && <p className="rfv-comment">// {comment}</p>}
      <div className="rfv-source-line">
        <span>{number}</span>
        <code className="hljs" dangerouslySetInnerHTML={{ __html: html ?? escapeHtml(code) }} />
      </div>
    </>
  )
}

export default function RepoFileViewer({ repo, target, onClose }: {
  repo: string; target: FileTarget; onClose: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const closeBtn = useRef<HTMLButtonElement>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const [path, setPath] = useState<string | null>(target.matches.length === 1 ? target.matches[0] : null)
  const python = target.comments && repo.toLowerCase() === 'deepseek-ai/deepseek-harness' ? pythonExample(path, target.line) : undefined
  const [view, setView] = useState<'code' | 'preview' | 'notes' | 'python'>(python ? 'python' : target.comments ? 'notes' : 'code')
  const pythonHtml = useHighlighted(view === 'python' ? python : undefined, 'python')
  const [copied, setCopied] = useState(false)

  useLayoutEffect(() => {
    const el = dialog.current!
    el.showModal()
    closeBtn.current?.focus()
    return () => el.close()
  }, [])

  const q = useQuery({
    queryKey: ['repo-file', repo.toLowerCase(), path],
    queryFn: () => getRepoFile(repo, path!),
    enabled: !!path,
    staleTime: 10 * 60_000,
  })
  const file = q.data
  const html = useHighlighted(file?.content, file?.language)
  const isMd = file?.language === 'markdown'
  const lineCount = useMemo(() => (file ? file.content.split('\n').length : 0), [file])

  // 有行號時捲到該處（留幾行上下文）
  useEffect(() => {
    if (!html || !target.line || !scroller.current || view !== 'code') return
    scroller.current.scrollTop = Math.max(0, (target.line - 4) * LINE_H)
  }, [html, target.line, view])

  const copy = async () => {
    if (!file) return
    try {
      await navigator.clipboard.writeText(file.content)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch { /* 剪貼簿權限被拒：不處理 */ }
  }

  const hlStart = target.line ?? 0
  const hlEnd = target.lineEnd ?? target.line ?? 0

  const excerpt = target.comments && file ? file.content.split('\n').slice(hlStart - 1, hlEnd) : []
  const aligned = excerpt.length === hlEnd - hlStart + 1 && Object.entries(target.comments ?? {}).every(
    ([n, [anchor]]) => +n < hlStart || +n > hlEnd || excerpt[+n - hlStart].includes(anchor),
  )

  return createPortal(
    <dialog
      ref={dialog}
      className="rfv"
      aria-label={path ? `檢視檔案 ${path}` : '選擇檔案'}
      onCancel={(e) => { e.preventDefault(); onClose() }}
      onKeyDown={(e) => e.stopPropagation()}
      onClick={(e) => { e.stopPropagation(); if (e.target === e.currentTarget) onClose() }}
    >
      <div className="rfv-panel">
        <header className="rfv-head">
          {path && target.matches.length > 1 && (
            <button type="button" className="btn btn-quiet btn-sm" onClick={() => setPath(null)} aria-label="回到檔案清單">
              <ArrowLeft size={16} />
            </button>
          )}
          <div className="rfv-title">
            <FileText size={16} aria-hidden />
            <span className="rfv-path" title={path ?? ''}>{path ?? `有 ${target.matches.length} 個符合的檔案`}</span>
            {file && <span className="rfv-meta num">{file.lines.toLocaleString()} 行{file.truncated ? '・已截斷' : ''}</span>}
          </div>
          {isMd && (
            <div className="seg" role="group" aria-label="顯示方式">
              <button type="button" aria-pressed={view === 'code'} onClick={() => setView('code')}>原始碼</button>
              <button type="button" aria-pressed={view === 'preview'} onClick={() => setView('preview')}>預覽</button>
            </div>
          )}
          {file && (
            <>
              <button type="button" className="btn btn-quiet btn-sm" onClick={copy} title="複製內容">
                {copied ? <Check size={16} /> : <Copy size={16} />}
              </button>
              <a className="btn btn-quiet btn-sm" href={target.line ? `${file.html_url}#L${hlStart}${hlEnd > hlStart ? `-L${hlEnd}` : ''}` : file.html_url}
                target="_blank" rel="noreferrer" title="在 GitHub 開啟">
                <ArrowSquareOut size={16} />
              </a>
            </>
          )}
          <button ref={closeBtn} type="button" className="btn btn-quiet btn-sm" onClick={onClose} aria-label="關閉">
            <X size={18} />
          </button>
        </header>

        {target.comments && file && (
          <div className="rfv-modes">
            <div className="seg" role="group" aria-label="原始碼顯示方式">
              {python && aligned && <button aria-pressed={view === 'python'} onClick={() => setView('python')}>Python 對照</button>}
              <button aria-pressed={view === 'notes'} onClick={() => setView('notes')}>中文註解</button>
              <button aria-pressed={view === 'code'} onClick={() => setView('code')}>完整原始碼</button>
            </div>
            <span>原檔 L{hlStart}–{hlEnd} · 複製按鈕保留原檔內容</span>
          </div>
        )}
        {!path ? (
          <ul className="rfv-choices">
            {target.matches.map((m) => (
              <li key={m}>
                <button type="button" onClick={() => setPath(m)}>
                  <span className="rfv-choice-dir">{m.includes('/') ? m.slice(0, m.lastIndexOf('/') + 1) : ''}</span>
                  <strong>{m.slice(m.lastIndexOf('/') + 1)}</strong>
                </button>
              </li>
            ))}
          </ul>
        ) : q.isLoading || (file && html === null && view === 'code') ? (
          <div className="rfv-pad"><TextSkeleton lines={14} /></div>
        ) : q.isError ? (
          <div className="rfv-pad"><ErrorState error={q.error} onRetry={() => q.refetch()} /></div>
        ) : file && view === 'python' && python && aligned ? (
          <div className="rfv-scroll rfv-notes" key="python">
            <p className="rfv-comment">Python 教學改寫 · 省略框架依賴與部分分支，無法單獨執行。切換「中文註解」可對照原檔。</p>
            <pre style={{whiteSpace:'pre-wrap', overflowWrap:'anywhere', font:'14px/1.75 var(--mono)'}}>
              <code className="hljs" dangerouslySetInnerHTML={{__html: pythonHtml ?? escapeHtml(python)}} />
            </pre>
          </div>
        ) : file && (view === 'notes' || view === 'python') ? (
          <div className="rfv-scroll rfv-notes" key="notes">
            {aligned ? excerpt.map((code, i) => (
              <AnnotatedLine key={i} number={hlStart + i} code={code} language={file.language}
                comment={target.comments?.[hlStart + i]?.[1]} />
            )) : <p>目前版本的程式碼與註解位置不符，請切換至完整原始碼。</p>}
          </div>
        ) : file && view === 'preview' ? (
          <div className="rfv-scroll rfv-pad"><MarkdownMath src={file.content} safe /></div>
        ) : file ? (
          <div ref={scroller} className="rfv-scroll">
            <div className="rfv-code">
              {hlStart > 0 && (
                <div className="rfv-hl" aria-hidden
                  style={{ top: (hlStart - 1) * LINE_H, height: (Math.max(hlEnd, hlStart) - hlStart + 1) * LINE_H }} />
              )}
              <pre className="rfv-gutter" aria-hidden>
                {Array.from({ length: lineCount }, (_, i) => i + 1).join('\n')}
              </pre>
              <pre className="rfv-src"><code className="hljs" dangerouslySetInnerHTML={{ __html: html ?? '' }} /></pre>
            </div>
          </div>
        ) : null}
      </div>
    </dialog>,
    document.body,
  )
}
