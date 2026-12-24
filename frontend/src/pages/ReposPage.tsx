import { useEffect, useRef, useState, type FormEvent, type ReactNode, type RefObject } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowClockwise, GithubLogo, Info, ArrowRight, CaretRight, GitBranch, Notebook, Star, Trash, WarningCircle,
} from '@phosphor-icons/react'
import {
  analyzeRepo, generateRepoLesson, deleteRepo, getRepo, getRepoCandidates, listRepos, resolveRepoPaths,
  type RepoDoc, type RepoEngine, type RepoSection, type RepoStatus,
} from '../api/client'
import MarkdownMath from '../components/MarkdownMath'
import RepoLesson from '../components/RepoLesson'
import { getRepoOverview } from '../components/RepoOverview'
import RepoFileViewer, { type FileTarget } from '../components/RepoFileViewer'
import { Empty, ErrorState, PageHead, Spinner, TextSkeleton, errMsg, fmt } from '../components/ui'
import './ReposPage.css'
import { AutoCrumbs } from '../components/Crumbs'
import RepoPapers from '../components/RepoPapers'

/* Repo 解析：GitHub repo → DeepWiki 依原始碼回答固定題組（定位、架構圖、執行流程、關鍵檔案、設計取捨）。
   首頁提供輸入與清單，進入報告後移至左欄，進行中每 3 秒輪詢。 */

const ACTIVE: RepoStatus[] = ['queued', 'running']
// 白話卡之後優先呈現的重點段落；其餘歸在「深入原始碼」
const KEY_SECTIONS = ['core', 'example', 'insights']
const STATUS_TEXT: Record<RepoStatus, string> = { queued: '排隊中', running: '解析中', done: '完成', error: '失敗' }

const repoPath = (repo: string) => `/repos/${repo}`

// 條列開頭的粗體結論在本頁自成一行(見 CSS)：粗體結尾或緊接在後的標點(「**實例：**」「**…推導。**」「**X**：」)
// 換行後會落到下一行開頭 → 一律拿掉
const tidy = (md: string) =>
  md.replace(/^(\s*(?:[-*+]|\d+[.)])\s+)\*\*([^*\n]+?)[：:。，,；;]?\*\*[ \t]*[：:。，,；;]?[ \t]*/gm, '$1**$2** ')

function StatusDot({ status }: { status?: RepoStatus | null }) {
  if (!status) return null
  return <span className={`repo-dot repo-dot-${status}`} title={STATUS_TEXT[status]} aria-label={STATUS_TEXT[status]} />
}

function RepoName({ repo }: { repo: string }) {
  const [owner, name] = repo.split('/')
  return <><span className="repo-namespace">{owner}/</span>{name}</>
}

function RepoPicker({ current }: { current?: string }) {
  const [sp] = useSearchParams()
  const prefill = sp.get('repo') ?? ''
  const [expanded, setExpanded] = useState(() => Boolean(prefill))
  useEffect(() => setExpanded(Boolean(prefill)), [current, prefill])
  const nav = useNavigate()
  const qc = useQueryClient()
  const [input, setInput] = useState(prefill)
  useEffect(() => { if (prefill) setInput(prefill) }, [prefill])
  const repos = useQuery({
    queryKey: ['repos'], queryFn: listRepos,
    refetchInterval: (q) => (q.state.data?.some((r) => ACTIVE.includes(r.status)) ? 3000 : false),
  })
  const cands = useQuery({ queryKey: ['repo-candidates'], queryFn: getRepoCandidates, staleTime: 60_000 })
  const start = useMutation({
    mutationFn: (repo: string) => analyzeRepo(repo),
    onSuccess: (d) => {
      setInput('')
      qc.invalidateQueries({ queryKey: ['repos'] })
      qc.invalidateQueries({ queryKey: ['repo-candidates'] })
      qc.setQueryData(['repo', d.repo.toLowerCase()], d)
      nav(repoPath(d.repo))
    },
  })
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (input.trim()) start.mutate(input.trim())
  }
  const Container = current ? 'aside' : 'div'
  const cur = current?.toLowerCase()
  const pending = (cands.data ?? []).filter((c) => c.status !== 'done')

  return (
    <Container className={current ? 'side repo-side' : 'repo-picker'}>
      {current && (
        <button className="btn btn-ghost btn-sm repo-switch" aria-expanded={expanded}
          onClick={() => setExpanded(!expanded)}>
          {expanded ? '收合清單' : '切換或新增 Repo'}
        </button>
      )}
      <form className="repo-form" onSubmit={submit}>
        <label htmlFor="repo-input" className={current ? 'repo-side-label' : 'sr-only'}>解析新的 GitHub Repo</label>
        <div className="input-icon">
          <GithubLogo size={current ? 16 : 21} aria-hidden />
          <input id="repo-input" className="input" value={input} onChange={(e) => setInput(e.target.value)}
            placeholder={current ? 'owner/repo 或 GitHub 網址' : '輸入 owner/repo 或貼上 GitHub 網址'} autoComplete="off" spellCheck={false} />
        </div>
        <button className="btn btn-primary btn-sm" disabled={!input.trim() || start.isPending}>
          {start.isPending ? '送出中…' : '開始解析'}
          {!current && <ArrowRight size={17} aria-hidden />}
        </button>
        {start.isError && <p className="repo-form-err" role="alert">{errMsg(start.error)}</p>}
      </form>

      <h2 className="repo-side-label">解析紀錄 {repos.data && <span>{repos.data.length}</span>}</h2>
      {repos.isLoading ? <TextSkeleton lines={3} /> : repos.isError && !repos.data ? (
        <ErrorState error={repos.error} onRetry={() => repos.refetch()} />
      ) : (
        <ul className="repo-list">
          {(repos.data ?? []).map((r) => (
            <li key={r.repo}>
              <Link to={repoPath(r.repo)} className="repo-item" aria-current={r.repo.toLowerCase() === cur ? 'page' : undefined}>
                {current ? <StatusDot status={r.status} /> : <GitBranch size={19} aria-hidden />}
                <span className="repo-item-name"><RepoName repo={r.repo} /></span>
                {!current && <>
                  <span className="repo-language">{r.language}</span>
                  <span className="repo-stars num">{r.stars != null && <><Star size={15} aria-label="星數" />{fmt(r.stars)}</>}</span>
                </>}
                {(!current || (r.status === 'running' && r.progress)) && <span className="repo-status">
                  {!current && <><StatusDot status={r.status} />{STATUS_TEXT[r.status]}</>}
                  {r.status === 'running' && r.progress && <span className="repo-item-n num">{r.progress.done}/{r.progress.total}</span>}
                </span>}
                {!current && <CaretRight size={16} aria-hidden />}
              </Link>
            </li>
          ))}
          {repos.data?.length === 0 && <li className="repo-side-empty">還沒有解析過的 repo</li>}
        </ul>
      )}

      {cands.isError && !cands.data && <ErrorState error={cands.error} onRetry={() => cands.refetch()} />}
      {pending.length > 0 && <>
        <h2 className="repo-side-label">來自 GitHub 筆記 <span>{pending.length}</span></h2>
        <ul className="repo-list">
          {pending.map((c) => (
            <li key={c.repo}>
              <button type="button" className="repo-item repo-cand" disabled={start.isPending}
                onClick={() => (c.status ? nav(repoPath(c.repo)) : start.mutate(c.repo))}
                title={c.status ? '查看解析狀態' : `解析 ${c.repo}`}>
                {current ? <StatusDot status={c.status} /> : <Notebook size={19} aria-hidden />}
                <span className="repo-item-name"><RepoName repo={c.repo} /><small>{c.summary}</small></span>
                {!current && <span className="repo-action">{c.status ? '查看狀態' : '解析'} <ArrowRight size={16} aria-hidden /></span>}
              </button>
            </li>
          ))}
        </ul>
      </>}
    </Container>
  )
}

function MetaLine({ d }: { d: RepoDoc }) {
  const m = d.meta ?? {}
  const parts: ReactNode[] = []
  if (m.stars != null) parts.push(<span key="s"><Star size={13} weight="fill" /> {fmt(m.stars)}</span>)
  if (m.language) parts.push(<span key="l">{m.language}</span>)
  if (m.license) parts.push(<span key="c">{m.license}</span>)
  if (m.pushed_at) parts.push(<span key="p">更新 {m.pushed_at}</span>)
  if (m.archived) parts.push(<span key="a" className="repo-archived">已封存</span>)
  return (
    <div className="repo-meta">
      {parts}
      <a href={`https://github.com/${d.repo}`} target="_blank" rel="noreferrer">GitHub </a>
      <a href={`https://deepwiki.com/${d.repo}`} target="_blank" rel="noreferrer">DeepWiki </a>
    </div>
  )
}

function Section({ s }: { s: RepoSection }) {
  return (
    <section id={`sec-${s.key}`} className={`repo-sec${KEY_SECTIONS.includes(s.key) ? ' repo-sec-key' : ''}`}>
      <h3>{s.title}</h3>
      {s.error
        ? <p className="repo-sec-err"><WarningCircle size={15} /> 這段沒有取得：{s.error}</p>
        : <MarkdownMath src={tidy(s.md)} />}
      {s.source_url && (
        <a className="repo-src" href={s.source_url} target="_blank" rel="noreferrer">
          在 DeepWiki 查看這段的引用來源 </a>
      )}
    </section>
  )
}

function LocalBanner({ engine, repo, sections }: { engine: RepoEngine; repo: string; sections: RepoSection[] }) {
  const files = engine.files ?? []
  const reduced = (engine.reduced ?? []).map((k) => sections.find((s) => s.key === k)?.title ?? k)
  return (
    <div className="repo-engine" role="note">
      <Info size={18} />
      <div>
        <strong>這份解析由本地 LLM 讀原始碼產生</strong>
        <p>
          DeepWiki 還沒有索引這個 repo，改由 <code>{engine.model || '本地模型'}</code>
          {files.length > 0 ? ` 讀取 ${files.length} 個重要檔案的摘錄` : ' 讀取原始碼摘錄'}後回答同一套問題。
          深度與準確度通常不如 DeepWiki，看到可疑內容請對照原始碼。
        </p>
        {reduced.length > 0 && (
          <p>
            模型可用的 context 較小，
            {reduced.length >= sections.length ? '所有段落' : `「${reduced.join('」「')}」`}
            改用較短的原始碼摘錄回答，細節可能更少。
          </p>
        )}
        <p>
          <a href={`https://deepwiki.com/${repo}`} target="_blank" rel="noreferrer">到 DeepWiki 建立索引 </a>
          <span>，完成後按「重新解析」就會改用 DeepWiki。</span>
        </p>
        {files.length > 0 && (
          <details>
            <summary>讀取的檔案</summary>
            <ul>{files.map((f) => <li key={f}><code>{f}</code></li>)}</ul>
          </details>
        )}
      </div>
    </div>
  )
}

/* 文中像檔案路徑的行內程式碼（`a/b.py`、`brain.py`、`agent.ts:120`）→ 交給後端對應到 repo 內的實際檔案，
   對得到的變成可點按鈕：檔案開右側檢視器，目錄開 GitHub。 */
const PATH_LIKE = /^[\w@.+\-/]+(?:\.[A-Za-z0-9]{1,8}|\/)(?::\d+(?:[-–]\d+)?|#L\d+(?:-L?\d+)?)?$|^[\w@.\-]+\/[\w@.\-/]+$/

function codeNodes(root: HTMLElement) {
  return Array.from(root.querySelectorAll<HTMLElement>('.md code, .repo-engine code'))
    .filter((el) => !el.closest('pre'))
}

function useFileLinks(root: RefObject<HTMLElement>, repo: string, signature: string, onOpen: (t: FileTarget) => void) {
  const [texts, setTexts] = useState<string[]>([])
  // 內容變動後重新收集候選字串（子元件的 innerHTML 已在本 effect 之前寫入 DOM）
  useEffect(() => {
    if (!root.current) return
    const found = new Set<string>()
    for (const el of codeNodes(root.current)) {
      const t = (el.textContent ?? '').trim()
      if (t.length >= 3 && t.length <= 200 && PATH_LIKE.test(t)) found.add(t)
    }
    const next = [...found].sort()
    setTexts((prev) => (prev.join('\n') === next.join('\n') ? prev : next))
  }, [root, signature])

  const q = useQuery({
    queryKey: ['repo-resolve', repo.toLowerCase(), texts],
    queryFn: () => resolveRepoPaths(repo, texts),
    enabled: texts.length > 0,
    staleTime: 30 * 60_000,
    retry: false,
  })
  const hits = q.data?.items
  const ref = q.data?.ref ?? 'HEAD'

  useEffect(() => {
    if (!root.current || !hits) return
    for (const el of codeNodes(root.current)) {
      const hit = hits[(el.textContent ?? '').trim()]
      if (!hit || el.classList.contains('repo-file')) continue
      el.classList.add('repo-file', hit.kind === 'dir' ? 'repo-file-dir' : 'repo-file-doc')
      el.dataset.ref = hit.text
      el.tabIndex = 0
      el.setAttribute('role', hit.kind === 'dir' ? 'link' : 'button')
      el.title = hit.kind === 'dir' ? '在 GitHub 開啟這個資料夾'
        : hit.matches.length > 1 ? `${hit.matches.length} 個符合的檔案，點擊選擇` : `檢視 ${hit.matches[0]}`
    }
  }, [root, hits, signature])

  const activate = (target: EventTarget | null) => {
    const el = (target as HTMLElement | null)?.closest<HTMLElement>('.repo-file')
    const hit = el?.dataset.ref ? hits?.[el.dataset.ref] : undefined
    if (!hit) return false
    if (hit.kind === 'dir') {
      window.open(`https://github.com/${repo}/tree/${encodeURIComponent(ref)}/${hit.matches[0]}`, '_blank', 'noopener')
    } else {
      onOpen({ matches: hit.matches, line: hit.line, lineEnd: hit.line_end })
    }
    return true
  }
  return {
    onClick: (e: React.MouseEvent) => { if (activate(e.target)) e.preventDefault() },
    onKeyDown: (e: React.KeyboardEvent) => {
      if ((e.key === 'Enter' || e.key === ' ') && activate(e.target)) e.preventDefault()
    },
  }
}

function Detail({ repo }: { repo: string }) {
  const nav = useNavigate()
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ['repo', repo.toLowerCase()], queryFn: () => getRepo(repo),
    refetchInterval: (s) => (s.state.data && ACTIVE.includes(s.state.data.status) ? 3000 : false),
    retry: (n, e) => (e as { response?: { status?: number } })?.response?.status !== 404 && n < 2,
  })
  const refresh = useMutation({
    mutationFn: () => analyzeRepo(repo, true),
    onSuccess: (d) => {
      qc.setQueryData(['repo', repo.toLowerCase()], d)
      qc.invalidateQueries({ queryKey: ['repos'] })
    },
  })
  const lesson = useMutation({
    mutationFn: () => generateRepoLesson(repo),
    onSuccess: (doc) => qc.setQueryData(['repo', repo.toLowerCase()], doc),
  })
  const del = useMutation({
    mutationFn: () => deleteRepo(repo),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['repos'] })
      qc.invalidateQueries({ queryKey: ['repo-candidates'] })
      nav('/repos')
    },
  })
  const articleRef = useRef<HTMLElement>(null)
  const [viewing, setViewing] = useState<FileTarget | null>(null)
  const signature = (q.data?.sections ?? []).map((s) => `${s.key}:${s.md.length}`).join('|')
    + `|${q.data?.engine?.files?.length ?? 0}`
  const fileLinks = useFileLinks(articleRef, q.data?.repo ?? repo, signature, setViewing)

  if (q.isLoading) return <TextSkeleton lines={10} />
  if (q.isError) {
    const notFound = (q.error as { response?: { status?: number } })?.response?.status === 404
    if (!notFound) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
    return (
      <Empty icon={<GithubLogo size={22} />} title={`尚未解析 ${repo}`}
        action={<button className="btn btn-primary btn-sm" disabled={refresh.isPending} onClick={() => refresh.mutate()}>開始解析</button>} />
    )
  }
  const d = q.data!
  const active = ACTIVE.includes(d.status)
  const sections = d.sections ?? []
  // 白話說明獨立成導言卡；舊版解析沒有這段時，全部當技術段落顯示
  const plain = sections.find((s) => s.key === 'plain')
  const key = sections.filter((s) => KEY_SECTIONS.includes(s.key))
  const tech = sections.filter((s) => s.key !== 'plain' && !KEY_SECTIONS.includes(s.key))
  const rest = [...key, ...tech]
  const [owner, name] = d.repo.split('/')

  const Overview = plain?.md && getRepoOverview(d.repo)
  const hasLesson = d.lesson?.version === 1
  const teaching = hasLesson || Overview
  const overview = Overview && <Overview onOpen={setViewing} sectionKeys={sections.filter(s => !s.error).map(s => s.key)} />
  const metadata = (
    <>
      {d.meta?.description && <p className="repo-desc">{d.meta.description}</p>}
      {!teaching && <MetaLine d={d} />}
      {!!d.meta?.topics?.length && (
        <div className="repo-topics">{d.meta.topics.slice(0, 12).map((t) => <span key={t} className="tag">{t}</span>)}</div>
      )}
      <div className="repo-actions">
        <button className="btn btn-ghost btn-sm" disabled={active || refresh.isPending} onClick={() => refresh.mutate()}>
          <ArrowClockwise size={15} /> 重新解析
        </button>
        <button className="btn btn-quiet btn-sm" disabled={active || del.isPending}
          onClick={() => { if (window.confirm(`刪除 ${d.repo} 的解析結果？`)) del.mutate() }}>
          <Trash size={15} /> 刪除
        </button>
        {d.updated && !active && <span className="repo-updated">解析於 {d.updated.slice(0, 10)}</span>}
      </div>
    </>
  )

  return (
    <article className="repo-detail" ref={articleRef} {...fileLinks}>
      {viewing && <RepoFileViewer repo={d.repo} target={viewing} onClose={() => setViewing(null)} />}
      <header className="repo-head">
        <h1><span className="repo-owner">{owner} /</span> {name}</h1>
        <RepoPapers repo={d.repo} />
        {teaching ? (
          <>
            <MetaLine d={d} />
            {hasLesson && d.lesson && <RepoLesson key={d.lesson.source} repo={d.repo} lesson={d.lesson} onOpen={setViewing} />}
            {overview && hasLesson ? <details className="repo-map-meta">
              <summary>查看原有專案圖解</summary>
              {overview}
            </details> : overview}
            <details className="repo-map-meta">
              <summary>原文簡介、標籤與解析操作</summary>
              {metadata}
            </details>
          </>
        ) : metadata}
      </header>

      {!active && d.status === 'done' && ((!hasLesson && !Overview) || d.lesson_status === 'error') && (
        <div className="repo-actions">
          {d.lesson_status === 'error' && <span>互動教學產生失敗，原筆記已保留。</span>}
          <button className="btn btn-ghost btn-sm" disabled={lesson.isPending} onClick={() => lesson.mutate()}>
            產生互動教學
          </button>
        </div>
      )}
      {lesson.isError && <ErrorState error={lesson.error} onRetry={() => lesson.mutate()} />}
      {active && (
        <div className="repo-progress" role="status">
          <Spinner label={d.lesson_status === 'running' ? '正在產生核心模組、資料流動畫與 Python 實驗…' : d.engine?.kind === 'local'
            ? `${STATUS_TEXT[d.status]}：DeepWiki 未索引，改由本地 LLM 讀原始碼${d.engine.files ? '' : '（clone 中）'}，每段約 1–3 分鐘`
            : `${STATUS_TEXT[d.status]}：DeepWiki 正在依原始碼回答，每段約 20–60 秒`} />
          {d.progress && (
            <div className="repo-bar" aria-hidden><span style={{ width: `${(d.progress.done / d.progress.total) * 100}%` }} /></div>
          )}
          {d.progress && <span className="num repo-bar-n">{d.progress.done}/{d.progress.total}</span>}
        </div>
      )}
      {d.status === 'error' && (
        <div className="repo-error" role="alert">
          <WarningCircle size={18} />
          <div>
            <strong>解析失敗</strong>
            <p>{d.error}</p>
            {sections.length > 0 && <p>以下為上一次的解析結果。</p>}
          </div>
        </div>
      )}

      {d.engine?.kind === 'local' && <LocalBanner engine={d.engine} repo={d.repo} sections={sections} />}

      {plain && (
        <section id="sec-plain" className="repo-plain" aria-label={plain.title}>
          <h2>{plain.title}</h2>
          {plain.error
            ? <p className="repo-sec-err"><WarningCircle size={15} /> 這段沒有取得：{plain.error}</p>
            : <MarkdownMath src={tidy(plain.md)} />}
        </section>
      )}

      {rest.length > 1 && (
        <nav className="repo-toc" aria-label="段落">
          {key.map((s) => <a key={s.key} href={`#sec-${s.key}`} className="repo-toc-key">{s.title}</a>)}
          {key.length > 0 && tech.length > 0 && <span className="repo-toc-sep" aria-hidden />}
          {tech.map((s) => <a key={s.key} href={`#sec-${s.key}`}>{s.title}</a>)}
        </nav>
      )}

      {key.map((s) => <Section key={s.key} s={s} />)}
      {key.length > 0 && tech.length > 0 && <h2 className="repo-group">深入原始碼</h2>}
      {tech.map((s) => <Section key={s.key} s={s} />)}

      {d.toc && (
        <details className="repo-wiki">
          <summary>DeepWiki 完整目錄</summary>
          <MarkdownMath src={d.toc} />
        </details>
      )}
    </article>
  )
}

export default function ReposPage() {
  const { owner, name } = useParams()
  const repo = owner && name ? `${owner}/${name}` : undefined
  if (!repo) return (
    <main className="repo-home">
      <PageHead title="Repo 解析">輸入 GitHub 專案，產生核心模組導讀、資料流動畫與可執行的 Python 範例。</PageHead>
      <RepoPicker />
    </main>
  )
  return (
    <div className="split repo-page">
      <RepoPicker current={repo} />
      <main className="repo-main">
        <AutoCrumbs />
        <Detail key={repo.toLowerCase()} repo={repo} />
      </main>
    </div>
  )
}
