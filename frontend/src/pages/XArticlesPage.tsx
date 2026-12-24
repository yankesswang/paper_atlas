import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import {
  Article, CaretDown, CheckCircle, Copy, Eye, FloppyDisk, FolderOpen, Lightning, LinkSimple,
  LinkedinLogo, Newspaper, NotePencil, PaperPlaneTilt, PencilSimple, Sparkle, WarningCircle, ArrowClockwise,
} from '@phosphor-icons/react'
import MarkdownMath from '../components/MarkdownMath'
import XPaperPicker from './XPaperPicker'
import './XArticlesPage.css'
import { AutoCrumbs } from '../components/Crumbs'

interface TitleOption {
  angle: string
  title: string
  hook_idea: string
}

interface SlopIssue {
  pattern: string
  category: string
  count: number
  sample: string
}

interface SlopReport {
  clean: boolean
  issue_count: number
  issues: SlopIssue[]
}

interface ContextInfo {
  used_note: boolean
  note_path: string | null
  note_chars: number
  has_insight?: boolean
  artifact_count?: number
  artifact_files?: string[]
}

interface WriterOption {
  id: string
  label: string
}

interface ReaderReview {
  outline?: {
    hook: string
    question: string
    answer: string
    sections: { heading: string; claim: string; evidence: string }[]
  }
  status: 'reviewed' | 'fallback'
  takeaway?: string
  changes?: string[]
  checks: string[]
}

type Outline = NonNullable<ReaderReview['outline']>
type OutlinePreview = { plan: Outline; revision: string }

// 後端依讀者選寫法：提到工程師或研究員時用技術拆解，其他一律寫給一般讀者。
const AUDIENCES = [
  { value: '對 AI 和科技有興趣的一般讀者', label: '一般讀者' },
  { value: 'AI 工程師與研究員', label: '工程師與研究員' },
]

function OutlineEditor({ plan, update }: { plan: Outline; update: (plan: Outline) => void }) {
  function sectionField(index: number, key: keyof Outline['sections'][number], value: string) {
    update({ ...plan, sections: plan.sections.map((s, i) => i === index ? { ...s, [key]: value } : s) })
  }
  return (
    <div className="xa-outline">
      <p>{plan.hook}</p>
      <label>讀者最想問什麼？
        <textarea className="xa-textarea" rows={2} value={plan.question} onChange={e => update({ ...plan, question: e.target.value })} />
      </label>
      {plan.sections.map((section, i) => (
        <details key={i}>
          <summary>{i + 1}　{section.heading || '未命名段落'}</summary>
          <label>小標<input className="xa-input" value={section.heading} onChange={e => sectionField(i, 'heading', e.target.value)} /></label>
          <label>論點<textarea className="xa-textarea" rows={3} value={section.claim} onChange={e => sectionField(i, 'claim', e.target.value)} /></label>
          <label>證據<textarea className="xa-textarea" rows={4} value={section.evidence} onChange={e => sectionField(i, 'evidence', e.target.value)} /></label>
        </details>
      ))}
      <label>結論<textarea className="xa-textarea" rows={3} value={plan.answer} onChange={e => update({ ...plan, answer: e.target.value })} /></label>
    </div>
  )
}

function ReviewNotes({ review }: { review?: ReaderReview }) {
  if (!review) return null
  const plan = review.outline
  return (
    <>
      {plan && (
        <details className="xa-cover-box xa-review">
          <summary>從 Hook 到結論 · {plan.sections.length} 個論點</summary>
          <strong>{plan.question}</strong>
          <p>{plan.hook}</p>
          <ol>
            {plan.sections.map((section, i) => (
              <li key={i}>
                <strong>{section.heading}</strong>
                <div>{section.claim}</div>
                <div className="xa-evidence">{section.evidence}</div>
              </li>
            ))}
          </ol>
          <strong>結論</strong>　{plan.answer}
        </details>
      )}
      {review.status === 'fallback' ? (
        <div className="xa-banner xa-banner--warn">{review.checks.join(' ')}</div>
      ) : (
        <details className="xa-cover-box xa-review">
          <summary>讀者視角審稿 · 已修訂{review.checks.length ? ` · ${review.checks.length} 項待確認` : ''}</summary>
          <strong>{review.takeaway}</strong>
          <ul>{review.changes?.map((change, i) => <li key={i}>{change}</li>)}</ul>
          {review.checks.length > 0 && <><strong>發布前確認</strong>
            <ul>{review.checks.map((check, i) => <li key={i}>{check}</li>)}</ul></>}
        </details>
      )}
    </>
  )
}

interface DraftResult {
  reader_review?: ReaderReview
  format?: 'short' | 'long'
  post_style?: 'single' | 'thread' | 'linkedin'
  title: string
  slug: string
  tags?: string[]
  hashtags?: string[]
  cover_url?: string
  cover_source?: string
  cover_error?: string
  cover_prompt?: string
  image_prompt?: string
  tweets?: string[]
  md_path: string | null
  word_count: number
  slop_report: SlopReport
  context_info?: ContextInfo
  body_markdown: string
}

interface VaultPostSummary {
  folder: string
  title: string
  format: 'short' | 'long'
  short_style?: string | null
  tweet_count?: number | null
  cover: string | null
  date: string
  tags: string[]
  md_path: string
  slop: SlopReport
}

interface SourceNoteItem {
  kind: 'note'
  title: string
  source_file: string
  source_url: string
  category: string
  date: string
}

interface LinkedInHistoryItem {
  idx: number
  title: string
  text: string
  time_label: string
  reactions: number
  comments: number
  reposts: number
  social_raw: string
  word_count: number
  lang: 'zh' | 'en'
  hashtags: string[]
  url?: string | null
  urn?: string | null
  md_path?: string | null
}

interface LinkedInHistoryResp {
  synced_at: string | null
  folder?: string
  stats: {
    total_posts?: number
    total_reactions?: number
    total_comments?: number
    avg_reactions?: number
    max_reactions?: number
    avg_words?: number
    zh_count?: number
    en_count?: number
    top_hashtags?: { tag: string; count: number }[]
  }
  total_filtered?: number
  items: LinkedInHistoryItem[]
}

interface LoadedPost {
  reader_review?: ReaderReview
  audio?: { label: string; url: string }[]
  md_path: string
  folder: string
  format: 'short' | 'long'
  short_style?: string | null
  tweets?: string[]
  title: string
  cover: string | null
  cover_url?: string | null
  date: string
  tags: string[]
  body_markdown: string
  preview_markdown?: string
  word_count: number
  slop_report: SlopReport
}

function TweetCards({
  tweets,
  postStyle,
  onCopy,
}: {
  tweets: string[]
  postStyle?: string | null
  onCopy: (text: string) => void
}) {
  const total = tweets.length
  const isLi = postStyle === 'linkedin'
  return (
    <div className="xa-thread-stack">
      {tweets.map((tw, idx) => {
        const lenHint = isLi
          ? (tw.length >= 420 && tw.length <= 980 ? '✓ LinkedIn 黃金實戰長度（420–950 字）' : tw.length < 420 ? '偏短（可補充踩坑或數據）' : '較長長貼文')
          : total > 1
            ? (tw.length <= 280 ? '✓ 串文單則好讀（≤280 字）' : '較長（適合 X Premium）')
            : (tw.length >= 160 && tw.length <= 340 ? '✓ X 單則高密度黃金長度' : tw.length <= 280 ? '✓ 精簡好讀' : '較長（適合 X Premium / 長推）')
        return (
          <div key={idx} className="xa-tweet-card">
            <div className="xa-tweet-head">
              <div className="xa-tweet-author">
                <span className="xa-tweet-avatar" style={isLi ? { background: '#0a66c2' } : undefined}>A</span>
                <div>
                  <div>Arthur</div>
                  <div className="xa-tweet-handle">
                    {isLi ? 'LinkedIn 技術貼文' : total > 1 ? `X Thread ${idx + 1} / ${total}` : 'X 單則短貼文'}
                  </div>
                </div>
              </div>
              <button type="button" className="btn btn-sm" onClick={() => onCopy(tw)}>
                <Copy size={13} /> 複製{total > 1 ? `第 ${idx + 1} 則` : ''}
              </button>
            </div>
            <div className="xa-tweet-body">{tw}</div>
            <div className="xa-tweet-foot">
              <span>{tw.length} 字</span>
              <span>{lenHint}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

export default function XArticlesPage() {
  const [sp] = useSearchParams()
  const initPipeline = sp.get('pipeline') === 'long' ? 'long' : 'short'
  const initMode = sp.get('mode') === 'blog' ? 'blog' : 'paper'
  const initConf = sp.get('conf') || ''
  const initId = sp.get('id') || ''
  const initUrl = sp.get('url') || ''
  const initFile = sp.get('file') || ''
  const initPaperTitle = sp.get('title') || ''

  const [pipeline, setPipeline] = useState<'short' | 'long'>(initPipeline)
  const [tab, setTab] = useState<'create' | 'vault' | 'linkedin'>(
    sp.get('tab') === 'linkedin' ? 'linkedin' : sp.get('tab') === 'vault' ? 'vault' : 'create'
  )
  const [mode, setMode] = useState<'paper' | 'blog'>(
    initConf && initId ? 'paper' : (initUrl || initFile || initMode === 'blog') ? 'blog' : 'paper'
  )

  // Shared source state
  const [conf, setConf] = useState(initConf)
  const [paperId, setPaperId] = useState(initId)
  const [paperHint, setPaperHint] = useState(initPaperTitle)
  const [sourceUrl, setSourceUrl] = useState(initUrl)
  const [sourceFile, setSourceFile] = useState(initFile)
  const [topic, setTopic] = useState(initUrl || initFile ? initPaperTitle : '')
  const [material, setMaterial] = useState('')
  const [artifactPaths, setArtifactPaths] = useState('')
  const [autoArtifacts, setAutoArtifacts] = useState(true)
  const [writerModel, setWriterModel] = useState('')
  const [writerOptions, setWriterOptions] = useState<WriterOption[]>([])
  const [audience, setAudience] = useState(AUDIENCES[0].value)
  const [autoImage, setAutoImage] = useState(true)
  const [saveObsidian, setSaveObsidian] = useState(true)

  // Shared Hook-first ideation state (for BOTH short and long pipelines)
  const [customTitle, setCustomTitle] = useState('')
  const [selectedHook, setSelectedHook] = useState('')
  const [titles, setTitles] = useState<TitleOption[]>([])

  // Short pipeline specific state
  const [shortStyle, setShortStyle] = useState<'single' | 'thread' | 'linkedin'>('single')
  const [shortAngle, setShortAngle] = useState('')

  // Visual source picker state
  const [changingPaper, setChangingPaper] = useState(false)
  const [changingNote, setChangingNote] = useState(false)
  const [noteSettingsOpen, setNoteSettingsOpen] = useState(false)
  const [noteTitle, setNoteTitle] = useState(initPaperTitle)
  const [notePickQ, setNotePickQ] = useState('')
  const [noteChoices, setNoteChoices] = useState<SourceNoteItem[]>([])

  const [paperCtx, setPaperCtx] = useState<ContextInfo | null>(null)
  const [draft, setDraft] = useState<DraftResult | null>(null)
  const [cfgInfo, setCfgInfo] = useState<{ vault_dir: string; blog_prompt_loaded: boolean; workflow_loaded: boolean; linkedin_prompt_loaded?: boolean; linkedin_voice_count?: number } | null>(null)

  // Saved Copy Vault state
  const [posts, setPosts] = useState<VaultPostSummary[]>([])
  const [vaultFilter, setVaultFilter] = useState<'all' | 'short' | 'long'>('all')
  const [searchQ, setSearchQ] = useState('')
  const [selectedPath, setSelectedPath] = useState<string>('')
  const [editorPost, setEditorPost] = useState<LoadedPost | null>(null)
  const [editTitle, setEditTitle] = useState('')
  const [editBody, setEditBody] = useState('')
  const [editDirty, setEditDirty] = useState(false)
  const [vaultView, setVaultView] = useState<'preview' | 'edit'>('preview')

  // LinkedIn Published History (separated from drafts)
  const [liData, setLiData] = useState<LinkedInHistoryResp | null>(null)
  const [liQ, setLiQ] = useState('')
  const [liTag, setLiTag] = useState('')
  const [liSort, setLiSort] = useState<'recent' | 'reactions' | 'length'>('recent')
  const [liSelectedIdx, setLiSelectedIdx] = useState<number | null>(null)

  const [busy, setBusy] = useState<'draft' | 'publish' | 'save' | 'load' | 'sync_li' | null>(null)
  const [statusMsg, setStatusMsg] = useState('')
  const [errorMsg, setErrorMsg] = useState('')

  async function refreshMeta(selectPath?: string) {
    try {
      const [c, p] = await Promise.all([
        api.get('/api/x-articles/config'),
        api.get('/api/x-articles/posts?limit=60&format=all'),
      ])
      setCfgInfo({
        vault_dir: c.data?.vault_dir || '',
        blog_prompt_loaded: !!c.data?.instructions?.blog_prompt_loaded,
        workflow_loaded: !!c.data?.instructions?.workflow_loaded,
        linkedin_prompt_loaded: !!c.data?.instructions?.linkedin_prompt_loaded,
        linkedin_voice_count: Number(c.data?.instructions?.linkedin_voice_count || 0),
      })
      if (Array.isArray(c.data?.writer?.options)) {
        const opts: WriterOption[] = c.data.writer.options
        setWriterOptions(opts)
        setWriterModel(cur => (opts.some(o => o.id === cur) || !opts.length ? cur : opts[0].id))
      }
      const list: VaultPostSummary[] = p.data?.posts || []
      setPosts(list)
      const requested = sp.get('post')
      const target = selectPath || selectedPath || list.find(p => p.folder === requested)?.md_path || list[0]?.md_path || ''
      if (target) openVaultPost(target)
    } catch {
      // ignore during startup
    }
  }

  async function openVaultPost(mdPath: string) {
    setSelectedPath(mdPath)
    setBusy('load')
    try {
      const { data } = await api.get<LoadedPost>('/api/x-articles/post', { params: { md_path: mdPath } })
      setEditorPost(data)
      setEditTitle(data.title)
      setEditBody(data.body_markdown)
      setEditDirty(false)
      setVaultView('preview')
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || '讀取文案失敗')
    } finally {
      setBusy(null)
    }
  }

  async function refreshLinkedInHistory(qStr = liQ, tagStr = liTag, sortStr = liSort) {
    try {
      const { data } = await api.get<LinkedInHistoryResp>('/api/x-articles/linkedin-history', {
        params: { q: qStr.trim(), tag: tagStr.trim(), sort: sortStr },
      })
      setLiData(data)
      if (data.items?.length && (liSelectedIdx === null || !data.items.some((i) => i.idx === liSelectedIdx))) {
        setLiSelectedIdx(data.items[0].idx)
      }
    } catch {
      // ignore
    }
  }

  async function handleSyncLinkedIn() {
    setErrorMsg(''); setStatusMsg(''); setBusy('sync_li')
    try {
      const { data } = await api.post('/api/x-articles/linkedin-history/sync')
      setStatusMsg(data.message || '已啟動 LinkedIn 歷史同步！')
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || '啟動同步失敗')
    } finally {
      setBusy(null)
    }
  }

  useEffect(() => {
    refreshMeta()
    refreshLinkedInHistory('', '', 'recent')
  }, [])

  useEffect(() => {
    if (tab !== 'linkedin') return
    const t = window.setTimeout(() => {
      refreshLinkedInHistory(liQ, liTag, liSort)
    }, 180)
    return () => window.clearTimeout(t)
  }, [tab, liQ, liTag, liSort])

  useEffect(() => {
    if (initConf && initId) {
      setTab('create')
      setMode('paper')
      setConf(initConf)
      setPaperId(initId)
      setPaperHint(initPaperTitle)
    } else if (initUrl || initFile || initMode === 'blog') {
      setTab('create')
      setMode('blog')
      setSourceFile(initFile)
      setSourceUrl(initUrl)
      setNoteTitle(initPaperTitle)
      setChangingNote(false)
      setNoteSettingsOpen(false)
      setTopic(initPaperTitle)
    }
  }, [initConf, initId, initUrl, initFile, initMode, initPaperTitle])

  useEffect(() => {
    setPaperCtx(null)
    if (mode !== 'paper' || !conf.trim() || !paperId.trim()) return
    let alive = true
    const t = window.setTimeout(() => {
      api.get('/api/x-articles/paper/context', { params: { conf: conf.trim(), id: paperId.trim() } })
        .then(({ data }) => { if (alive) setPaperCtx(data?.context_info || null) })
        .catch(() => { if (alive) setPaperCtx(null) })
    }, 250)
    return () => { alive = false; window.clearTimeout(t) }
  }, [mode, conf, paperId])

  // Fetch searchable Obsidian / Model / Digest notes for visual picker
  useEffect(() => {
    if (tab !== 'create' || mode !== 'blog') return
    let alive = true
    const t = window.setTimeout(() => {
      api.get('/api/x-articles/sources', {
        params: { kind: 'note', q: notePickQ.trim(), limit: 30 },
      })
        .then(({ data }) => { if (alive) setNoteChoices(data?.items || []) })
        .catch(() => { if (alive) setNoteChoices([]) })
    }, 180)
    return () => { alive = false; window.clearTimeout(t) }
  }, [tab, mode, notePickQ])

  const counts = useMemo(() => {
    let shortC = 0
    let longC = 0
    for (const p of posts) {
      if (p.format === 'short') shortC += 1
      else longC += 1
    }
    return { all: posts.length, short: shortC, long: longC }
  }, [posts])

  const filteredPosts = useMemo(() => {
    const q = searchQ.trim().toLowerCase()
    return posts.filter((p) => {
      if (vaultFilter !== 'all' && p.format !== vaultFilter) return false
      if (!q) return true
      return p.title.toLowerCase().includes(q) || p.folder.toLowerCase().includes(q)
    })
  }, [posts, vaultFilter, searchQ])

  const ready = mode === 'paper' ? !!(conf.trim() && paperId.trim())
    : !!(sourceUrl.trim() || sourceFile.trim() || topic.trim())
  const hookInput = JSON.stringify({
    ...(mode === 'paper' ? { conf: conf.trim(), id: paperId.trim() }
      : {
          topic: topic.trim(),
          source_url: sourceUrl.trim(),
          source_file: sourceFile.trim(),
          material: material.trim(),
          artifact_paths: artifactPaths.trim(),
          auto_artifacts: autoArtifacts,
        }),
    pipeline,
    style: pipeline === 'short' ? shortStyle : 'single',
    audience: audience.trim(),
    ...(writerModel ? { writer_model: writerModel } : {}),
  })
  const [hookState, setHookState] = useState<'checking' | 'writing' | 'hit' | 'saved' | 'unsaved' | 'miss'>('miss')
  const hookPending = hookState === 'checking' || hookState === 'writing'
  const hookRequest = useRef<AbortController | null>(null)
  const picked = useRef<TitleOption | null>(null)

  const clearPicked = useCallback(() => {
    const old = picked.current
    if (!old) return
    setSelectedHook(value => value === old.hook_idea ? '' : value)
    setCustomTitle(value => value === old.title ? '' : value)
    setShortAngle(value => value === `${old.angle}：${old.title}` ? '' : value)
    picked.current = null
  }, [])

  const loadHooks = useCallback(async (action: 'restore' | 'generate' | 'refresh') => {
    hookRequest.current?.abort()
    const controller = new AbortController()
    hookRequest.current = controller
    if (action !== 'restore') {
      setErrorMsg('')
      setStatusMsg('')
      setHookState('writing')
    }
    try {
      const { data } = await api.post(`/api/x-articles/${mode}/hooks`, {
        ...JSON.parse(hookInput), cache_mode: action,
      }, { signal: controller.signal })
      if (controller.signal.aborted) return
      if (action === 'refresh') clearPicked()
      setTitles(data.options || [])
      setHookState(data.cache_status || 'miss')
      if (action !== 'restore' && data.options?.length) {
        requestAnimationFrame(() => {
          if (!controller.signal.aborted) document.querySelector<HTMLButtonElement>('.xa-title-opt')?.focus()
        })
      }
    } catch (err: any) {
      if (controller.signal.aborted) return
      setHookState('miss')
      setErrorMsg(err?.response?.data?.detail || (action === 'restore' ? '無法載入上次的開場，請再試一次。' : '發想開場失敗'))
    }
  }, [mode, hookInput, clearPicked])

  useEffect(() => {
    clearPicked()
    setTitles([])
    setHookState(ready ? 'checking' : 'miss')
    if (!ready) return
    const timer = window.setTimeout(() => loadHooks('restore'), 450)
    return () => {
      window.clearTimeout(timer)
      hookRequest.current?.abort()
    }
  }, [ready, loadHooks, clearPicked])

  function handleSelectHook(t: TitleOption) {
    picked.current = t
    setSelectedHook(t.hook_idea)
    if (pipeline === 'long') {
      setCustomTitle(t.title)
    } else {
      setShortAngle(`${t.angle}：${t.title}`)
    }
    setStatusMsg('')
    document.getElementById('xa-opening')?.focus()
  }

  const outlineInput = JSON.stringify({
    ...JSON.parse(hookInput),
    title: pipeline === 'long' ? customTitle.trim() : '',
    angle: pipeline === 'short' ? shortAngle.trim() : '',
    style: pipeline === 'short' ? shortStyle : '',
    hook: selectedHook.trim(),
  })
  const [preview, setPreview] = useState<{ input: string; data: OutlinePreview } | null>(null)
  const [planning, setPlanning] = useState(false)
  const outline = preview?.input === outlineInput ? preview.data : null
  const incomplete = outline && (!outline.plan.question.trim() || !outline.plan.answer.trim() ||
    outline.plan.sections.some(s => !s.heading.trim() || !s.claim.trim() || !s.evidence.trim()))

  async function planArticle() {
    setErrorMsg('')
    setPlanning(true)
    try {
      const { data } = await api.post<OutlinePreview>(`/api/x-articles/${mode}/outline`, JSON.parse(outlineInput))
      setPreview({ input: outlineInput, data })
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || '大綱規劃失敗，請再試一次。')
    } finally {
      setPlanning(false)
    }
  }

  async function handleGenLongDraft() {
    setErrorMsg(''); setStatusMsg(''); setBusy('draft')
    try {
      const payload = { ...JSON.parse(outlineInput), save: saveObsidian, auto_image: autoImage, outline }
      const { data } = await api.post<DraftResult>(`/api/x-articles/${mode}/draft`, payload)
      setDraft({ ...data, format: 'long' })
      if (data.md_path) {
        setStatusMsg('長文已生成並存入 Obsidian（Arthur_Blog/Posts）！')
        await refreshMeta(data.md_path)
      } else {
        setStatusMsg('長文草稿已生成（未存檔）。')
      }
    } catch (err: any) {
      if (err?.response?.status === 409) setPreview(null)
      const detail = err?.response?.data?.detail
      setErrorMsg(typeof detail === 'string' ? detail : '生成長文失敗，請檢查大綱與素材。')
    } finally {
      setBusy(null)
    }
  }

  async function handleGenShortDraft() {
    setErrorMsg(''); setStatusMsg(''); setBusy('draft')
    try {
      const endpoint = mode === 'paper' ? '/api/x-articles/paper/short' : '/api/x-articles/blog/short'
      const payload = mode === 'paper'
        ? { conf: conf.trim(), id: paperId.trim(), style: shortStyle, angle: shortAngle.trim(), hook: selectedHook.trim(), audience, save: saveObsidian, writer_model: writerModel, outline }
        : { topic: topic.trim(), source_url: sourceUrl.trim(), source_file: sourceFile.trim(), material: material.trim(), artifact_paths: artifactPaths.trim(), auto_artifacts: autoArtifacts, style: shortStyle, angle: shortAngle.trim(), hook: selectedHook.trim(), audience, save: saveObsidian, writer_model: writerModel, outline }
      const { data } = await api.post<DraftResult>(endpoint, { ...payload, auto_image: autoImage })
      setDraft({ ...data, format: 'short' })
      if (data.md_path) {
        setStatusMsg('短文已生成並存入 Obsidian（Arthur_Blog/Short_Posts）！')
        await refreshMeta(data.md_path)
      } else {
        setStatusMsg('短文草稿已生成（未存檔）。')
      }
    } catch (err: any) {
      if (err?.response?.status === 409) setPreview(null)
      setErrorMsg(err?.response?.data?.detail || err?.message || '生成短文失敗')
    } finally {
      setBusy(null)
    }
  }

  async function handleSaveEdit() {
    if (!editorPost) return
    setErrorMsg(''); setStatusMsg(''); setBusy('save')
    try {
      await api.put('/api/x-articles/post', {
        md_path: editorPost.md_path,
        title: editTitle,
        body_markdown: editBody,
      })
      setEditDirty(false)
      setStatusMsg('已儲存修改並同步更新 Obsidian 檔案與去 AI 味檢查！')
      await openVaultPost(editorPost.md_path)
      refreshMeta(editorPost.md_path)
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || '儲存失敗')
    } finally {
      setBusy(null)
    }
  }

  async function handlePublish(mdPath: string, target: 'x' | 'linkedin' = 'x') {
    setErrorMsg(''); setStatusMsg(''); setBusy('publish')
    try {
      const { data } = await api.post('/api/x-articles/publish', { md_path: mdPath, target })
      setStatusMsg(data.message || (target === 'linkedin' ? '已啟動獨立 Chrome 開啟 LinkedIn 發文框！' : '已啟動獨立 Chrome 視窗建立 X 草稿！'))
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || err?.message || `啟動 ${target === 'linkedin' ? 'LinkedIn' : 'X'} 發布器失敗`)
    } finally {
      setBusy(null)
    }
  }

  function copyText(t: string) {
    navigator.clipboard?.writeText(t)
    setStatusMsg('已複製到剪貼簿')
  }

  useEffect(() => {
    if (draft) document.getElementById('xa-result')?.scrollIntoView({ block: 'start' })
  }, [draft])

  const hasNote = !!sourceFile.trim()
  const webSource = /^https?:\/\//i.test(sourceUrl.trim()) ? sourceUrl.trim() : ''
  const noteLink = webSource || (hasNote && cfgInfo?.vault_dir
    ? `obsidian://open?path=${encodeURIComponent(cfgInfo.vault_dir + '/' + sourceFile.trim())}`
    : '')
  const format = pipeline === 'long' ? '長文' : shortStyle === 'thread' ? '串文'
    : shortStyle === 'linkedin' ? 'LinkedIn 貼文' : '短文'
  const hasOpening = !!selectedHook.trim()
  const rulesReady = cfgInfo?.blog_prompt_loaded && cfgInfo.workflow_loaded

  function resetIdeas() {
    setTitles([])
    setSelectedHook('')
    if (titles.some(t => t.title === customTitle)) setCustomTitle('')
    if (titles.some(t => `${t.angle}：${t.title}` === shortAngle)) setShortAngle('')
    setStatusMsg('')
    setErrorMsg('')
  }

  return (
    <div className="xa-page fade-in">
      <AutoCrumbs />
      <header className="xa-header">
        <h1 className="xa-title"><NotePencil size={26} /> X 創作工作台</h1>
        <div className="xa-btn-row">
          <button type="button" className={`btn btn-sm ${tab === 'create' ? 'btn-primary' : 'btn-ghost'}`} onClick={() => setTab('create')}>
            <NotePencil size={16} /> 創作
          </button>
          <button type="button" className={`btn btn-sm ${tab === 'vault' ? 'btn-primary' : 'btn-ghost'}`} onClick={() => setTab('vault')}>
            <FolderOpen size={16} /> 草稿區 <span className="xa-count">{posts.length}</span>
          </button>
          <button type="button" className={`btn btn-sm ${tab === 'linkedin' ? 'btn-primary' : 'btn-ghost'}`} onClick={() => setTab('linkedin')}>
            <LinkedinLogo size={16} weight="duotone" /> LinkedIn 歷史紀錄 <span className="xa-count">{liData?.stats?.total_posts ?? 0}</span>
          </button>
        </div>
      </header>
      {cfgInfo && (
        <details className="xa-rules">
          <summary className={rulesReady ? '' : 'xa-missing'}>{rulesReady ? '寫作規範' : '寫作規範未完整載入'}</summary>
          <div className="xa-badges">
            <span className={`xa-badge ${cfgInfo.blog_prompt_loaded ? 'xa-badge--ok' : 'xa-badge--warn'}`}>
              {cfgInfo.blog_prompt_loaded ? '✓ 寫作規範已載入' : '✗ 缺少寫作規範'}
            </span>
            <span className={`xa-badge ${cfgInfo.workflow_loaded ? 'xa-badge--ok' : 'xa-badge--warn'}`}>
              {cfgInfo.workflow_loaded ? '✓ Avoid-Slop 已啟用' : '✗ 缺少去 AI 味清單'}
            </span>
            {cfgInfo.linkedin_prompt_loaded && (
              <span className="xa-badge xa-badge--ok">✓ LinkedIn 規範</span>
            )}
            {(cfgInfo.linkedin_voice_count || 0) > 0 && (
              <span className="xa-badge xa-badge--ok">✓ 個人語氣庫 ({cfgInfo.linkedin_voice_count} 篇)</span>
            )}
          </div>
        </details>
      )}

      {statusMsg && <div role="status" className="xa-banner xa-banner--ok"><CheckCircle size={16} />{statusMsg}</div>}
      {errorMsg && <div role="alert" className="xa-banner xa-banner--err"><WarningCircle size={16} />{errorMsg}</div>}

      {/* TAB 1: CREATE */}
      {tab === 'create' && (
        <section className="xa-card xa-composer">
          <div className="xa-workspace">
            <div className="xa-source">
              <h2><span>1</span>選擇素材</h2>
              <div className="xa-switch">
                <button aria-pressed={mode === 'paper'} onClick={() => { if (mode !== 'paper') { setMode('paper'); resetIdeas() } }}>
                  <Article size={17} /> 論文
                </button>
                <button aria-pressed={mode === 'blog'} onClick={() => { if (mode !== 'blog') { setMode('blog'); resetIdeas() } }}>
                  <LinkSimple size={17} /> 網址與筆記
                </button>
              </div>
              {mode === 'paper' ? (
                <>
                  {ready && (
                    <div className="xa-selection" aria-live="polite">
                      <div className="xa-selection-head">
                        <span><CheckCircle size={17} weight="fill" /> 已選論文</span>
                        <button className="btn" aria-expanded={changingPaper} onClick={() => setChangingPaper(!changingPaper)}>
                          {changingPaper ? '收起' : '更換'}
                        </button>
                      </div>
                      <strong>{paperHint || `${conf} / ${paperId}`}</strong>
                      {paperCtx && (paperCtx.used_note
                        ? <div>已帶入深度筆記（{paperCtx.note_chars.toLocaleString()} 字）</div>
                        : <div className="xa-missing">尚無筆記，將使用論文摘要與中繼資料。</div>)}
                    </div>
                  )}
                  <XPaperPicker
                    visible={!ready || changingPaper}
                    conf={conf}
                    paperId={paperId}
                    onSelect={item => {
                      setChangingPaper(false)
                      if (conf === item.conf && paperId === String(item.id)) return
                      setConf(item.conf)
                      setPaperId(String(item.id))
                      setPaperHint(item.title_zh || item.title)
                      resetIdeas()
                    }}
                  />
                  <details className="xa-manual-details">
                    <summary>手動輸入論文 ID</summary>
                    <div className="xa-grid-2" style={{ marginTop: 10 }}>
                      <div className="xa-field" style={{ marginBottom: 0 }}>
                        <label className="xa-label" htmlFor="xa-conf">會議代碼 (conf)</label>
                        <input className="xa-input" id="xa-conf" value={conf} onChange={(e) => { setConf(e.target.value); setPaperHint(''); resetIdeas() }} placeholder="例：akbc / iclr2026" />
                      </div>
                      <div className="xa-field" style={{ marginBottom: 0 }}>
                        <label className="xa-label" htmlFor="xa-paperId">論文 ID</label>
                        <input className="xa-input" id="xa-paperId" value={paperId} onChange={(e) => { setPaperId(e.target.value); setPaperHint(''); resetIdeas() }} placeholder="例：StoyanovMXOLOF12" />
                      </div>
                    </div>
                  </details>
                </>
              ) : (
                <>
                  {(hasNote || webSource) && (
                    <div className="xa-selection xa-note-selection" aria-live="polite">
                      <div className="xa-selection-head">
                        <span><CheckCircle size={17} weight="fill" />{hasNote ? '已選擇筆記' : '已指定網址'}</span>
                        {hasNote && (
                          <button className="btn" aria-expanded={changingNote} onClick={() => setChangingNote(!changingNote)}>
                            {changingNote ? '收起' : '更換'}
                          </button>
                        )}
                      </div>
                      <strong>{hasNote ? noteTitle || sourceFile.split('/').pop() : topic || webSource}</strong>
                      {noteLink && (
                        <a href={noteLink} target="_blank" rel="noopener noreferrer"> {webSource ? '開啟原文' : '用 Obsidian 開啟'}
                        </a>
                      )}
                    </div>
                  )}
                  {(!hasNote || changingNote) && (
                    <div className="xa-picker-box">
                      <input
                        className="xa-input"
                        value={notePickQ}
                        onChange={(e) => setNotePickQ(e.target.value)}
                        type="search" aria-label="搜尋筆記" placeholder="搜尋筆記名稱"
                      />
                      <div className="xa-picker-list">
                        {noteChoices.length === 0 ? (
                          <div className="xa-picker-empty">找不到筆記，請換個關鍵字或展開進階設定貼上網址。</div>
                        ) : (
                          noteChoices.map((n) => {
                            const active = sourceFile === n.source_file
                            return (
                              <button
                                key={n.source_file}
                                type="button"
                                aria-pressed={active}
                                className={`xa-picker-item ${active ? 'active' : ''}`}
                                onClick={() => {
                                  setChangingNote(false)
                                  setNoteSettingsOpen(false)
                                  setNoteTitle(n.title)
                                  if (active) return
                                  setSourceFile(n.source_file)
                                  setSourceUrl(n.source_url || '')
                                  setTopic(n.title)
                                  resetIdeas()
                                }}
                              >
                                <div className="xa-picker-meta">
                                  <span className="xa-fmt-tag xa-fmt-tag--note">{n.category}</span>
                                  <span>{n.date}</span>
                                </div>
                                <div className="xa-picker-title">{n.title}</div>
                              </button>
                            )
                          })
                        )}
                      </div>
                    </div>
                  )}
                  <div className="xa-field">
                    <label className="xa-label" htmlFor="xa-material">補充觀點或實驗筆記（選填）</label>
                    <textarea className="xa-textarea" rows={3} id="xa-material" value={material} onChange={(e) => setMaterial(e.target.value)} placeholder="想強調的實測異常、對照條件或個人經驗" />
                  </div>
                  <div className="xa-field">
                    <label className="xa-label" htmlFor="xa-artifacts">實驗產物目錄 / 檔案（選填，預設自動掃描關聯 JSON / 樂譜 / Log / 程式碼）</label>
                    <input className="xa-input" id="xa-artifacts" value={artifactPaths} onChange={(e) => setArtifactPaths(e.target.value)} placeholder="例：output/acemusic_v1_flash_test, dkol/acemusic_backend.py" />
                    <label className="xa-picker-check" style={{ marginTop: 6 }}>
                      <input type="checkbox" checked={autoArtifacts} onChange={(e) => setAutoArtifacts(e.target.checked)} />
                      自動從筆記探索關聯實驗目錄與程式碼（Artifact Pack）
                    </label>
                  </div>
                  <details className="xa-note-settings" open={noteSettingsOpen}
                    onToggle={e => setNoteSettingsOpen(e.currentTarget.open)}>
                    <summary>
                      <span>進階設定</span>
                      <span>{noteSettingsOpen ? '點擊收合' : hasNote ? '點擊展開' : '點擊展開，貼上網址'} <CaretDown size={16} /></span>
                    </summary>
                    <div className="xa-field">
                      <label className="xa-label" htmlFor="xa-sourceUrl">文章網址</label>
                      <input className="xa-input" id="xa-sourceUrl" value={sourceUrl} onChange={(e) => setSourceUrl(e.target.value)} placeholder="https://..." />
                    </div>
                    <div className="xa-field">
                      <label className="xa-label" htmlFor="xa-sourceFile">筆記路徑</label>
                      <input className="xa-input" id="xa-sourceFile" value={sourceFile} onChange={e => { setSourceFile(e.target.value); setNoteTitle('') }} placeholder="例：AI Knowledge/Models/...md" />
                    </div>
                    <div className="xa-field">
                      <label className="xa-label" htmlFor="xa-topic">主題</label>
                      <input className="xa-input" id="xa-topic" value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="選填" />
                    </div>
                  </details>
                </>
              )}

            </div>
            <div className="xa-writing">
              <h2><span>2</span>撰寫文案</h2>
              <div className="xa-switch">
                <button aria-pressed={pipeline === 'short'} onClick={() => setPipeline('short')}>
                  <Lightning size={17} /> 短文
                </button>
                <button aria-pressed={pipeline === 'long'} onClick={() => setPipeline('long')}>
                  <Newspaper size={17} /> 長文
                </button>
              </div>
              {pipeline === 'short' && (
                <div className="xa-seg">
                  {(['single', 'thread', 'linkedin'] as const).map(style => (
                    <button key={style} className="btn btn-ghost" aria-pressed={shortStyle === style} onClick={() => setShortStyle(style)}>
                      {style === 'single' ? '單則' : style === 'thread' ? '串文' : 'LinkedIn'}
                    </button>
                  ))}
                </div>
              )}
              <div className="xa-field">
                <label className="xa-label" htmlFor="xa-title-input">{pipeline === 'long' ? '標題' : '切入角度'}</label>
                {pipeline === 'long'
                  ? <input id="xa-title-input" className="xa-input" value={customTitle} onChange={e => setCustomTitle(e.target.value)} placeholder="留空自動產生" />
                  : <input id="xa-title-input" className="xa-input" value={shortAngle} onChange={e => setShortAngle(e.target.value)} placeholder="例如：實測效能差異" />}
              </div>
              {writerOptions.length > 0 && (
                <div className="xa-field">
                  <label className="xa-label" htmlFor="xa-writer-model">寫作與審稿引擎</label>
                  <select id="xa-writer-model" className="xa-input" value={writerModel} onChange={e => setWriterModel(e.target.value)}>
                    {writerOptions.map(opt => (
                      <option key={opt.id} value={opt.id}>{opt.label}</option>
                    ))}
                  </select>
                </div>
              )}
              <div className="xa-field">
                <label className="xa-label" htmlFor="xa-audience">目標讀者</label>
                <select id="xa-audience" className="xa-input" value={audience} onChange={e => setAudience(e.target.value)}>
                  {AUDIENCES.map(a => <option key={a.value} value={a.value}>{a.label}</option>)}
                </select>
              </div>
              <div className="xa-field">
                <label className="xa-label" htmlFor="xa-opening">開場</label>
                <textarea id="xa-opening" className="xa-textarea" rows={4} value={selectedHook} onChange={e => setSelectedHook(e.target.value)}
                  placeholder="自己寫，或讓 AI 發想 6 個開場" />
              </div>
              {outline && (
                <fieldset className="xa-outline-panel" disabled={busy === 'draft'}>
                  <legend>{pipeline === 'short' ? `${format}論點骨架 · 點小標編輯` : '文章大綱 · 點小標編輯'}</legend>
                  <OutlineEditor plan={outline.plan} update={plan => setPreview({ input: outlineInput, data: { ...outline, plan } })} />
                  {incomplete && <span role="alert">請補齊問題、論點、證據與結論。</span>}
                  <button className="btn btn-ghost" onClick={() => setPreview(null)}>捨棄大綱</button>
                </fieldset>
              )}
              <div className="xa-save-options">
                <label className="xa-picker-check">
                  <input type="checkbox" checked={saveObsidian} disabled={busy === 'draft'} onChange={e => setSaveObsidian(e.target.checked)} />
                  自動儲存文案
                </label>
                <label className="xa-picker-check" title="優先取論文首頁或筆記配圖，沒有時用 GCC 生圖">
                  <input type="checkbox" checked={autoImage} disabled={busy === 'draft'} onChange={e => setAutoImage(e.target.checked)} />
                  自動配圖（無圖時用 GCC）
                </label>
              </div>
              <div className="xa-action-bar">
                <button className={`btn ${hasOpening ? 'btn-ghost' : 'btn-primary'}`} disabled={!ready || hookPending || planning || busy !== null} onClick={() => loadHooks(titles.length ? 'refresh' : 'generate')}>
                  {titles.length ? <ArrowClockwise size={17} /> : <Sparkle size={17} />}
                  {hookState === 'checking' ? '載入開場中…' : hookState === 'writing' ? '發想中…' : titles.length ? '重新發想' : '發想 6 個開場'}
                </button>
                {!outline && (
                  <button className="btn btn-ghost" disabled={!ready || planning || busy !== null || hookPending} onClick={planArticle}>
                    {planning ? '規劃中…' : '先看大綱'}
                  </button>
                )}
                <button className={`btn ${hasOpening || outline ? 'btn-primary' : 'btn-ghost'}`} disabled={!ready || busy !== null || planning || !!incomplete || hookState === 'writing'}
                  onClick={pipeline === 'short' ? handleGenShortDraft : handleGenLongDraft}>
                  <NotePencil size={17} /> {busy === 'draft' ? '寫作與審稿中…' : outline ? `照大綱寫${format}` : `生成${format}`}
                </button>
              </div>
            </div>
          </div>

          {titles.length > 0 && (
            <div style={{ marginTop: 20, paddingTop: 16, borderTop: '1px solid var(--border)' }}>
              <div className="xa-label" role="status">
                選擇開場（{titles.length} 則）
                {hookState === 'hit' && ' · 已載入上次結果'}
                {hookState === 'saved' && ' · 已儲存'}
                {hookState === 'unsaved' && ' · 儲存失敗，僅保留在此頁'}
              </div>
              <div className="xa-titles-grid">
                {titles.map((t, i) => (
                  <button
                    key={i}
                    type="button"
                    className={`xa-title-opt ${selectedHook === t.hook_idea ? 'selected' : ''}`}
                    onClick={() => handleSelectHook(t)}
                  >
                    <div style={{ fontSize: 11.5, color: 'var(--accent)', fontWeight: 700 }}>{t.angle}</div>
                    <div style={{ fontSize: 14, fontWeight: 700, marginTop: 3, lineHeight: 1.4 }}>{t.title}</div>
                    <div style={{ fontSize: 12.5, color: 'var(--text-2)', marginTop: 6, lineHeight: 1.55 }}>
                      「{t.hook_idea}」
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {draft && (
            <div id="xa-result" style={{ marginTop: 22, paddingTop: 18, borderTop: '1px solid var(--border)' }}>
              <div className="xa-editor-head">
                <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
                  <span className={`xa-fmt-tag ${draft.format === 'short' ? 'xa-fmt-tag--short' : 'xa-fmt-tag--long'}`}>
                    {draft.format === 'short' ? (draft.post_style === 'thread' ? '🧵 Thread' : draft.post_style === 'linkedin' ? '💼 LinkedIn' : '⚡ 短文') : '📰 長文'}
                  </span>
                  <strong>剛生成的文案（{draft.word_count} 字）</strong>
                  <span className={`xa-badge ${draft.slop_report.clean ? 'xa-badge--ok' : 'xa-badge--warn'}`}>
                    {draft.slop_report.clean ? '✓ 去 AI 味通過' : `⚠ ${draft.slop_report.issue_count} 項提醒`}
                  </span>
                  {draft.context_info?.used_note && (
                    <span className="xa-badge xa-badge--ok">
                      已沿用筆記 ({draft.context_info.note_chars.toLocaleString()} 字)
                    </span>
                  )}
                  {(draft.context_info?.artifact_count || 0) > 0 && (
                    <span className="xa-badge xa-badge--ok" title={(draft.context_info?.artifact_files || []).join(', ')}>
                      已帶入 {draft.context_info?.artifact_count} 份實驗產物
                    </span>
                  )}
                </div>
                <div className="xa-btn-row">
                  <button type="button" className="btn btn-sm" onClick={() => copyText(draft.body_markdown)}>
                    <Copy size={14} /> 複製全文
                  </button>
                  {draft.md_path && (
                    <>
                      <button type="button" className="btn btn-sm" onClick={() => setTab('vault')}>
                        <FolderOpen size={14} /> 在文案區檢視
                      </button>
                      <button type="button" className="btn btn-primary btn-sm" disabled={busy === 'publish'} onClick={() => handlePublish(draft.md_path!, 'x')}>
                        <PaperPlaneTilt size={14} /> {draft.format === 'short' ? '推到 X 發文框' : '推到 X Articles'}
                      </button>
                      <button type="button" className="btn btn-sm xa-btn-linkedin" disabled={busy === 'publish'} onClick={() => handlePublish(draft.md_path!, 'linkedin')}>
                        <LinkedinLogo size={15} weight="fill" /> 一鍵到 LinkedIn
                      </button>
                    </>
                  )}
                </div>
              </div>

              <ReviewNotes review={draft.reader_review} />
              {draft.cover_url && (
                <figure className="xa-illustration">
                  <img className="xa-reader-cover" src={draft.cover_url} alt={draft.cover_source || draft.title} />
                  <figcaption>
                    {draft.cover_source}
                    <a className="btn btn-ghost" download={`${draft.slug}.png`} href={draft.cover_url}>下載圖片</a>
                  </figcaption>
                </figure>
              )}
              {draft.cover_error && <div role="status" className="xa-banner xa-banner--warn">{draft.cover_error}</div>}
              {(draft.cover_prompt || draft.image_prompt) && (
                <details className="xa-cover-box">
                  <summary>配圖提示詞</summary>
                  <div className="xa-cover-code">{draft.cover_prompt || draft.image_prompt}</div>
                  <button type="button" className="btn btn-sm" onClick={() => copyText(draft.cover_prompt || draft.image_prompt || '')}>複製提示詞</button>
                </details>
              )}

              {draft.format === 'short' && draft.tweets && draft.tweets.length > 0 ? (
                <TweetCards tweets={draft.tweets} postStyle={draft.post_style} onCopy={copyText} />
              ) : (
                <pre className="xa-editor-body" style={{ whiteSpace: 'pre-wrap', margin: 0, maxHeight: 420, overflowY: 'auto' }}>
                  {`# ${draft.title}\n\n${draft.body_markdown}`}
                </pre>
              )}
            </div>
          )}
        </section>
      )}

      {/* TAB 2: SAVED COPY WORKSPACE */}
      {tab === 'vault' && (
        <div className="xa-vault-grid">
          <aside className="xa-vault-sidebar">
            <div className="xa-vault-head">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 14 }}>已儲存文案（{filteredPosts.length}）</strong>
                <button type="button" className="btn btn-sm" onClick={() => refreshMeta()} title="重新整理">
                  <ArrowClockwise size={14} />
                </button>
              </div>
              <div className="xa-filter-pills">
                <button
                  type="button"
                  className={`xa-filter-pill ${vaultFilter === 'all' ? 'active' : ''}`}
                  onClick={() => setVaultFilter('all')}
                >
                  全部 {counts.all}
                </button>
                <button
                  type="button"
                  className={`xa-filter-pill ${vaultFilter === 'short' ? 'active' : ''}`}
                  onClick={() => setVaultFilter('short')}
                >
                  ⚡ 短文 {counts.short}
                </button>
                <button
                  type="button"
                  className={`xa-filter-pill ${vaultFilter === 'long' ? 'active' : ''}`}
                  onClick={() => setVaultFilter('long')}
                >
                  📰 長文 {counts.long}
                </button>
              </div>
              <input
                className="xa-input"
                value={searchQ}
                onChange={(e) => setSearchQ(e.target.value)}
                placeholder="搜尋標題或日期..."
                style={{ padding: '7px 10px', fontSize: 13 }}
              />
            </div>
            <div className="xa-vault-list">
              {filteredPosts.map((p) => (
                <button
                  key={p.md_path}
                  type="button"
                  className={`xa-vault-item ${selectedPath === p.md_path ? 'active' : ''}`}
                  onClick={() => openVaultPost(p.md_path)}
                >
                  <div className="xa-vault-item-meta">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                      <span className={`xa-fmt-tag ${p.format === 'short' ? 'xa-fmt-tag--short' : 'xa-fmt-tag--long'}`}>
                        {p.format === 'short' ? (p.short_style === 'thread' ? `🧵 ${p.tweet_count || ''}則` : p.short_style === 'linkedin' ? '💼 LinkedIn' : '⚡ 短文') : '📰 長文'}
                      </span>
                      <span>{p.date}</span>
                    </span>
                    <span>{p.slop.clean ? '✓ 乾淨' : `⚠ ${p.slop.issue_count} 項`}</span>
                  </div>
                  <div className="xa-vault-item-title">{p.title}</div>
                </button>
              ))}
            </div>
          </aside>

          <section className="xa-card">
            {editorPost ? (
              <>
                <div className="xa-editor-head">
                  <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
                    <span className={`xa-fmt-tag ${editorPost.format === 'short' ? 'xa-fmt-tag--short' : 'xa-fmt-tag--long'}`}>
                      {editorPost.format === 'short' ? (editorPost.short_style === 'thread' ? '🧵 Thread' : editorPost.short_style === 'linkedin' ? '💼 LinkedIn' : '⚡ 短文') : '📰 長文'}
                    </span>
                    <span className="xa-badge">{editorPost.date}</span>
                    <span className="xa-badge">{editBody.trim().length} 字</span>
                    <span className={`xa-badge ${editorPost.slop_report.clean ? 'xa-badge--ok' : 'xa-badge--warn'}`}>
                      {editorPost.slop_report.clean ? '✓ 去 AI 味通過' : `⚠ ${editorPost.slop_report.issue_count} 項提醒`}
                    </span>
                  </div>
                  <div className="xa-btn-row">
                    <div className="xa-mode-pill" role="group" aria-label="檢視模式">
                      <button type="button" className={vaultView === 'preview' ? 'active' : ''} onClick={() => setVaultView('preview')}>
                        <Eye size={13} /> {editorPost.format === 'short' ? '貼文預覽' : '圖文預覽'}
                      </button>
                      <button type="button" className={vaultView === 'edit' ? 'active' : ''} onClick={() => setVaultView('edit')}>
                        <PencilSimple size={13} /> 編輯
                      </button>
                    </div>
                    <button type="button" className="btn btn-sm" onClick={() => copyText(editBody)}>
                      <Copy size={14} /> 複製
                    </button>
                    {vaultView === 'edit' && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!editDirty || busy === 'save'}
                        onClick={handleSaveEdit}
                      >
                        <FloppyDisk size={14} /> {busy === 'save' ? '儲存中...' : editDirty ? '儲存修改' : '已同步'}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={busy === 'publish'}
                      onClick={() => handlePublish(editorPost.md_path, 'x')}
                    >
                      <PaperPlaneTilt size={14} /> {editorPost.format === 'short' ? '推到 X 發文框' : '推到 X Articles'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm xa-btn-linkedin"
                      disabled={busy === 'publish'}
                      onClick={() => handlePublish(editorPost.md_path, 'linkedin')}
                    >
                      <LinkedinLogo size={15} weight="fill" /> 一鍵到 LinkedIn
                    </button>
                  </div>
                </div>

                <ReviewNotes review={editorPost.reader_review} />
                {!editorPost.slop_report.clean && (
                  <div className="xa-banner xa-banner--warn">
                    <WarningCircle size={16} />
                    <span>
                      偵測到 AI 味字詞：
                      {editorPost.slop_report.issues.map((i) => `「${i.sample}」(${i.category} ×${i.count})`).join('、')}
                    </span>
                  </div>
                )}

                {vaultView === 'preview' ? (
                  editorPost.format === 'short' ? (
                    <div style={{ padding: '6px 0' }}>
                      {editorPost.cover_url && (
                        <img
                          className="xa-reader-cover"
                          style={{ maxWidth: 620, margin: '0 auto 14px' }}
                          src={editorPost.cover_url}
                          alt={editorPost.title}
                        />
                      )}
                      <TweetCards
                        tweets={editorPost.tweets && editorPost.tweets.length > 0 ? editorPost.tweets : [editorPost.body_markdown]}
                        postStyle={editorPost.short_style}
                        onCopy={copyText}
                      />
                    </div>
                  ) : (
                    <article className="xa-reader">
                      {editorPost.cover_url && (
                        <img
                          className="xa-reader-cover"
                          src={editorPost.cover_url}
                          alt={editorPost.title}
                        />
                      )}
                      <h2 className="xa-reader-h1">{editorPost.title}</h2>
                      {editorPost.tags.length > 0 && (
                        <div className="xa-reader-tags">
                          {editorPost.tags.map((t) => (
                            <span key={t} className="xa-badge">#{t}</span>
                          ))}
                        </div>
                      )}
                      {editorPost.audio?.length ? (
                        <div className="xa-listening">
                          {editorPost.audio.map(track => (
                            <figure key={track.url}>
                              <figcaption>{track.label}</figcaption>
                              <audio controls preload="none" aria-label={track.label} src={track.url}
                                onPlay={e => {
                                  const current = e.currentTarget
                                  current.closest('.xa-listening')?.querySelectorAll('audio').forEach(a => {
                                    if (a !== current) a.pause()
                                  })
                                }} />
                            </figure>
                          ))}
                        </div>
                      ) : null}
                      <div className="xa-reader-prose">
                        <MarkdownMath src={editorPost.preview_markdown || editorPost.body_markdown} />
                      </div>
                    </article>
                  )
                ) : (
                  <>
                    <div className="xa-field">
                      <label className="xa-label">{editorPost.format === 'short' ? '文案索引標題' : '文章標題'}</label>
                      <input
                        className="xa-input"
                        value={editTitle}
                        onChange={(e) => { setEditTitle(e.target.value); setEditDirty(true) }}
                      />
                    </div>
                    <div className="xa-field" style={{ marginBottom: 0 }}>
                      <label className="xa-label">
                        {editorPost.format === 'short'
                          ? '短文內容（Thread 各則以 --- 分隔，儲存後同步寫回 Obsidian）'
                          : '正文內容（修改後按「儲存修改」即寫回 Obsidian post_zh.md）'}
                      </label>
                      <textarea
                        className="xa-editor-body"
                        value={editBody}
                        onChange={(e) => { setEditBody(e.target.value); setEditDirty(true) }}
                      />
                    </div>
                  </>
                )}
              </>
            ) : (
              <div style={{ padding: 40, textAlign: 'center', color: 'var(--text-2)' }}>
                選擇一篇文案以預覽。
              </div>
            )}
          </section>
        </div>
      )}

      {/* TAB 3: LINKEDIN PUBLISHED HISTORY (SEPARATED CONTENT + ANALYTICS) */}
      {tab === 'linkedin' && (() => {
        const stats = liData?.stats || {}
        const items = liData?.items || []
        const selected = items.find((i) => i.idx === liSelectedIdx) || items[0] || null
        return (
          <div className="xa-li-wrap">
            <div className="xa-kpi-grid">
              <div className="xa-kpi-card">
                <div className="xa-kpi-label">已發布 LinkedIn 貼文</div>
                <div className="xa-kpi-val">{stats.total_posts ?? 0} 篇</div>
                <div className="xa-kpi-sub">繁中 {stats.zh_count ?? 0} · 英文 {stats.en_count ?? 0}</div>
              </div>
              <div className="xa-kpi-card">
                <div className="xa-kpi-label">累計互動讚數</div>
                <div className="xa-kpi-val">{stats.total_reactions ?? 0}</div>
                <div className="xa-kpi-sub">平均 {stats.avg_reactions ?? 0} · 單篇最高 {stats.max_reactions ?? 0}</div>
              </div>
              <div className="xa-kpi-card">
                <div className="xa-kpi-label">平均字數</div>
                <div className="xa-kpi-val">{stats.avg_words ?? 0} 字</div>
                <div className="xa-kpi-sub">獨立存於 `Arthur_Blog/Linkedin_Data/`</div>
              </div>
              <div className="xa-kpi-card">
                <div className="xa-kpi-label">上次同步</div>
                <div className="xa-kpi-val" style={{ fontSize: 16 }}>{liData?.synced_at || '尚未同步'}</div>
                <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
                  <button type="button" className="btn btn-sm xa-btn-linkedin" disabled={busy === 'sync_li'} onClick={handleSyncLinkedIn}>
                    <LinkedinLogo size={14} weight="fill" /> {busy === 'sync_li' ? '啟動中...' : '同步最新'}
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => refreshLinkedInHistory()} title="重新載入">
                    <ArrowClockwise size={14} />
                  </button>
                </div>
              </div>
            </div>

            {(stats.top_hashtags || []).length > 0 && (
              <div className="xa-card" style={{ padding: '12px 16px', marginBottom: 16 }}>
                <div className="xa-filter-pills">
                  <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-2)', alignSelf: 'center', marginRight: 4 }}>
                    熱門標籤：
                  </span>
                  <button type="button" className={`xa-filter-pill ${liTag === '' ? 'active' : ''}`} onClick={() => setLiTag('')}>
                    全部
                  </button>
                  {(stats.top_hashtags || []).map((h) => (
                    <button
                      key={h.tag}
                      type="button"
                      className={`xa-filter-pill ${liTag.toLowerCase() === h.tag.toLowerCase() ? 'active' : ''}`}
                      onClick={() => setLiTag(liTag.toLowerCase() === h.tag.toLowerCase() ? '' : h.tag)}
                    >
                      #{h.tag} ({h.count})
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="xa-vault-grid">
              <aside className="xa-vault-sidebar">
                <div className="xa-vault-head">
                  <strong style={{ fontSize: 14 }}>歷史貼文（{items.length}）</strong>
                  <div className="xa-filter-pills">
                    <button type="button" className={`xa-filter-pill ${liSort === 'recent' ? 'active' : ''}`} onClick={() => setLiSort('recent')}>
                      最新發布
                    </button>
                    <button type="button" className={`xa-filter-pill ${liSort === 'reactions' ? 'active' : ''}`} onClick={() => setLiSort('reactions')}>
                      ♥ 最多讚
                    </button>
                    <button type="button" className={`xa-filter-pill ${liSort === 'length' ? 'active' : ''}`} onClick={() => setLiSort('length')}>
                      字數最多
                    </button>
                  </div>
                  <input
                    className="xa-input"
                    value={liQ}
                    onChange={(e) => setLiQ(e.target.value)}
                    placeholder="搜尋歷史貼文關鍵字..."
                    style={{ padding: '7px 10px', fontSize: 13 }}
                  />
                </div>
                <div className="xa-vault-list">
                  {items.map((it) => (
                    <button
                      key={it.idx}
                      type="button"
                      className={`xa-vault-item ${selected?.idx === it.idx ? 'active' : ''}`}
                      onClick={() => setLiSelectedIdx(it.idx)}
                    >
                      <div className="xa-vault-item-meta">
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <span className="xa-fmt-tag">{it.lang === 'zh' ? '繁中' : 'EN'}</span>
                          <span>{it.time_label || `#${it.idx}`}</span>
                        </span>
                        <span style={{ fontWeight: 700, color: it.reactions > 0 ? '#0a66c2' : undefined }}>
                          ♥ {it.reactions} · {it.word_count} 字
                        </span>
                      </div>
                      <div className="xa-vault-item-title">{it.title}</div>
                    </button>
                  ))}
                </div>
              </aside>

              <section className="xa-card">
                {selected ? (
                  <>
                    <div className="xa-editor-head">
                      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
                        <span className="xa-fmt-tag xa-fmt-tag--long">{selected.lang === 'zh' ? '繁體中文' : 'English'}</span>
                        {selected.time_label && <span className="xa-badge">{selected.time_label}</span>}
                        <span className="xa-badge xa-badge--ok">♥ {selected.reactions} 讚</span>
                        {selected.comments > 0 && <span className="xa-badge">💬 {selected.comments} 留言</span>}
                        <span className="xa-badge">{selected.word_count} 字</span>
                      </div>
                      <div className="xa-btn-row">
                        <button type="button" className="btn btn-sm" onClick={() => copyText(selected.text)}>
                          <Copy size={14} /> 複製全文
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => {
                            setTab('create')
                            setMode('blog')
                            setSourceFile(selected.md_path || '')
                            setSourceUrl(selected.url || '')
                            setTopic(`延伸改寫：${selected.title}`)
                            setMaterial(selected.md_path ? '' : selected.text)
                            setTitles([])
                            setSelectedHook('')
                            setStatusMsg('已將這篇 LinkedIn 歷史貼文帶入創作區，可先按「① 先發想 6 個 Hook」延伸成新長文或新貼文！')
                          }}
                        >
                          <Sparkle size={14} /> 延伸再創作
                        </button>
                      </div>
                    </div>

                    {selected.hashtags.length > 0 && (
                      <div className="xa-reader-tags" style={{ marginBottom: 14 }}>
                        {selected.hashtags.map((h) => (
                          <span key={h} className="xa-badge">#{h}</span>
                        ))}
                      </div>
                    )}

                    <div className="xa-tweet-card" style={{ maxWidth: 680 }}>
                      <div className="xa-tweet-head">
                        <div className="xa-tweet-author">
                          <span className="xa-tweet-avatar" style={{ background: '#0a66c2' }}>A</span>
                          <div>
                            <div>Arthur Wang</div>
                            <div className="xa-tweet-handle">LinkedIn · {selected.time_label || '歷史貼文'}</div>
                          </div>
                        </div>
                      </div>
                      <div className="xa-tweet-body">{selected.text}</div>
                    </div>
                  </>
                ) : (
                  <div style={{ padding: 40, textAlign: 'center', color: 'var(--text-2)' }}>
                    尚無符合條件的 LinkedIn 歷史貼文。
                  </div>
                )}
              </section>
            </div>
          </div>
        )
      })()}
    </div>
  )
}
