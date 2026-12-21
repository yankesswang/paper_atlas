import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useQueryClient } from '@tanstack/react-query'
import { isAxiosError } from 'axios'
import { Sparkle, X } from '@phosphor-icons/react'
import { api } from '../api/client'
import ObsidianNote from './ObsidianNote'
import './NoteEditor.css'

interface Source { text: string; revision: string; versions: string[] }
interface Proposal { text: string; diff: string }
interface Props { conf: string; id: string; title: string; append: string; initialInstruction?: string; initialModel?: string; close: () => void }

function versionLabel(file: string) {
  const iso = file.replace(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2}).*$/, '$1-$2-$3T$4:$5:$6Z')
  return new Date(iso).toLocaleString('zh-TW', { hour12: false })
}

export default function NoteEditor({ conf, id, title, append, initialInstruction = '', initialModel, close }: Props) {
  const qc = useQueryClient()
  const dialog = useRef<HTMLDialogElement>(null)
  const editor = useRef<HTMLTextAreaElement>(null)
  const [source, setSource] = useState<Source>()
  const [draft, setDraft] = useState('')
  const [selection, setSelection] = useState('')
  const [preview, setPreview] = useState(false)
  const [instruction, setInstruction] = useState(initialInstruction)
  const pendingInstruction = useRef(initialInstruction)
  const [proposal, setProposal] = useState<Proposal>()
  const [direct, setDirect] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [locked, setLocked] = useState(false)
  const [key, setKey] = useState(() => sessionStorage.getItem('paperatlas_edit_key') || '')
  const dirty = !!source && (source.text !== draft || !!proposal)

  async function post<T>(action: string, data: unknown, version = '') {
    const response = await api.post<T>('/api/paper/note/edit/' + action, data, {
      params: { conf, id, version }, headers: key ? { 'X-Note-Edit-Key': key } : {},
    })
    return response.data
  }

  async function run(label: string, task: () => Promise<void>) {
    setBusy(label)
    setError('')
    setMessage('')
    try { await task() }
    catch (e) {
      const detail = isAxiosError(e) && e.response?.data?.detail
      if (isAxiosError(e) && e.response?.status === 403) setLocked(true)
      setError(typeof detail === 'string' ? detail : '操作失敗，請確認連線與檔案權限。')
    } finally { setBusy('') }
  }

  function load(version = '') {
    if (dirty && !confirm('放棄尚未儲存的草稿並載入此版本？')) return
    void run('讀取中…', async () => {
      const data = await post<Source>('read', {}, version)
      if (key) sessionStorage.setItem('paperatlas_edit_key', key)
      setLocked(false)
      if (version) {
        if (data.revision !== source?.revision) {
          setError('原始檔已更新，請重新載入後再選擇舊版。')
          return
        }
        setMessage('已載入舊版草稿，儲存後才會還原。')
      } else {
        setSource(data)
      }
      setDraft(data.text + (!version && !source && append ? '\n\n' + append + '\n' : ''))
      setProposal(undefined)
      setSelection('')
      setPreview(false)
      setDirect(false)
      if (append && !source) requestAnimationFrame(() => {
        const el = editor.current
        if (el) el.scrollTop = el.scrollHeight
      })
      if (!version && pendingInstruction.current) {
        const request = pendingInstruction.current
        pendingInstruction.current = ''
        setBusy('正在依問答修正筆記…')
        const result = await post<Proposal>('agent', {
          text: data.text, revision: data.revision, instruction: request, model: initialModel || undefined,
        })
        setProposal(result)
        setMessage('已產生對應段落的修改。按「套用並儲存」即可寫入原筆記。')
      }
    })
  }

  useEffect(() => {
    const node = dialog.current!
    node.showModal()
    load()
    return () => node.close()
  }, [])
  useEffect(() => {
    if (!dirty && !busy) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = '' }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty, busy])

  function dismiss() {
    if (!busy && (!dirty || confirm('放棄尚未儲存的修改？'))) close()
  }

  async function save(text: string, agent = false) {
    const data = await post<Source>('save', { revision: source?.revision, text,
      source: agent ? 'agent' : 'manual', instruction: agent ? instruction.trim() : '' })
    setSource(data)
    setDraft(data.text)
    setProposal(undefined)
    setDirect(false)
    setSelection('')
    setMessage('已寫入原始 Markdown，修改前的版本已備份。')
    void qc.invalidateQueries({ queryKey: ['paper', conf, id] })
    void qc.invalidateQueries({ queryKey: ['note-index'] })
  }

  function rememberSelection(el: HTMLTextAreaElement) {
    setSelection(el.value.slice(el.selectionStart, el.selectionEnd))
  }

  function ask() {
    void run('Agent 正在修改…', async () => {
      setDirect(false)
      const result = await post<Proposal>('agent', {
        text: draft, revision: source?.revision, selection, instruction: instruction.trim(), model: initialModel || undefined,
      })
      setProposal(result)
      if (direct) await save(result.text, true)
    })
  }

  return createPortal(<dialog className="note-editor" ref={dialog} aria-label="編輯原始筆記"
    onCancel={e => { e.preventDefault(); dismiss() }} onKeyDown={e => {
      e.stopPropagation()
      if ((e.ctrlKey || e.metaKey) && e.key === 's') {
        e.preventDefault()
        if (!busy && dirty && !proposal && draft.trim()) void run('儲存中…', () => save(draft))
      }
    }}>
    <header><div><strong>編輯原始筆記</strong><p>{title}</p></div>
      <button className="icon-btn" disabled={!!busy} aria-label="關閉編輯器" onClick={dismiss}><X size={20} /></button>
    </header>
    {locked && <form onSubmit={e => { e.preventDefault(); load() }}>
      <input type="password" className="input" placeholder="筆記編輯金鑰" aria-label="筆記編輯金鑰"
        value={key} onChange={e => setKey(e.target.value)} />
      <button className="btn btn-primary" disabled={!!busy}>解鎖編輯</button>
    </form>}
    {source && !locked && <>
      <div className="ne-row">
        <button className="btn btn-sm" disabled={!!busy || !!proposal} onClick={() => { setPreview(!preview); setSelection('') }}>
          {preview ? '返回編輯' : '預覽筆記'}</button>
        <select className="input" aria-label="版本紀錄" disabled={!!busy} value="" onChange={e => load(e.target.value)}>
          <option value="" disabled>版本紀錄（{source.versions.length}）</option>
          {source.versions.map(v => <option key={v} value={v}>{versionLabel(v)}</option>)}
        </select>
        <button className="btn btn-sm" disabled={!!busy} onClick={() => load()}>重新載入</button>
        <span>{dirty ? '尚未儲存' : '已同步'}</span>
      </div>
      {proposal ? <pre className="ne-body ne-diff">{proposal.diff.split('\n').map((line, i) =>
        <span key={i} className={line.startsWith('+') ? 'added' : line.startsWith('-') ? 'removed' : ''}>{line}{'\n'}</span>)}</pre>
        : preview ? <div className="ne-body"><ObsidianNote src={draft} /></div>
        : <textarea ref={editor} aria-label="原始 Markdown" className="ne-body" value={draft} readOnly={!!busy}
          spellCheck={false} onChange={e => { setDraft(e.target.value); setSelection(''); setMessage('') }}
          onSelect={e => rememberSelection(e.currentTarget)}
          onBlur={e => rememberSelection(e.currentTarget)} />}
      {proposal ? <div className="ne-row">
        <button className="btn" disabled={!!busy} onClick={() => setProposal(undefined)}>捨棄建議</button>
        <button className="btn" disabled={!!busy} onClick={() => {
          setDraft(proposal.text); setProposal(undefined); setSelection(''); setPreview(false)
        }}>套用後手動調整</button>
        <button className="btn btn-primary" disabled={!!busy} onClick={() => run('儲存中…', () => save(proposal.text, true))}>套用並儲存</button>
      </div> : <>
        <div className="ne-row">
          <Sparkle size={18} /><strong>Agent</strong><span>{selection ? '只改選取的 ' + selection.length + ' 字' : '整篇筆記'}</span>
          <label><input type="checkbox" checked={direct} disabled={!!busy} onChange={e => setDirect(e.target.checked)} />
            本次允許 Agent 直接儲存整份草稿</label>
        </div>
        <div className="ne-row">
          <textarea className="input ne-request" rows={2} aria-label="Agent 修改指令" value={instruction} disabled={!!busy}
            placeholder="例如：把選取的段落改成條列，保留所有數據與引用" onChange={e => setInstruction(e.target.value)} />
          <button className="btn" disabled={!!busy || !instruction.trim() || !draft.trim()} onClick={ask}>
            {direct ? '修改並直接儲存' : '產生修改建議'}</button>
          <button className="btn btn-primary" disabled={!!busy || !dirty || !draft.trim()} onClick={() => run('儲存中…', () => save(draft))}>
            儲存原始筆記</button>
        </div>
      </>}
    </>}
    {error && <p role="alert">{error}</p>}
    {(busy || message) && <p role="status">{busy || message}</p>}
    {!source && !locked && error && <button className="btn" onClick={() => load()}>重試</button>}
  </dialog>, document.body)
}
