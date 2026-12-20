import { useEffect, useState, type ReactNode } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import { ArrowSquareOut, CheckCircle, Copy, Warning, WarningCircle, XCircle } from '@phosphor-icons/react'
import { getAskModels } from '../api/client'
import {
  checkCitations, checkNovelty, designExperiments, draftRelatedWork, getFusionTopicOptions, suggestVenues,
  type CitationCheckItem, type Level, type PaperBrief, type Verdict,
} from '../api/writing'
import { paperHref } from '../components/PaperCard'
import { PageHead, Spinner, errMsg } from '../components/ui'
import { track } from '../track'
import './WritingPage.css'

type Tab = 'check' | 'related' | 'novelty' | 'experiments' | 'venues'
const TABS: { id: Tab; label: string; hint: string }[] = [
  { id: 'check', label: '引用核對', hint: '逐句檢查草稿裡對別人研究的描述，數字與條件是否和原文一致。' },
  { id: 'related', label: '相關研究草稿', hint: '從一個問題融合寫出 Related Work 段落，附 BibTeX。' },
  { id: 'novelty', label: '撞題檢查', hint: '找出論文庫裡和你的構想最接近的研究，說明差異在哪。' },
  { id: 'experiments', label: '實驗設計', hint: '依假說和同類論文常用的資料集、模型，產生實驗計畫。' },
  { id: 'venues', label: '投稿建議', hint: '依相近論文發表的會議與截稿日，建議投稿方向。' },
]

const LEVEL: Record<Level, string> = { high: '高', medium: '中', low: '低' }

/* ───────── 共用元件 ───────── */
function ModelSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const q = useQuery({ queryKey: ['ask-models'], queryFn: getAskModels, staleTime: 60_000 })
  useEffect(() => { if (!value && q.data?.default) onChange(q.data.default) }, [value, q.data, onChange])
  return (
    <label className="field wr-model">
      <span>模型</span>
      <select className="input" value={value} onChange={(e) => onChange(e.target.value)}>
        {(q.data?.models ?? []).map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
        {!q.data && <option value="">預設模型</option>}
      </select>
    </label>
  )
}

function TopicSelect({ value, onChange, optional }: { value: string; onChange: (v: string) => void; optional?: boolean }) {
  const q = useQuery({ queryKey: ['writing-topics'], queryFn: getFusionTopicOptions, staleTime: 60_000 })
  return (
    <label className="field">
      <span>問題融合</span>
      <select className="input" value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">{optional ? '不使用（改用下方構想）' : '請選擇…'}</option>
        {(q.data ?? []).map((t) => <option key={t.id} value={t.id}>{t.name}（{t.n_papers} 篇）</option>)}
      </select>
      {q.data && q.data.length === 0 && <small className="dim">還沒有問題融合，請先到「問題融合」建立一個。</small>}
    </label>
  )
}

function CopyButton({ text, label = '複製' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <button type="button" className="btn btn-sm" onClick={() => {
      void navigator.clipboard?.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1500) })
    }}>
      <Copy size={13} />{done ? '已複製' : label}
    </button>
  )
}

function PaperLink({ p }: { p: PaperBrief }) {
  return (
    <Link to={paperHref(p.conf, p.pid)} className="wr-paper">
      {p.title_zh || p.title}<span className="tag">{p.venue}</span>
    </Link>
  )
}

function Pending({ label }: { label: string }) {
  return <div className="wr-pending"><Spinner label={label} /></div>
}

function Failure({ error }: { error: unknown }) {
  return <div className="err-inline" role="alert">{errMsg(error)}</div>
}

function Section({ title, children, actions }: { title: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <section className="wr-sec">
      <header className="wr-sec-h"><h2>{title}</h2>{actions}</header>
      {children}
    </section>
  )
}

/* ───────── 引用核對 ───────── */
const VERDICT_ICON: Record<Verdict, ReactNode> = {
  consistent: <CheckCircle size={16} weight="fill" />,
  number_mismatch: <XCircle size={16} weight="fill" />,
  condition_mismatch: <Warning size={16} weight="fill" />,
  overclaim: <Warning size={16} weight="fill" />,
  no_support: <WarningCircle size={16} weight="fill" />,
  error: <WarningCircle size={16} weight="fill" />,
}

function CheckItem({ it }: { it: CitationCheckItem }) {
  const conds = it.evidence ? Object.entries(it.evidence.conditions || {}).filter(([, v]) => v) : []
  return (
    <li className={`wr-check v-${it.verdict}`}>
      <div className="wr-check-head">
        <span className="wr-verdict">{VERDICT_ICON[it.verdict]}{it.verdict_label}</span>
        {it.paper && <PaperLink p={it.paper} />}
      </div>
      <blockquote className="wr-sentence">{it.sentence}</blockquote>
      {it.explanation && <p>{it.explanation}</p>}
      {it.evidence && (
        <div className="wr-evidence">
          <b>論文庫的依據：</b>{it.evidence.claim}
          {conds.length > 0 && <div className="wr-tags">{conds.map(([k, v]) => <span key={k} className="tag">{k}: {v}</span>)}</div>}
          {it.evidence.url ? (
            <a href={it.evidence.url} target="_blank" rel="noreferrer" className="wr-pdf">
              原文第 {it.evidence.page} 頁<ArrowSquareOut size={12} />
            </a>
          ) : <span className="dim">（原文頁碼尚未找到，請以筆記為準）</span>}
          {it.evidence.snippet && <p className="wr-snippet">「…{it.evidence.snippet}…」</p>}
        </div>
      )}
      {it.suggestion && it.verdict !== 'consistent' && (
        <div className="wr-suggest"><b>建議改寫：</b>{it.suggestion}<CopyButton text={it.suggestion} /></div>
      )}
    </li>
  )
}

function CheckTab({ model }: { model: string }) {
  const [text, setText] = useState('')
  const m = useMutation({ mutationFn: () => checkCitations(text, model), onSuccess: () => track('writing_check') })
  const order: Verdict[] = ['number_mismatch', 'condition_mismatch', 'overclaim', 'no_support', 'error', 'consistent']
  const items = [...(m.data?.items ?? [])].sort((a, b) => order.indexOf(a.verdict) - order.indexOf(b.verdict))
  return (
    <>
      <label className="field">
        <span>草稿段落（可貼 LaTeX；只會核對含引用標記或具體數字的句子，一次最多 10 句）</span>
        <textarea className="input wr-textarea" rows={8} value={text} onChange={(e) => setText(e.target.value)}
          placeholder={'例如：Prior work \\cite{lee2026} improves QA accuracy by 10% with reranking.'} />
      </label>
      <div className="wr-actions">
        <button className="btn btn-primary" disabled={text.trim().length < 20 || m.isPending} onClick={() => m.mutate()}>
          {m.isPending ? '核對中…' : '開始核對'}
        </button>
      </div>
      {m.isPending && <Pending label="逐句比對論文庫的主張與原文，約需 1–2 分鐘…" />}
      {m.error && <Failure error={m.error} />}
      {m.data?.message && <p className="dim">{m.data.message}</p>}
      {m.data && items.length > 0 && (
        <Section title={`核對結果（${items.length} 句）`}>
          <p className="wr-summary">
            {Object.entries(m.data.counts ?? {}).filter(([, n]) => n > 0)
              .map(([k, n]) => `${items.find((x) => x.verdict === k)?.verdict_label ?? k} ${n} 句`).join('、')}
            {m.data.skipped > 0 && `；另有 ${m.data.skipped} 句超過上限未核對`}
          </p>
          <ul className="wr-list">{items.map((it, i) => <CheckItem key={i} it={it} />)}</ul>
          <p className="dim wr-foot">判斷只依論文庫已收錄的論文與主張；找不到依據不代表描述錯誤，可能是論文不在庫中。</p>
        </Section>
      )}
    </>
  )
}

/* ───────── 相關研究草稿 ───────── */
function RelatedTab({ model, initialTopic }: { model: string; initialTopic: string }) {
  const [topic, setTopic] = useState(initialTopic)
  const [lang, setLang] = useState<'en' | 'zh'>('en')
  const m = useMutation({ mutationFn: () => draftRelatedWork(topic, lang, model), onSuccess: () => track('writing_related') })
  const d = m.data
  return (
    <>
      <div className="wr-row">
        <TopicSelect value={topic} onChange={setTopic} />
        <label className="field">
          <span>語言</span>
          <select className="input" value={lang} onChange={(e) => setLang(e.target.value as 'en' | 'zh')}>
            <option value="en">英文</option><option value="zh">繁體中文</option>
          </select>
        </label>
      </div>
      <div className="wr-actions">
        <button className="btn btn-primary" disabled={!topic || m.isPending} onClick={() => m.mutate()}>
          {m.isPending ? '撰寫中…' : '產生草稿'}
        </button>
      </div>
      {m.isPending && <Pending label="依研究路線整理段落並加上引用…" />}
      {m.error && <Failure error={m.error} />}
      {d && (
        <>
          <Section title={`Related Work：${d.topic.name}`} actions={<CopyButton text={d.latex} label="複製 LaTeX" />}>
            {d.sections.map((s, i) => (
              <div key={i} className="wr-para">{s.heading && <h3>{s.heading}</h3>}<p>{s.paragraph}</p></div>
            ))}
            {d.gap && <div className="wr-para"><h3>尚未解決的缺口</h3><p>{d.gap}</p></div>}
            <p className="dim wr-foot">
              引用 {d.cited.length} 篇{d.uncited.length > 0 && `，未引用：${d.uncited.join('、')}`}
              {d.removed_keys.length > 0 && `；已移除模型編造的引用：${d.removed_keys.join('、')}`}。
              數字來自已查核的主張，送出前仍請對照原文。
            </p>
          </Section>
          <Section title="BibTeX" actions={<CopyButton text={d.bibtex} label="複製 BibTeX" />}>
            <pre className="wr-code">{d.bibtex}</pre>
          </Section>
        </>
      )}
    </>
  )
}

/* ───────── 撞題檢查 ───────── */
function IdeaBox({ value, onChange, placeholder }: { value: string; onChange: (v: string) => void; placeholder: string }) {
  return (
    <label className="field">
      <span>研究構想或摘要（至少 15 字）</span>
      <textarea className="input wr-textarea" rows={5} value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} />
    </label>
  )
}

function NoveltyTab({ model, idea, setIdea }: { model: string; idea: string; setIdea: (v: string) => void }) {
  const m = useMutation({ mutationFn: () => checkNovelty(idea, model), onSuccess: () => track('writing_novelty') })
  const d = m.data
  return (
    <>
      <IdeaBox value={idea} onChange={setIdea} placeholder="例如：在長期對話 Agent 中，讓模型自己決定何時讀取更細的記憶片段，以降低檢索成本並維持準確率。" />
      <div className="wr-actions">
        <button className="btn btn-primary" disabled={idea.trim().length < 15 || m.isPending} onClick={() => m.mutate()}>
          {m.isPending ? '比對中…' : '檢查撞題'}
        </button>
      </div>
      {m.isPending && <Pending label="在論文庫找最接近的研究並逐篇比較…" />}
      {m.error && <Failure error={m.error} />}
      {d && (
        <Section title={`整體重疊程度：${LEVEL[d.overlap]}`}>
          {d.summary && <p>{d.summary}</p>}
          <ul className="wr-list">
            {d.papers.map((p) => (
              <li key={p.id} className={`wr-nov sim-${p.similarity}`}>
                <div className="wr-check-head"><span className="wr-verdict">相似度 {LEVEL[p.similarity]}</span><PaperLink p={p} /></div>
                <p><b>重疊：</b>{p.overlap}</p>
                <p><b>你的不同：</b>{p.difference}</p>
              </li>
            ))}
          </ul>
          {d.suggestions.length > 0 && (
            <><h3>拉開差異的建議</h3><ul className="wr-bullets">{d.suggestions.map((s) => <li key={s}>{s}</li>)}</ul></>
          )}
          <p className="dim wr-foot">只比對論文庫已收錄的論文（以 AI 頂會為主），投稿前仍需自行查 arXiv 與 Google Scholar。</p>
        </Section>
      )}
    </>
  )
}

/* ───────── 實驗設計 ───────── */
function ExperimentsTab({ model, idea, setIdea, initialTopic }: { model: string; idea: string; setIdea: (v: string) => void; initialTopic: string }) {
  const [topic, setTopic] = useState(initialTopic)
  const m = useMutation({
    mutationFn: () => designExperiments({ topic_id: topic || undefined, idea: topic ? undefined : idea, model }),
    onSuccess: () => track('writing_experiments'),
  })
  const d = m.data
  const ready = topic ? true : idea.trim().length >= 15
  return (
    <>
      <TopicSelect value={topic} onChange={setTopic} optional />
      {!topic && <IdeaBox value={idea} onChange={setIdea} placeholder="沒有問題融合時，描述你想驗證的構想。" />}
      <div className="wr-actions">
        <button className="btn btn-primary" disabled={!ready || m.isPending} onClick={() => m.mutate()}>
          {m.isPending ? '設計中…' : '產生實驗計畫'}
        </button>
      </div>
      {m.isPending && <Pending label="統計同類論文的資料集與模型，撰寫計畫…" />}
      {m.error && <Failure error={m.error} />}
      {d && (
        <>
          <Section title={`同類論文常用（${d.n_papers} 篇、${d.n_claims} 條主張）`}>
            <div className="wr-two">
              <div><h3>資料集</h3><div className="wr-tags">{d.datasets.map((x) => <span key={x.name} className="tag">{x.name} × {x.count}</span>)}</div></div>
              <div><h3>模型</h3><div className="wr-tags">{d.models.map((x) => <span key={x.name} className="tag">{x.name} × {x.count}</span>)}</div></div>
            </div>
            {d.datasets.length === 0 && <p className="dim">這些論文還沒有抽出主張，統計是空的；先到問題融合跑一次比較會更準。</p>}
          </Section>
          {d.plans.map((p, i) => (
            <Section key={i} title={`計畫 ${i + 1}：${p.hypothesis}`}>
              <p>{p.setup}</p>
              <dl className="wr-dl">
                {(['baselines', 'datasets', 'metrics', 'ablations'] as const).map((k) => p[k].length > 0 && (
                  <div key={k}><dt>{{ baselines: 'Baseline', datasets: '資料集', metrics: '指標', ablations: '消融實驗' }[k]}</dt>
                    <dd>{p[k].join('、')}</dd></div>
                ))}
                {p.risks && <div><dt>風險</dt><dd>{p.risks}</dd></div>}
              </dl>
            </Section>
          ))}
        </>
      )}
    </>
  )
}

/* ───────── 投稿建議 ───────── */
function VenuesTab({ idea, setIdea }: { idea: string; setIdea: (v: string) => void }) {
  const m = useMutation({ mutationFn: () => suggestVenues(idea), onSuccess: () => track('writing_venues') })
  const d = m.data
  return (
    <>
      <IdeaBox value={idea} onChange={setIdea} placeholder="貼上摘要或研究構想。" />
      <div className="wr-actions">
        <button className="btn btn-primary" disabled={idea.trim().length < 15 || m.isPending} onClick={() => m.mutate()}>
          {m.isPending ? '分析中…' : '建議投稿會議'}
        </button>
      </div>
      {m.isPending && <Pending label="比對相近論文的發表會議…" />}
      {m.error && <Failure error={m.error} />}
      {d && (
        <Section title="建議會議">
          <table className="wr-table">
            <thead><tr><th>會議</th><th>相近論文</th><th>下一個截稿日</th><th>例子</th></tr></thead>
            <tbody>
              {d.items.map((v) => (
                <tr key={v.venue}>
                  <td><b>{v.venue}</b>{v.rank?.ccf && <span className="tag">CCF {v.rank.ccf}</span>}<div className="dim">{v.full}</div></td>
                  <td>{v.count} 篇（{Math.round(v.share * 100)}%）</td>
                  <td>{v.next_deadline ? (
                    <a href={v.next_deadline.link || undefined} target="_blank" rel="noreferrer">
                      {new Date(v.next_deadline.at).toLocaleDateString('zh-TW')}（{v.next_deadline.year}）
                    </a>
                  ) : <span className="dim">尚未公布</span>}</td>
                  <td>{v.examples.map((p) => <div key={p.id}><PaperLink p={p} /></div>)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="dim wr-foot">{d.note} 截稿日來自 ccfddl，請以會議官網為準。</p>
        </Section>
      )}
    </>
  )
}

/* ───────── 頁面 ───────── */
export default function WritingPage() {
  const [sp, setSp] = useSearchParams()
  const tab = (TABS.find((t) => t.id === sp.get('tab'))?.id ?? 'check') as Tab
  const initialTopic = sp.get('topic') ?? ''
  const [model, setModel] = useState('')
  const [idea, setIdea] = useState('')
  const cur = TABS.find((t) => t.id === tab)!
  return (
    <div className="page wr-page">
      <PageHead title="寫作助手">用論文庫裡已查核的主張與原文，幫你寫對、引對。</PageHead>
      <div className="wr-bar">
        <div className="seg" role="tablist" aria-label="寫作工具">
          {TABS.map((t) => (
            <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? 'on' : ''}
              onClick={() => setSp((p) => { const n = new URLSearchParams(p); n.set('tab', t.id); return n }, { replace: true })}>
              {t.label}
            </button>
          ))}
        </div>
        {tab !== 'venues' && <ModelSelect value={model} onChange={setModel} />}
      </div>
      <p className="wr-hint">{cur.hint}</p>
      <div className="panel wr-panel">
        {tab === 'check' && <CheckTab model={model} />}
        {tab === 'related' && <RelatedTab model={model} initialTopic={initialTopic} />}
        {tab === 'novelty' && <NoveltyTab model={model} idea={idea} setIdea={setIdea} />}
        {tab === 'experiments' && <ExperimentsTab model={model} idea={idea} setIdea={setIdea} initialTopic={initialTopic} />}
        {tab === 'venues' && <VenuesTab idea={idea} setIdea={setIdea} />}
      </div>
    </div>
  )
}
