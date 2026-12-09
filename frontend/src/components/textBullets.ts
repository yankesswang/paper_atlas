/**
 * Utilities for turning dense prose (definitions, mechanisms, scope notes)
 * into clean, scannable bullet lists for authority concept views.
 */

export function toBullets(text: string): string[] {
  const rawLines = (text || '')
    .split(/\n+/)
    .map((ln) => ln.replace(/^\s*(?:[-•*]|\d+[.)、])\s*/, '').trim())
    .filter(Boolean)

  const out: string[] = []
  for (const line of rawLines) {
    if (line.length <= 28 || !/[。；]/.test(line)) {
      out.push(line)
      continue
    }
    // Split on sentence boundaries (。 or ；) outside parentheses
    let buf = ''
    let depth = 0
    for (let i = 0; i < line.length; i++) {
      const ch = line[i]
      if (ch === '(' || ch === '（') depth++
      else if ((ch === ')' || ch === '）') && depth > 0) depth--
      buf += ch
      if (depth === 0 && (ch === '。' || ch === '；')) {
        const clean = buf.trim()
        if (clean) out.push(clean)
        buf = ''
      }
    }
    if (buf.trim()) out.push(buf.trim())
  }
  return out
}

const EXCLUDE_RE = /^(?:但)?(?:不包含|不含|不涵蓋|不包括|區別於|而非|排除|不涉及)/
const EXCLUDE_INLINE_SPLIT = /[，,]\s*(?=(?:不包含|不含|不涵蓋|不包括|區別於|而非|而是聚焦))/

export function parseScopeBoundary(scopeNote: string): {
  includes: string[]
  excludes: string[]
} {
  const includes: string[] = []
  const excludes: string[] = []
  const sentences = toBullets(scopeNote)

  for (const sent of sentences) {
    const clauses = sent
      .split(EXCLUDE_INLINE_SPLIT)
      .map((c) => c.trim().replace(/^[；;，,]+|[；;，,]+$/g, ''))
      .filter(Boolean)
    for (const c of clauses) {
      if (EXCLUDE_RE.test(c) || /(?:不包含|不涵蓋|不包括|區別於)/.test(c)) {
        excludes.push(c)
      } else {
        includes.push(c)
      }
    }
  }
  return { includes, excludes }
}

/** Splits "動作名：說明" (also stripping Markdown **bold**) for instant scanability. */
export function splitStepLabel(text: string): { label?: string; body: string } {
  const clean = (text || '').replace(/\*\*/g, '').trim()
  const idx = clean.search(/[：:]/)
  if (idx > 0 && idx <= 18) {
    return {
      label: clean.slice(0, idx).trim(),
      body: clean.slice(idx + 1).trim(),
    }
  }
  return { body: clean }
}
