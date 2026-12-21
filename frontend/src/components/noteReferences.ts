// Run after figures and other generated appendices have been added to the note.
export function referencesLast(markdown: string): string {
  const lines = markdown.split('\n')
  const body: string[] = [], references: string[][] = []
  let fence = '', section: string[] | null = null, level = 0
  for (const line of lines) {
    const marker = /^\s*(`{3,}|~{3,})/.exec(line)
    if (marker) {
      if (!fence) fence = marker[1]
      else if (marker[1][0] === fence[0] && marker[1].length >= fence.length) fence = ''
      ;(section ?? body).push(line)
      continue
    }
    const heading = !fence ? /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line) : null
    if (section && !fence && ((heading && heading[1].length <= level) || /^\s*<!--.*?:end-->/.test(line))) {
      references.push(section)
      section = null
    }
    if (heading && /^(參考|參考文獻|References|Bibliography)\s*[:：]?$/i.test(heading[2])) {
      if (section) references.push(section)
      section = [line]
      level = heading[1].length
    } else if (section) {
      // Limit changes to reference prose, leaving URLs and fenced examples intact.
      const venue = /([^\s(（])([（(](?:ICML|ICLR|NeurIPS|NIPS|ACL|EMNLP|NAACL|EACL|COLING|CVPR|ICCV|ECCV|AAAI|IJCAI|KDD|SIGIR|WWW|ICRA|IROS|AKBC|arXiv)\s*20\d{2}[^()（）\n]*[)）])/gi
      section.push(fence ? line : line.split(/(https?:\/\/\S+)/).map((part, i) => i % 2 ? part : part.replace(venue, '$1 $2')).join(''))
    } else body.push(line)
  }
  if (section) references.push(section)
  if (!references.length) return markdown
  return body.join('\n').trimEnd() + '\n\n' + references.map(s => s.join('\n').trimEnd()).join('\n\n') + '\n'
}
