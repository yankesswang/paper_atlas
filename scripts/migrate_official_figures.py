"""Resumable, single-worker migration. Only explicitly supplied note roots are scanned."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import HTTPError

from pipelines.notes import official, paper_notes as pn


def paper_id(md):
    if not md.startswith("---"):
        return None
    m = official.PAPER.search(md.split("\n---", 1)[0])
    return m[1] if m else None


def transform(md, paper, urls):
    if paper_id(md) != paper:
        return md
    prefix = 'arxiv_' + paper.split('v')[0].replace('.', '_') + '_fig'
    return official.apply_urls(md, {m[1]: urls.get(str(int(m[2]))) for m in official.EMBED.finditer(md)
                                    if m[1].startswith(prefix)})


def save(path, before, result, state):
    digest = hashlib.sha256(before).hexdigest()
    backup = state / 'originals' / digest
    if not backup.exists():
        backup.write_bytes(before)
    if backup.read_bytes() != before:
        raise OSError("backup mismatch")
    encoded = result.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(encoded)
    try:
        shutil.copymode(path, tmp)
        if path.is_symlink() or path.read_bytes() != before:
            return 'conflict'
        with (state / 'changes.jsonl').open('a') as log:
            print(json.dumps([str(path), digest, hashlib.sha256(encoded).hexdigest()], ensure_ascii=False), file=log)
        os.replace(tmp, path)
        return 'converted'
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def run(args):
    state = args.state
    for folder in ('originals', 'maps'):
        (state / folder).mkdir(parents=True, exist_ok=True)
    lock = (state / 'lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    todo = defaultdict(list)
    stats = Counter()
    for root in args.roots:
        root = root.resolve(strict=True)
        for path in sorted(root.rglob('*.md')) if root.is_dir() else [root]:
            if path.is_symlink() or any(x.startswith('.') for x in path.relative_to(root).parts):
                continue
            md = path.read_text(errors='replace')
            if official.EMBED.search(md):
                paper = paper_id(md)
                if paper:
                    todo[paper].append(path)
                    if official.MARKER in md:
                        stats['revisit_converted'] += 1
                else:
                    stats['no_version'] += 1
            elif official.MARKER in md:
                stats['already_converted'] += 1
            elif '![[' in md:
                stats['other_notes_with_embeds'] += 1
    stats['eligible_notes'] = sum(map(len, todo.values()))
    stats['papers'] = len(todo)
    def cached(p):
        return state / 'maps' / (p + '.json')
    def report(status):
        atomic_json(state / 'progress.json', dict(stats, status=status, updated=time.strftime('%F %T')))
    report('running')
    last = 0
    for paper in sorted(todo, key=lambda p: (not cached(p).exists(), p not in args.priority)):
        target = cached(paper)
        try:
            if target.exists():
                urls = json.loads(target.read_text())
            elif args.cached_only:
                continue
            else:
                time.sleep(max(0, last + 3.2 - time.monotonic()))
                try:
                    html = pn.get_retry('https://arxiv.org/html/' + paper, timeout=25, tries=3, backoff=8)
                    urls = official.numbered(pn.html_figures(html.decode('utf-8', 'replace')), paper)
                except HTTPError as exc:
                    if exc.code != 404:
                        raise
                    urls = {}
                finally:
                    last = time.monotonic()
                atomic_json(target, urls)
                urls = {str(k): v for k, v in urls.items()}
            for path in todo[paper]:
                raw = path.read_bytes()
                md = raw.decode()
                result = transform(md, paper, urls)
                if result == md:
                    stats['unchanged'] += 1
                    continue
                outcome = save(path, raw, result, state) if args.apply else 'would_convert'
                stats[outcome] += 1
                if outcome != 'conflict':
                    stats['official_embeds'] += len(official.REMOTE.findall(result))
                    stats['retained_embeds_in_converted'] += len(official.EMBED.findall(result))
        except Exception as exc:
            stats['errors'] += 1
            with (state / 'errors.log').open('a') as f:
                print(paper, repr(exc), file=f)
            if isinstance(exc, HTTPError) and exc.code in (403,429):
                time.sleep(300)
        stats['processed_papers'] += 1
        report('running')
    report('cached_only' if args.cached_only else 'finished')
    print(dict(stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+')
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--cached-only', action='store_true')
    parser.add_argument('--priority', action='append', default=[])
    run(parser.parse_args())
