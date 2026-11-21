"""Course scripts for the retrieval component: the whole script of an exam's course in the solver request.

  python course_scripts.py build     extract and clean the PDFs once
                                     -> course_scripts/text/<id>.txt (with [PDF PAGE n] markers)
                                        and course_scripts/manifest.json (SHA-256 of every file)

run_harness.py uses script_block() when the harness switch `retrieval` is on. Every model gets the
same text; exams without a script (the essay) get no block. Only the main text of each script is
used (body_pages in sources.json): title pages, tables of contents, abbreviation and literature lists
and the glossary annex are left out.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def folder():
    return ROOT / 'course_scripts'


def manifest_path():
    return folder() / 'manifest.json'


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- text preparation

HEADER = re.compile(r'Prof\.\s|^©')
TOC_LINE = re.compile(r'_{4,}|(\.\s?){6,}\s*[\dIVXLC]+\s*$')
CONNECTORS = {'und', 'oder', 'bzw', 'sowie', 'bis', 'and', 'or', 'to'}


def clean_page(text):
    """Remove running headers, page numbers, table-of-contents lines and figure labels; join hyphenated
    line breaks ('Bo-' + 'den' -> 'Boden', but 'Natur-' + 'und' stays 'Natur- und')."""
    text = unicodedata.normalize('NFC', text).replace('­', '').replace('ﬁ', 'fi').replace('ﬂ', 'fl')
    text = text.replace('ﬀ', 'ff').replace('‐', '-').replace('‑', '-')
    lines = []
    for line in text.splitlines():
        line = re.sub(r'\s+', ' ', line).strip()
        if (not line or HEADER.search(line) or TOC_LINE.search(line)
                or re.fullmatch(r'[\dIVXLCivxlc ]+', line) or len(line) <= 3):
            continue
        lines.append(re.sub(r'^(\d+) \1 ', '', line))  # doubled page number ('175 175 ...')
    out = ''
    for line in lines:
        if out.endswith('-') and len(out) > 1 and out[-2].isalpha() and line[:1].islower() \
                and line.split(' ')[0].rstrip('.,;:') not in CONNECTORS:
            out = out[:-1] + line
        else:
            out = f'{out} {line}' if out else line
    return out


def repair_split_words(pages):
    """Rejoin words the PDF text layer split in two ('fest zustellen', 'Pflanz en', 'I ndustrie'): join a
    pair when the joined word occurs elsewhere in the same document and one of the two parts is rare
    there (fewer than 3 occurrences). Frequent pairs such as 'in dem' are never joined."""
    count = Counter(w.lower() for _, text in pages for w in re.findall(r'[^\W\d_]+', text))
    repaired = []
    for number, text in pages:
        out = []
        for word in text.split(' '):
            if out:
                a, b = out[-1], word
                if (re.fullmatch(r'[^\W\d_]+', a) and re.fullmatch(r'[^\W\d_]+[.,;:]?', b) and b[:1].islower()
                        and count[(a + b.rstrip('.,;:')).lower()] >= 1
                        and min(count[a.lower()], count[b.rstrip('.,;:').lower()]) < 3):
                    out[-1] = a + b
                    continue
            out.append(word)
        repaired.append((number, ' '.join(out)))
    return repaired


def build():
    """Extract and clean the main-text pages of every source in sources.json; write text/ and the manifest."""
    import pypdf
    sources = json.loads((folder() / 'sources.json').read_text(encoding='utf-8'))['sources']
    (folder() / 'text').mkdir(exist_ok=True)
    entries = []
    for source in sources:
        pdf = folder() / source['file']
        if sha_file(pdf) != source['sha256']:
            raise ValueError(f"{pdf.name}: SHA-256 differs from sources.json.")
        reader = pypdf.PdfReader(str(pdf))
        first, last = source['body_pages']
        pages = [(i + 1, clean_page(reader.pages[i].extract_text() or '')) for i in range(first - 1, last)]
        pages = repair_split_words(pages)
        text_file = folder() / 'text' / f"{source['id']}.txt"
        text_file.write_text(''.join(f'\n\n[PDF PAGE {n}]\n{t}' for n, t in pages).lstrip(), encoding='utf-8')
        entries.append({'id': source['id'], 'title': source['title'], 'author': source['author'],
                        'version': source['version'], 'exams': source['exams'], 'pdf_sha256': source['sha256'],
                        'pdf_pages': len(reader.pages), 'body_pages': source['body_pages'],
                        'text_file': text_file.relative_to(ROOT).as_posix(), 'text_sha256': sha_file(text_file),
                        'words': len(text_file.read_text(encoding='utf-8').split())})
        print(f"{source['id']}: pages {first}-{last} of {len(reader.pages)}, {entries[-1]['words']} words")
    manifest = {'built_utc': datetime.now(timezone.utc).isoformat(), 'pypdf_version': pypdf.__version__,
                'cleaning': 'only the body_pages of sources.json; course_scripts.clean_page: running headers, '
                            'page numbers, table-of-contents lines and lines of <= 3 characters removed, '
                            'hyphenated line breaks joined; course_scripts.repair_split_words: words split by '
                            'the PDF text layer rejoined; [PDF PAGE n] marks the start of each page',
                'sources': entries}
    manifest_path().write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Manifest: {manifest_path().relative_to(ROOT)} (sha256 {sha_file(manifest_path())})')


# --------------------------------------------------------------------------- use in the harness

def load_manifest(expected_sha=None):
    """Manifest, after checking that it and every text file are unchanged (frozen with the harness)."""
    if expected_sha is not None and sha_file(manifest_path()) != expected_sha:
        raise ValueError(f'{manifest_path().relative_to(ROOT)} changed since the harness was recorded; '
                         'record a new harness version.')
    manifest = json.loads(manifest_path().read_text(encoding='utf-8'))
    for entry in manifest['sources']:
        if sha_file(ROOT / entry['text_file']) != entry['text_sha256']:
            raise ValueError(f"{entry['text_file']}: SHA-256 differs from the manifest.")
    return manifest


def source_for(manifest, exam):
    found = [s for s in manifest['sources'] if exam in s['exams']]
    if len(found) > 1:
        raise ValueError(f'{exam}: more than one course script in the manifest.')
    return found[0] if found else None


def script_block(exam, intro, manifest_sha=None):
    """(block, summary) for one exam. block: '<course_script>' with the introduction and the whole text,
    appended to the user message; '' when the exam has no script. summary: recorded in run.json."""
    source = source_for(load_manifest(manifest_sha), exam)
    if source is None:
        return '', {'source': None, 'note': '* No course script available: no block (request = baseline_v1).'}
    text = (ROOT / source['text_file']).read_text(encoding='utf-8')
    head = intro.replace('{{SOURCE}}', f"{source['author']}, {source['title']} ({source['version']})")
    block = f'\n\n<course_script>\n{head}\n\n{text}\n</course_script>'
    return block, {'source': source['id'], 'text_file': source['text_file'], 'text_sha256': source['text_sha256'],
                   'words': source['words'], 'block_sha256': hashlib.sha256(block.encode('utf-8')).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['build'])
    parser.parse_args()
    build()
