"""Check working and staged publication files for private paths and credential literals."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
PRIVATE = {'data', 'workspaces', 'held_out', 'course_scripts', 'rubric_versions',
           'experiments', 'runs', 'results', 'reports', 'private', 'local', 'backups'}
BINARY = {'.pdf', '.png', '.jpg', '.jpeg', '.svg', '.docx', '.pptx', '.csv',
          '.tsv', '.jsonl', '.xml', '.zip', '.tar', '.gz', '.log', '.pyc'}


def unsafe_content(relative, data, symlink=False):
    """Return a boolean only: never print file contents or credential values."""
    path = Path(relative)
    if (symlink or set(part.casefold() for part in path.parts) & PRIVATE
            or path.suffix.casefold() in BINARY
            or (path.name.startswith('.env') and path.name != '.env.example')):
        return True
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        return True
    if re.search(r'\bsk-[A-Za-z0-9_-]{20,}\b|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----', text):
        return True
    if path.name == '.env.example':
        key = re.search(r'^SWISSAI_API_KEY=(.*)$', text, re.M)
        if not key or key.group(1).strip() != 'REPLACE_ME':
            return True
    return False


def check(paths):
    return [str(p.relative_to(ROOT)) for p in paths
            if unsafe_content(p.relative_to(ROOT), p.read_bytes(), p.is_symlink())]


def check_index():
    """Inspect the exact blobs Git would commit, even after a working file is edited or deleted."""
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=ROOT)
    problems = []
    for entry in entries.split(b'\0'):
        if not entry:
            continue
        info, name = entry.split(b'\t', 1)
        mode, oid, stage = info.split()
        name = name.decode('utf-8')
        if stage != b'0' or mode not in (b'100644', b'100755'):
            problems.append(name)
            continue
        blob = subprocess.check_output(['git', 'cat-file', 'blob', oid.decode('ascii')], cwd=ROOT)
        if unsafe_content(name, blob):
            problems.append(name)
    return problems


def main():
    if not (ROOT / '.git').exists():
        raise SystemExit('Run git init in this public folder first; this check inspects the Git publication set.')
    names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).decode().split('\0')
    paths = [ROOT / n for n in set(names) if n and (ROOT / n).is_file()]
    bad = check(paths) + check_index()
    if bad:
        raise SystemExit('Do not publish these paths:\n' + '\n'.join(sorted(set(bad))))
    print(f'Checked {len(paths)} working files and all staged blobs. No private data paths, generated artifacts or known credential patterns found.')


if __name__ == '__main__':
    main()
