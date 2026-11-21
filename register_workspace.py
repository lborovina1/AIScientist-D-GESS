"""Validate reviewed local workspaces and record their rubric hashes before grading."""
import argparse
import json
from pathlib import Path

import grade_answers as ga

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exam',type=Path,nargs='+',required=True)
    parser.add_argument('--version',default='rubric_v1')
    parser.add_argument('--split',choices=['development','held_out'],default='development')
    args=parser.parse_args()
    if not __import__('re').fullmatch(r'[a-z0-9][a-z0-9_-]*',args.version):
        parser.error('Use a short lowercase rubric version name.')
    section={}
    for workspace in args.exam:
        workspace=workspace.resolve()
        base=ROOT/('workspaces' if args.split=='development' else 'held_out')
        if workspace.parent!=base.resolve() or workspace.is_symlink():
            parser.error(f'Keep {args.split} workspaces directly in {base.name}/.')
        exam=ga.load_exam(workspace)
        if exam['config'].raw.get('approved_for_scoring') is not True:
            parser.error('Review the rubric and explicitly set approved_for_scoring to true first.')
        section[workspace.name]={name:ga.sha_bytes((workspace/name).read_bytes()) for name in ga.RUBRIC_FILES}
    record={'rubric_version':args.version,args.split:section}
    path=ROOT/'rubric_versions'/f'{args.version}.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old!=record:parser.error('Version already exists with different files; choose a new version name.')
        print(f'Already registered: {path.relative_to(ROOT)}');return
    ga.ec.write_new(path,ga.ec.json_bytes(record))
    print(f'Registered {len(section)} reviewed workspace(s): {path.relative_to(ROOT)}')


if __name__=='__main__':
    main()
