"""Freeze a local held-out experiment, then solve, grade and report without retuning."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def plan_path(name, root=ROOT):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', name):
        raise ValueError('Use a short experiment name containing lowercase letters, digits, _ or -.')
    return root / 'experiments/held_out' / name / 'plan.json'


def harness_config(version, root=ROOT):
    import run_harness
    return run_harness.load_harness(version)


def groups(plan):
    for harness, names in plan['jobs'].items():
        yield harness, [m for m in plan['models'] if m['name'] in names]


def inventory(exams, root=ROOT):
    files = set(root.glob('*.py'))
    for folder, pattern in [('prompts','*.txt'),('harnesses','*.json'),('rubric_versions','*.json'),('grading_toolkit','*.py')]:
        files.update((root/folder).rglob(pattern))
    files.add(root/'requirements.txt')
    files.update((root/'course_scripts').glob('*.json'))
    files.update((root/'course_scripts/text').glob('*.txt'))
    for exam in exams:
        workspace=root/'held_out'/exam
        files.update(p for p in workspace.rglob('*') if p.is_file()
                     and not set(p.relative_to(workspace).parts) & {'RawExams','evals','Prompts'})
    hashes={}
    for p in sorted(files):
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('Frozen inputs must be ordinary project files.')
        hashes[p.relative_to(root).as_posix()]=digest(p)
    return hashes


def freeze(name, exams, harnesses, models, root=ROOT):
    import baseline_harness as bh
    import grade_answers as ga
    path=plan_path(name,root)
    if path.exists() or (root/'runs/held_out'/name).exists():
        raise ValueError('Choose a new experiment name; existing plans cannot be replaced.')
    if len(set(exams))!=len(exams) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', e) for e in exams):
        raise ValueError('Use unique held-out workspace folder names.')
    chosen=[{'answer_id':i,'name':n,'model':m} for i,(n,m) in enumerate(bh.MODELS,1) if n in models]
    if len(chosen)!=len(set(models)):
        raise ValueError('Unknown solver model.')
    versions=set();rubrics={}
    for exam in exams:
        workspace=root/'held_out'/exam
        ga.load_exam(workspace)
        version,files=ga.rubric_version(workspace,'held_out')
        versions.add(version);rubrics[exam]=files
    if len(versions)!=1:
        raise ValueError('Use one rubric version for the complete held-out experiment.')
    for h in harnesses:
        harness_config(h,root)
    plan={'experiment':name,'created_utc':datetime.now(timezone.utc).isoformat(), 'split':'held_out',
          'exams':exams,'models':chosen,'jobs':{h:list(models) for h in harnesses},
          'rubric_version':versions.pop(),'rubric_files':rubrics,
          'grading':{'model':ga.GRADER_MODEL,'prompt':ga.prompt_version(),'settings':ga.GRADER_SETTINGS},
          'sha256':inventory(exams,root)}
    save_new(path,plan)
    with path.with_suffix('.sha256').open('x') as handle:
        handle.write(digest(path)+'\n')
    print(f'Frozen {path.relative_to(root)}. No API calls.')


def load_plan(path, root=ROOT):
    import baseline_harness as bh
    import grade_answers as ga
    path=path.resolve();plan=read(path)
    if path.is_symlink() or path!=plan_path(plan['experiment'],root).resolve() or digest(path)!=path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Experiment plan or seal changed.')
    for name,expected in plan['sha256'].items():
        p=root/name
        if p.is_symlink() or not p.is_file() or digest(p)!=expected:
            raise ValueError(f'Frozen input changed: {name}')
    if any(m['answer_id']<1 or m['answer_id']>len(bh.MODELS) or
           (m['name'],m['model'])!=bh.MODELS[m['answer_id']-1] for m in plan['models']):
        raise ValueError('Solver model list changed.')
    if plan['grading']!={'model':ga.GRADER_MODEL,'prompt':ga.prompt_version(),'settings':ga.GRADER_SETTINGS}:
        raise ValueError('The grader or grading settings changed.')
    return plan


def validate_job(plan, workspace, harness, models, root=ROOT):
    if (workspace.is_symlink() or workspace.name not in plan['exams']
            or workspace.resolve()!=(root/'held_out'/workspace.name).resolve()):
        raise ValueError('Only frozen held-out workspace inputs are allowed.')
    if not models or len(models)!=len(set(models)) or not set(models)<=set(plan['jobs'].get(harness,[])):
        raise ValueError('Unplanned model/harness combination.')


def completed_run(plan, harness, exam, models, root=ROOT):
    path=root/'runs/held_out'/plan['experiment']/harness/'run_index.json'
    matches=[r for r in read(path)['runs'] if r['exam']==exam and r['answer_run_id']==plan['experiment']] if path.exists() else []
    if len(matches)!=1:
        raise ValueError(f'Finish {harness}/{exam} solver jobs before grading.')
    run=matches[0]
    for model in models:
        answers=[a for a in run['answers'] if a['name']==model['name']]
        nas=[a for a in run.get('not_applicable',[]) if a['name']==model['name']]
        if len(answers)+len(nas)!=1:
            raise ValueError(f"Missing solver output: {harness}/{exam}/{model['name']}")
        item=(answers or nas)[0]
        if (item['model'],item['answer_id'])!=(model['model'],model['answer_id']):
            raise ValueError('Solver identity differs from the frozen plan.')
        if answers:
            artifact=root/item['answer_txt']
            record=read(artifact.with_name('run.json'))
            if artifact.is_symlink() or digest(artifact)!=item['answer_txt_sha256'] or record['status']!='complete':
                raise ValueError('Answer hash or status changed.')
        elif (read(root/item['run_json'])['status']!='not_applicable'
              or not harness_config(harness,root)['components']['retrieval']):
            raise ValueError('Invalid N/A record.')
    return run


def require_solvers_complete(plan, root=ROOT):
    for harness,models in groups(plan):
        for exam in plan['exams']:
            completed_run(plan,harness,exam,models,root)


def seal_solvers(plan, root=ROOT):
    require_solvers_complete(plan,root)
    files={p.relative_to(root).as_posix():digest(p) for p in (root/'runs/held_out'/plan['experiment']).rglob('*') if p.is_file()}
    target=root/'results/held_out'/plan['experiment']/'solver_seal.json'
    if target.exists():
        if read(target)!=files:
            raise ValueError('Solver records changed after grading began.')
    else:
        save_new(target,files)


def assert_solver_open(plan, root=ROOT):
    if (root/'results/held_out'/plan['experiment']/'solver_seal.json').exists():
        raise ValueError('Grading has begun; solver outputs are sealed.')


def launch(script,args,root=ROOT):
    subprocess.run([sys.executable,str(root/script),*map(str,args)],cwd=root,check=True)


def run_stage(plan,path,stage,workers,root=ROOT):
    if stage=='grade':seal_solvers(plan,root)
    failures=[]
    for harness,models in groups(plan):
        for exam in plan['exams']:
            workspace=root/'held_out'/exam
            args=['--held-out-plan',path,'--exam',workspace,'--harness',harness,'--workers',workers]
            if stage=='grade':
                run=completed_run(plan,harness,exam,models,root)
                ids=[a['answer_id'] for a in run['answers'] if a['name'] in {m['name'] for m in models}]
                if not ids:continue
                args+=['--answer-run-id',plan['experiment'],'--answers',*ids,'--resume']
                script='grade_answers.py'
            else:
                script='run_harness.py';args+=['--models',*[m['name'] for m in models]]
                if stage=='check':args+=['--check']
                elif (root/'runs/held_out'/plan['experiment']/harness/exam/plan['experiment']).exists():
                    args+=['--resume',plan['experiment']]
            try:launch(script,args,root)
            except subprocess.CalledProcessError:failures.append(f'{harness}/{exam}')
    if failures:raise ValueError('Rerun to complete failed jobs: '+', '.join(failures))


def report(plan,root=ROOT):
    import build_results_table as bt
    seal_solvers(plan,root)
    scores,criteria,versions=bt.build(root,False,plan['experiment'])
    expected={(h,e,m['name']) for h,models in groups(plan) for e in plan['exams'] for m in models}
    keys=[(r['harness_version'],r['exam'],r['model_name']) for r in scores]
    if len(keys)!=len(expected) or set(keys)!=expected or any(r['status'] not in ('graded','not_applicable') for r in scores):
        raise ValueError('Finish grading before reporting; missing grades are never zero.')
    out=root/'results/held_out'/plan['experiment']
    for name,rows in [('scores',scores),('criteria',criteria),('harness_versions',versions)]:
        bt.write_csv(out/'tables'/f'{name}.csv',rows)
    launch('plot_results.py',['--tables',out/'tables','--out',out/'figures'],root)


def main():
    import baseline_harness as bh
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['plan','check','solve','grade','report'])
    p.add_argument('--experiment',required=True)
    p.add_argument('--exam',nargs='+',help='Held-out workspace folder names (plan stage)')
    p.add_argument('--harness',nargs='+',help='Harness versions fixed before held-out calls')
    p.add_argument('--models',nargs='+',default=[n for n,_ in bh.MODELS])
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    if not 1<=args.workers<=8:p.error('--workers must be 1..8')
    if args.stage=='plan':
        if not args.exam or not args.harness:p.error('plan requires --exam and --harness')
        freeze(args.experiment,args.exam,args.harness,args.models);return
    path=plan_path(args.experiment);plan=load_plan(path)
    if args.stage=='report':report(plan)
    else:run_stage(plan,path,args.stage,args.workers)


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,subprocess.CalledProcessError) as error:raise SystemExit(str(error))
