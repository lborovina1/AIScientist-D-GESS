"""Build tidy result tables from saved grading outputs (no API calls).

Reads results/<harness>/<exam>/<answer_run_id>/<grader_tag>/ (settings.json,
metadata/, evals/), the run registries runs/**/run_index.json, harnesses/*.json
and each workspace's rubric, re-validates every grade with the toolkit's
exam_common, and writes (overwriting, since they are derived) to results/tables/:

  scores.csv            one row per expected answer x grading folder (status
                        graded / invalid_output / failed_request / incomplete /
                        missing / not_applicable; missing grades are never filled
                        in as zero), with solver and grader time and tokens and a
                        note (asterisk) for models that cannot receive the course
                        script and for exams without one
  criteria.csv          one row per graded answer x rubric criterion (long format)
  harness_versions.csv  one row per harness version: label, component switches,
                        settings, number of graded answers

Grading folders with a --label suffix (e.g. pilot) are skipped unless
--include-labelled is given.
"""
import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value):
    """Decimal -> int or float without binary rounding noise in the CSV."""
    return int(value) if value == value.to_integral_value() else float(value)


def load_runs(root, runs_root=None):
    """(harness_version, exam, answer_run_id) -> run entry, from every run_index.json under runs/."""
    runs = {}
    for index in sorted((runs_root or root / 'runs').rglob('run_index.json')):
        for run in read_json(index)['runs']:
            key = (run['harness_version'], run['exam'], run['answer_run_id'])
            if key in runs:
                raise ValueError(f'Answer run {key} is listed twice in the run registries.')
            runs[key] = run
    return runs


def load_harnesses(root):
    harnesses = {p.stem: read_json(p) for p in sorted((root / 'harnesses').glob('*.json'))}
    switches = sorted({k for h in harnesses.values() for k in h.get('components', {})})
    return harnesses, switches


def solver_record(root, answer):
    """Time and tokens of the solver call that produced the answer (run.json next to answer.txt)."""
    path = root / Path(answer['answer_txt']).parent / 'run.json'
    run = read_json(path) if path.exists() else {}
    usage = run.get('usage') or {}
    totals = run.get('totals') or {}  # harness runs: summed over all calls of the answer
    return {'solver_seconds': run.get('elapsed_seconds', ''), 'solver_started_utc': run.get('created_utc', ''),
            'solver_requests': totals.get('calls', 1 if run else ''),
            'solver_failed_attempts': totals.get('failed_attempts', 0 if run else ''),
            'solver_wall_seconds': totals.get('wall_seconds', run.get('elapsed_seconds', '')),
            'solver_prompt_tokens': usage.get('prompt_tokens', ''),
            'solver_completion_tokens': usage.get('completion_tokens', answer.get('completion_tokens', '')),
            'solver_reasoning_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', '')}


def grader_label(settings):
    """Text after '<grader>_<prompt>_<rubric>' in the folder's grader tag (e.g. 'pilot')."""
    marker = '_' + settings['rubric_version']
    tag = settings['grader_tag']
    return tag[tag.index(marker) + len(marker):].lstrip('_') if marker in tag else ''


def build(root, include_labelled, held_out_experiment=None, *, runs_root=None, results_root=None):
    sys.path.insert(0, str(root / 'grading_toolkit'))
    import exam_common as ec

    runs_root = runs_root or (root / 'runs/held_out' / held_out_experiment if held_out_experiment else root / 'runs')
    results_root = results_root or (root / 'results/held_out' / held_out_experiment if held_out_experiment else root / 'results')
    runs = load_runs(root, runs_root)
    harnesses, switches = load_harnesses(root)
    scores, criteria = [], []
    for settings_path in sorted(results_root.glob('*/*/*/*/settings.json')):
        folder = settings_path.parent
        if folder.parts[-4] == 'reference_check':
            continue
        settings = read_json(settings_path)
        label = grader_label(settings)
        if label and not include_labelled:
            continue
        harness_version, exam = settings['harness_version'], settings['exam']
        run = runs.get((harness_version, exam, settings['answer_run_id']))
        if run is None:
            raise ValueError(f'{folder}: answer run not found in any run_index.json.')
        harness = harnesses.get(harness_version)
        if harness is None:
            raise ValueError(f'{folder}: harnesses/{harness_version}.json is missing.')
        workspace = root / ('held_out' if held_out_experiment else 'workspaces') / exam
        config = ec.load_config(workspace / 'exam_config.json')
        rubric_items = {i['rubric_item']: i for i in read_json(workspace / 'rubric.json')['items']}
        maximum = config.total
        no_script = (exam in ((harness.get('retrieval') or {}).get('exams_without_script') or {})
                     or bool(held_out_experiment and exam == 'eu_legitimacy_essay'))
        entries = [(answer, None) for answer in run['answers']]
        for item in run.get('not_applicable', []):  # retrieval: context window too small (no answer)
            record = read_json(root / item['run_json'])
            entries.append(({'answer_id': item['answer_id'], 'name': item['name'], 'model': item['model'],
                              'input_condition': record.get('input_condition', ''), 'max_tokens': record.get('max_tokens'),
                              'input_layout': record.get('input_layout', ''),
                              'answer_txt': Path(item['run_json']).with_name('answer.txt').as_posix()}, item['note']))
        for answer, not_applicable in entries:
            stem = f"Exam{answer['answer_id']:03d}"
            meta_path, eval_path = folder / 'metadata' / f'{stem}.json', folder / 'evals' / f'{stem}.json'
            meta = read_json(meta_path) if meta_path.exists() else {}
            if label and not meta_path.exists() and not not_applicable:
                continue  # labelled (pilot) folders graded only a few answers on purpose
            if not_applicable:
                grade, status = None, 'not_applicable'
            elif eval_path.exists():
                grade = ec.validate_result(read_json(eval_path), config)  # re-validated, never trusted blindly
                status = 'graded'
            else:
                grade = None
                failed = any((folder / 'failures').glob(f'{stem}.*')) or any((folder / 'failures' / stem).glob('*'))
                partial = any((folder / 'questions' / stem).glob('*.json'))
                status = meta.get('status') or ('failed_request' if failed else 'incomplete' if partial else 'missing')
            usage = (meta.get('response') or {}).get('usage') or {}  # p3v1: one request per answer
            totals = meta.get('totals') or {}                          # p3v2: summed over the question requests
            solver = solver_record(root, answer)
            row = {
                'exam': exam, 'split': 'held_out' if held_out_experiment else 'development',
                'harness_version': harness_version, 'harness_label': harness.get('label', harness_version),
                **{f'component_{s}': harness.get('components', {}).get(s, False) for s in switches},
                'solver_max_tokens': answer.get('max_tokens'),
                'input_layout': answer.get('input_layout', '').replace(' (inferred from request)', ''),
                'answer_run_id': run['answer_run_id'], 'run_label': run['run_label'],
                'answer_id': answer['answer_id'], 'answer_stem': stem,
                'model_name': answer['name'], 'model': answer['model'],
                'input_condition': answer['input_condition'],
                'grader_tag': settings['grader_tag'], 'grader_label': label,
                'grader_model': settings['grader_model'], 'prompt_version': settings['prompt_version'],
                'rubric_version': settings['rubric_version'],
                'status': status, 'points': '', 'max_points': number(maximum), 'percent': '', 'eth_grade': '',
                'answer_word_count': meta.get('answer_word_count', ''),
                'grading_unit': meta.get('grading_unit', 'answer' if meta else ''),
                'grader_requests': totals.get('requests', 1 if usage else ''),
                'grader_failed_attempts': totals.get('failed_attempts', 0 if usage else ''),
                'grader_seconds': totals.get('grader_seconds', (meta.get('response') or {}).get('elapsed_seconds', '')),
                'grader_wall_seconds': totals.get('wall_seconds', (meta.get('response') or {}).get('elapsed_seconds', '')),
                'grader_prompt_tokens': totals.get('prompt_tokens', usage.get('prompt_tokens', '')),
                'grader_cached_tokens': totals.get('cached_tokens',
                                                   (usage.get('prompt_tokens_details') or {}).get('cached_tokens', '')),
                'grader_completion_tokens': totals.get('completion_tokens', usage.get('completion_tokens', '')),
                'grader_reasoning_tokens': totals.get('reasoning_tokens',
                                                      (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', '')),
                # Records written before streaming was added (2026-10-29) have no transport field.
                'grader_transport': ('stream' if totals else (meta.get('response') or {}).get('transport', 'single_response')
                                     if meta else ''),
                **solver,
                'human_review': '', 'human_review_reason': '',
                'name_corrections': len(meta.get('name_corrections', [])),
                'deviations': ' | '.join(answer.get('deviations', [])),
                'graded_utc': meta.get('graded_utc', ''), 'git_commit': (meta.get('git') or {}).get('commit', ''),
                'results_folder': folder.relative_to(root).as_posix(),
                'note': not_applicable or ('* No course script available (request = baseline_v1).'
                                           if no_script and harness.get('components', {}).get('retrieval') else ''),
            }
            if grade is not None:
                points = ec.exact_sum(ec.number(g['awarded_points'], 'points') for g in grade['grades'])
                fraction = points / maximum
                row.update(points=number(points), percent=round(float(100 * fraction), 4),
                           eth_grade=round(float(1 + 5 * fraction), 4),
                           human_review=grade['human_review_recommended'],
                           human_review_reason=grade['human_review_reason'])
                keys = {k: row[k] for k in ('exam', 'harness_version', 'answer_run_id', 'run_label', 'answer_id',
                                            'model_name', 'input_condition', 'grader_tag', 'rubric_version')}
                for g in grade['grades']:
                    item = rubric_items[g['rubric_item']]
                    criteria.append({**keys, 'rubric_item': g['rubric_item'], 'rubric_name': g['rubric_name'],
                                     'problem_id': item['problem_id'], 'part_id': item['part_id'],
                                     'difficulty_level': item['difficulty_level'],
                                     'course_specific': item['course_specific'],
                                     'max_points': g['max_points'], 'awarded_points': g['awarded_points']})
            scores.append(row)
    versions = []
    for name, h in harnesses.items():
        versions.append({'harness_version': name, 'label': h.get('label', name),
                         **{f'component_{s}': h.get('components', {}).get(s, False) for s in switches},
                         'solver_max_tokens': (h.get('settings') or {}).get('max_tokens', ''),
                         'input_layout': (h.get('user_message') or {}).get('layout', ''),
                         'description': h.get('description', ''),
                         'graded_answers': sum(r['harness_version'] == name and r['status'] == 'graded' for r in scores)})
    return scores, criteria, versions


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ['empty']
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=ROOT, help='Project root (default: this folder)')
    parser.add_argument('--out', type=Path, help='Output folder (default: <root>/results/tables)')
    parser.add_argument('--include-labelled', action='store_true', help='Also include pilot or other labelled folders')
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / 'results/tables').resolve()
    scores, criteria, versions = build(root, args.include_labelled)
    write_csv(out / 'scores.csv', scores)
    write_csv(out / 'criteria.csv', criteria)
    write_csv(out / 'harness_versions.csv', versions)
    graded = sum(r['status'] == 'graded' for r in scores)
    na = sum(r['status'] == 'not_applicable' for r in scores)
    print(f'{len(scores)} answer rows ({graded} graded, {na} not applicable*, {len(scores) - graded - na} not graded), '
          f'{len(criteria)} criterion rows, {len(versions)} harness versions -> {out}')
    for row in scores:
        if row['status'] not in ('graded', 'not_applicable'):
            print(f"  not graded: {row['exam']} {row['answer_stem']} ({row['status']}) in {row['results_folder']}")


if __name__ == '__main__':
    main()
