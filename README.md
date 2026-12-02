# AI Scientist: ETH D-GESS benchmark and harnesses

This repository documents the final workflow used for the D-GESS project report.
It contains reusable code and prompts, without private experiment artifacts or
historical study folders.

The project evaluates how language models answer questions in the humanities,
social sciences and law, and whether additional inference steps improve their
answers. It was developed for the ETH AI Scientist project in D-GESS.

The workflow starts with locally prepared exam questions and instructor reference
solutions. A model generates a draft rubric, a person reviews it, solver models
answer the questions, and a separate grading model assigns rubric points. The
scoring toolkit validates criterion IDs, allowed scores and point totals before
results are aggregated and plotted. These are model evaluations, not grades for
student submissions.

The four harness components are improved prompting, a coordinator with question
workers, self-check with revision, and full course-script context. They can be
run individually, together, or with one component removed. The context component
supplies the entire cleaned course text; it does not retrieve selected passages.
The baseline uses one answering call per model and exam. Question workers are
used by the multi-agent component. Grading uses one call per question.
The final protocol, including output-validity review and modality differences,
is described in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Setup

Requires Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Swiss AI API key to `.env`. Solver IDs are listed in
`baseline_harness.py`; the current grader is configured in `grade_answers.py`.
Model availability can change. Check the platform catalog before a live run.
Solutions and rubrics must only go to the approved Swiss AI service, never to
closed-model APIs.

## Running an experiment

Prepare private workspace files as described in [docs/WORKFLOW.md](docs/WORKFLOW.md).
No exam material, reference solutions, rubrics, model answers or results are
included in this repository.

```bash
# Check a locally prepared rubric-generation input without an API call.
python generate_rubric.py --exam data/local_exam/exam_profile.json --check

# Check a solver request before running it.
python run_harness.py --harness baseline_v1 --exam workspaces/local_exam --check

# Answer one exam with the selected harness and all configured solver models.
python run_harness.py --harness baseline_v1 --exam workspaces/local_exam

# Grade the saved answers; specify --answer-run-id if several runs exist.
python grade_answers.py --exam workspaces/local_exam --harness baseline_v1

# Build local tables and figures.
python build_results_table.py
python plot_results.py
```

The final grader is `RCP-AIaaS/moonshotai/Kimi-K3.1-Pro`, using the
`03_grading_system.txt` and `03_grading_user.txt` prompts. Final rubrics were
generated with `CSCS-Inference/moonshotai/Kimi-K2.7-Code`. Model availability
can change; the two model roles are deliberately separate.

All commands above operate on private, git-ignored folders. `--check` makes no
model calls. A held-out experiment has a separate freeze/solve/grade workflow so
that its inputs and configuration cannot be changed after inspecting scores.

For the report figures, arrange the accepted final tables under an ignored
local folder and run:

```bash
python plot_report_figures.py --tables-root results/final --out results/report_figures
```

The input layout is `results/final/development/tables/` and
`results/final/held_out/tables/`, each containing `scores.csv` and `criteria.csv`.
This is a publication layout for local tables, not a stored history of runs.
The script writes `harness_comparison` (every configuration on both splits) and
`model_baseline_vs_best` (each model's baseline and strongest-harness score) as
PDF and PNG, drawn at their printed width; `--copy-to <folder>` also copies the
PDFs, for example into the report's `figures/` folder.

## Layout

| Location | Purpose |
|---|---|
| `prompts/` | Reusable rubric, solver and grader prompts |
| `harnesses/` | Ten data-free harness configurations and prompt hashes |
| `templates/` | Empty local configuration templates |
| `baseline_harness.py`, `run_harness.py` | Solver requests and harness execution |
| `generate_rubric.py`, `register_workspace.py` | Draft rubrics and reviewed workspace registration |
| `grade_answers.py` | Current Swiss AI grader and strict output validation |
| `held_out_experiment.py` | Local frozen held-out experiment orchestration |
| `course_scripts.py` | PDF text extraction, cleaning and course-context loading |
| `build_results_table.py`, `plot_results.py`, `export_slide_charts.py` | Local tables and figures |
| `plot_report_figures.py` | Report figures: all harnesses on both splits, and baseline vs strongest harness per model |
| `grading_toolkit/` | Upstream validation code and configuration template |
| `tests/` | Offline tests using invented inputs and mocked model responses |

## Keeping data private

Exams, reference solutions, rubrics, course materials, API records and results
belong only in the ignored local directories. Keys belong only in `.env`.
Share private data through the project-approved channel, separately from this
public code repository. Do not copy the working repository's `.git` directory:
its history can contain files that were subsequently removed.

Before a public commit, run `python check_public_release.py` and inspect
`git diff --cached --stat`. The checker catches common mistakes, not every
possible secret or sensitive sentence. A leaked key must be revoked through the
provider if possible.

## Tests and upstream code

```bash
python -m unittest discover -s tests -v
```

Tests do not call the API. The validation module comes from the ETH
[command-line scoring toolkit](https://gitlab.ethz.ch/adevos/command_line_scoring/-/tree/openai-compatible-endpoints).
See [grading_toolkit/UPSTREAM.md](grading_toolkit/UPSTREAM.md) for provenance and
[LICENSE](LICENSE) for the MIT license covering original project code.

## License

Original project code is offered under the MIT License. The bundled
`grading_toolkit/` code and derived template retain their supplied
[AGPL-3.0 license](grading_toolkit/LICENSE); they are not relicensed as MIT.
This repository therefore contains more than one license and is not an
MIT-only distribution. See the toolkit attribution before redistributing it.
