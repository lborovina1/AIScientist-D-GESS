# Local data and experiment workflow

## 1. Prepare inputs

Keep source PDFs, transcriptions and draft workspaces in `data/`. Start with
`templates/exam_profile.example.json`; copy it into a local exam folder and fill
in the actual metadata. Use a different folder for each exam.

Each profile needs `exam_id`, `exam_title`, `exam_language`, `exam_type`,
`total_points` and `questions`. Supported types are `law`, `essay` and `analysis`.
Each question entry has `problem_id`, `part_id`, `question_text` and `max_points`.
IDs must be unique and question maxima must sum to `total_points`. The normalized
question text in the profile must also appear in `Inputs/questions.txt`.

The local layout is:

```text
data/local_exam/
  exam_profile.json
  Inputs/
    questions.txt
    reference_solution.txt
    supporting_material.txt       # optional material students were given
    images/                      # optional figures
```

For supporting text, set `supporting_text` to `supporting_material.txt`. Image
entries have `path` (`images/<name>.png` or `.jpg`), `description`, and optional
`solver_input` (false if the image merely repeats transcribed text). Text-only
models receive supporting text and figure descriptions rather than image bytes.
Descriptions must be prepared without using reference solutions or rubric hints.

## 2. Generate and review a rubric

```bash
python generate_rubric.py --exam data/local_exam/exam_profile.json --check
python generate_rubric.py --exam data/local_exam/exam_profile.json \
  --generate --output-dir workspaces/local_exam
```

The draft includes `rubric.json`, `rubric_manifest.json`, `exam_config.json`, the
profile, inputs and a rubric PDF for review. The PDF includes reference material
and is private too. Review factual correctness, accepted alternatives, criterion
independence and totals. Then explicitly set `approved_for_scoring` to true in
`exam_config.json` and register the reviewed files:

```bash
python register_workspace.py --exam workspaces/local_exam --version rubric_v1
```

Register all development workspaces together when they share a version. A changed
rubric needs a new version name. Keep every generated rubric and version record
local. `--batch-size N` is available for rubric generation when one request is too
large; the normal path remains a single request.

## 3. Answer and grade

`run_harness.py` reads questions, public profile fields and permitted supporting
material. It does not load reference answers or rubrics into solver requests.
The grader receives the question, answer, reference solution and rubric; points
are assigned per criterion. Invalid or incomplete grades remain missing, not zero.

Use `--models` to select solver names, `--resume RUN_ID` to resume a solver run,
and `--resume` on the grading command to fill missing grades. Keep model IDs,
prompts and rubric versions fixed for comparisons. The public code contains no
historical Kimi 2.7 grading records or migration scripts.

For course context, put PDFs in `course_scripts/pdf/` and create a private
`course_scripts/sources.json` based on the empty template. Each source has `id`,
`file` (relative PDF path), `sha256`, `body_pages` (inclusive, one-based), `title`,
`author`, `version` and `exams` (workspace folder names). Run:

```bash
python course_scripts.py build
```

Review the extracted text. Cleaning is heuristic, not an LLM or OCR pass. For
context harnesses, set `retrieval.manifest_sha256` in the relevant harness JSON
to the SHA-256 of the local manifest before freezing an experiment. Leaving it
null validates source-text hashes without pinning the manifest itself. Record
local corpus settings only in the ignored files, not in the public repository.

## 4. Hold out data before tuning

Keep held-out questions, solutions and rubrics in separate `held_out/<exam>/`
workspaces. Do not reuse development questions as held-out questions. Use the
same workspace layout and `exam_type`, set `split` to `held_out`, review the
rubrics and register them:

```bash
python register_workspace.py --exam held_out/local_validation --split held_out \
  --version held_out_rubric_v1
python held_out_experiment.py plan --experiment validation_v1 \
  --exam local_validation --harness baseline_v1 full_harness_v1
python held_out_experiment.py check --experiment validation_v1
python held_out_experiment.py solve --experiment validation_v1
python held_out_experiment.py grade --experiment validation_v1
python held_out_experiment.py report --experiment validation_v1
```

Choose harnesses before looking at held-out scores. Planning records hashes;
grading seals solver outputs. Resume the same commands after failures. N/A cases
from context-window limits remain excluded rather than receiving zero. The
report uses the current plotting code and writes only to ignored `results/`.

## 5. Interpret the figures

Scores are percentages of rubric points, with exams weighted equally. Bootstrap
intervals resample rubric criteria; they do not measure variation across repeated
model calls or prove grading accuracy. Review a sample of grades manually and
report differences in image access, missing course material and context limits.
