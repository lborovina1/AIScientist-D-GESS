# Final evaluation protocol

## Tasks and models

The benchmark uses three task types: German legal questions, network analysis
with a supplied paper excerpt and figures, and open-ended democracy essays.
Development contains 42 scored question parts across five datasets. Validation
contains four reserved exam questions and a separate full essay. Private profiles,
transcriptions, references and reviewed rubrics supply the actual material.

Seven solver deployments cover Apertus (8B and 70B), Gemma, Mistral, Qwen,
Nemotron and GLM. Exact API model IDs and image-input policy are defined in
`baseline_harness.py`. Rubrics were generated with Kimi-K2.7-Code; final grades
use Kimi-K3.1-Pro, which is not a solver. References and rubrics never enter
solver requests. The grader receives both; rubric criteria define the points.

## Harnesses and inputs

The ten configurations are baseline, four individual components, all components,
and four leave-one-out combinations. Improved prompting supplies task-specific
instructions. Multi-agent uses a coordinator and question workers. Self-check
critiques and, when necessary, revises a draft. Course context supplies the entire
cleaned course text rather than retrieving selected passages. It is unavailable
for the essays. Baseline answering is one call per exam; question workers belong
to multi-agent configurations. All grading is per question.

For network analysis, Mistral, Qwen and GLM received figure images; Apertus,
Nemotron and Gemma received prepared textual descriptions. All received the
paper excerpt as text. This is the experiment's input policy, not a general
claim about every deployment's vision capabilities. Modality differences and
context-window exclusions must be disclosed in comparisons. N/A is not zero.

## Output-validity review

The reported workflow accepts a real attempt at the supplied question. Asking
for already supplied questions, copying or rewriting them instead of answering,
empty content, repetition loops and unrelated text are unusable outputs.
Validity is reviewed before grading; a low-scoring substantive answer remains
valid and must not be regenerated simply to improve its score.

Affected answer sets were regenerated with unchanged model, prompt and settings.
The first request was checked against its original; later agent-stage requests
can naturally change when the generated plan or draft changes. Rejected outputs,
reasons and attempt counts are retained privately. At most four generations were
actually needed per affected answer set. This is separate from per-call transport
retries. Accepted answers are graded with the same fixed rubric and judge.

Reported scores are therefore conditional on obtaining a valid attempt. Attempt
counts, failures and token costs remain part of reliability reporting. The normal
runner detects some invalid outputs but does not automatically implement the
manual acceptance process described here. `--resume` fills missing answers; it
does not replace an existing unusable answer. Do not delete audit records.

## Scoring and interpretation

Structural checks validate criterion IDs, allowed score levels and totals.
Grades are percentages of rubric points, not classification accuracy. Dataset
means have equal weight. Cross-harness comparisons use models eligible for all
compared configurations; the baseline leaderboard can include all seven.
Bootstrap intervals resample criteria, not independently collected new exams.

Reference answers were also graded as a sanity check. This can expose rubrics
that demand more than their own examples. It does not establish agreement with
human grading. Strict rubric expectations, historical legal context, incomplete
references and unequal model inputs limit interpretation of absolute scores.

The all-harness held-out comparison was added after selected-harness results
were inspected. It is exploratory, not an untouched confirmatory experiment.
The public repository presents the final methods, not private run histories.
Exam material, accepted or rejected outputs, grades, figures and the report stay
outside the public repository.
