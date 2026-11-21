"""Draw the result figures from results/tables/ (run build_results_table.py first).

Per harness version H (all versions found in scores.csv):
  fig1_leaderboard_<H>   mean score over exams per model (equal weight per exam),
                         95% bootstrap interval, one gray dot per exam
  fig2_heatmap_<H>       percentage per model and exam; diamond = network-analysis
                         answer produced with the figures as images
and for every H other than the baseline:
  fig3_lift_<H>_vs_<baseline>   baseline vs H per model (percentage points) plus
                                the mean change over the models below the plot
and once:
  fig4_overview_vs_<baseline>   the single-component harnesses: lift per model, mean
                                lift with paired interval, solver tokens per answer
  fig5_ablation                 two-way ablation, score gained by adding each component to
                                the baseline (left) and by removing it from all four (right)
  fig6_harness_summary          every harness: mean score over the models that can run
                                all of them, with interval, and solver cost per answer
  fig7_exam_lift_heatmap        mean lift over the baseline per harness and exam
  fig8_score_vs_cost            mean score against solver input / output tokens per answer
  fig9_score_vs_length          score against answer length (answers and harness means)
  fig10_model_harness_heatmap   mean score per model and harness, best harness framed
  fig11_exam_bars               score per exam: baseline, all four components and the best
                                harness (bars with interval), plus the mean over exams
  fig12_points_breakdown        where the rubric points go per model: earned, lost on
                                partly credited criteria, lost on criteria with zero points
  fig13_score_by_difficulty     mean score per harness on basic / intermediate / advanced
                                criteria (difficulty as labelled in the rubric)
Files: <out>/png/<name>.png and <out>/pdf/<name>.pdf.

Markers: "*" points to the footnote on the 95% intervals. A model that cannot
receive the whole course script (retrieval; context window too small) has no
answer for that harness: it is shown as "no answer" (explained in the plot, or
marked "**" and explained in the footnote) and left out of that harness's
lifts and means. The essay has no course script (its label carries "***" where
it is shown). The markers keep the same meaning in every figure.

Intervals: bootstrap over rubric criteria within each exam (2,000 resamples);
with one run per configuration they reflect item sampling only, not solver or
grader randomness. The resampled criteria of each (model, exam) are drawn once
from a seed derived from SEED, the model and the exam, and reused by every
harness and every figure: comparisons are paired, and an interval does not
depend on which other figures are drawn or in which order.
Each figure is saved as PNG and PDF.
"""
import argparse
import csv
import textwrap
import zlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODEL_NAMES = {
    'apertus_8b': 'Apertus 8B', 'apertus_70b': 'Apertus 70B', 'gemma': 'Gemma-4 31B',
    'mistral': 'Mistral Small 3.2 24B', 'qwen': 'Qwen3.6 35B-A3B', 'nemotron': 'Nemotron-3 Super 120B',
    'glm_flash': 'GLM-5.3 Flash',
}
EXAM_NAMES = {
    'building_planning_law_2008': 'Building law', 'environmental_law_2009': 'Environmental law',
    'fundamental_rights_law_2008': 'Fundamental rights', 'network_analysis_2025': 'Network analysis',
    'cosmopolitan_democracy_essay': 'Essay (democracy)',
    'eu_legitimacy_essay': 'Essay (EU legitimacy)',
}
HARNESS_NAMES = {
    'held_out_selected_v1': 'Development-selected harness (per model)',
    'baseline_v1': 'Baseline', 'improved_prompt_v1': 'Improved prompt', 'multi_agent_v1': 'Multi-agent',
    'self_check_v1': 'Self-check', 'retrieval_v1': 'Whole course script', 'full_harness_v1': 'All four components',
    'full_minus_improved_prompt_v1': 'All except improved prompt', 'full_minus_multi_agent_v1': 'All except multi-agent',
    'full_minus_self_check_v1': 'All except self-check', 'full_minus_retrieval_v1': 'All except course script',
}
INK, MUTED, GRID = '#0b0b0b', '#898781', '#e1e0d9'
BASE_GRAY, ACCENT, ACCENT_DARK, HIGHLIGHT = '#888780', '#2a78d6', '#185FA5', '#BA7517'
ORANGE, ORANGE_LIGHT = '#c2410c', '#f2b48a'
N_BOOT, SEED = 2000, 20261029


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hname(harness):
    """Readable harness name for titles, legends and axes (the version id stays in the footnotes)."""
    return HARNESS_NAMES.get(harness, harness)


def header(ax, title, subtitle='', handles=None, ncol=None, base=0):
    """Stack above the axes, bottom to top: legend, subtitle (one short sentence on what is shown), title.
    Offsets are in points, so nothing overlaps; `base` leaves room for top tick labels or panel titles.
    All three are centred over the plotted content when the figure is saved (see place_header)."""
    fig = ax.figure
    items = []
    y = base + 6
    if handles:
        ncol = ncol or len(handles)
        anchor = offset_copy(ax.transAxes, fig=fig, y=y, units='points')
        legend = ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1), bbox_transform=anchor,
                           ncol=ncol, fontsize=8.5, frameon=False, handletextpad=0.4, columnspacing=1.6,
                           borderaxespad=0)
        items.append((legend, anchor))
        y += 16 * -(-len(handles) // ncol) + 6
    if subtitle:
        text = textwrap.fill(subtitle, max(50, int(fig.get_figwidth() * 72 * 0.8 / (9 * 0.5))))
        items.append((ax.annotate(text, (0.5, 1), xycoords='axes fraction', xytext=(0, y),
                                  textcoords='offset points', ha='center', va='bottom', multialignment='center',
                                  fontsize=9, color=MUTED, linespacing=1.35, annotation_clip=False), None))
        y += (text.count('\n') + 1) * 9 * 1.35 + 6
    items.append((ax.annotate(title, (0.5, 1), xycoords='axes fraction', xytext=(0, y),
                              textcoords='offset points', ha='center', va='bottom', fontsize=12.5, color=INK,
                              fontweight='bold', annotation_clip=False), None))
    for artist, _ in items:
        artist.set_in_layout(False)  # not part of the content that the header is centred on
    fig._header, fig._header_ax = items, ax


def place_header(fig):
    """Centre the header over the plotted content (axes with their tick labels, axis labels and panel titles)
    and put the footnote below it, left-aligned with the content. Positions are in the header axes' own
    coordinates, which move with the content when the saved image is cropped."""
    items, foot = getattr(fig, '_header', []), getattr(fig, '_footnote', None)
    ax = getattr(fig, '_header_ax', None) or (fig.axes[0] if fig.axes else None)
    if ax is None or (not items and not foot and not getattr(fig, '_below', None)):
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(renderer) for a in fig.axes if a.get_visible()]
    frame = ax.get_window_extent(renderer)
    to_x = lambda px: (px - frame.x0) / frame.width
    middle = to_x((min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2)
    for artist, anchor in items:
        if anchor is None:
            artist.xy = (middle, 1)
        else:
            artist.set_bbox_to_anchor((middle, 1), transform=anchor)
        artist.set_in_layout(True)  # included again when the saved image is cropped
    bottom = (min(b.y0 for b in boxes) - frame.y0) / frame.height
    offset = -10
    below_text = getattr(fig, '_below', None)
    if below_text:  # one centred line right below the content (e.g. the mean change in fig3)
        ax.annotate(below_text, (middle, bottom), xycoords='axes fraction', xytext=(0, offset),
                    textcoords='offset points', ha='center', va='top', fontsize=9.5, color=INK, fontweight='bold',
                    annotation_clip=False)
        offset -= 9.5 * 1.3 + 10
    if foot:  # wrapped to the content width, so it never makes the image wider than the plots
        width = (max(b.x1 for b in boxes) - min(b.x0 for b in boxes)) / fig.dpi * 72
        text = '\n'.join(textwrap.fill(line, max(60, int(width / (7.5 * 0.58))), break_on_hyphens=False) for line in foot.split('\n'))
        ax.annotate(text, (to_x(min(b.x0 for b in boxes)), bottom), xycoords='axes fraction', xytext=(0, offset),
                    textcoords='offset points', ha='left', va='top', fontsize=7.5, color=MUTED, linespacing=1.4,
                    annotation_clip=False)


def footnote(fig, *lines):
    """Footnote lines (empty ones dropped), drawn by place_header below the content."""
    fig._footnote = '\n'.join(line for line in lines if line) or None


def below(fig, text):
    fig._below = text  # drawn by place_header, centred right below the content


def save(fig, out, stem):
    """Save as out/png/<stem>.png and out/pdf/<stem>.pdf."""
    place_header(fig)
    for ext in ('png', 'pdf'):
        (out / ext).mkdir(parents=True, exist_ok=True)
        fig.savefig(out / ext / f'{stem}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return stem


class Data:
    """Graded answers of one grader tag: per (harness, model, exam) the criterion
    vectors (awarded, maximum), averaged over runs if several exist."""

    def __init__(self, scores, criteria, grader_tag):
        self.scores = [r for r in scores if r['grader_tag'] == grader_tag and r['status'] == 'graded']
        cells = defaultdict(lambda: defaultdict(list))  # (h, model, exam) -> run -> rows
        for r in criteria:
            if r['grader_tag'] == grader_tag:
                cells[(r['harness_version'], r['model_name'], r['exam'])][r['answer_run_id']].append(r)
        self.cells, self.difficulty = {}, {}
        self.max_runs = max((len(by_run) for by_run in cells.values()), default=0)
        for key, by_run in cells.items():
            runs = [sorted(rows, key=lambda x: x['rubric_item']) for rows in by_run.values()]
            awarded = np.mean([[float(x['awarded_points']) for x in rows] for rows in runs], axis=0)
            maximum = np.array([float(x['max_points']) for x in runs[0]])
            self.cells[key] = (awarded, maximum)
            self.difficulty[key[2]] = np.array([x.get('difficulty_level') or '' for x in runs[0]])
        self.harnesses = sorted({k[0] for k in self.cells})
        self.exams = [e for e in EXAM_NAMES if any(k[2] == e for k in self.cells)] + \
            sorted({k[2] for k in self.cells} - set(EXAM_NAMES))
        self.image_cells = {(r['harness_version'], r['model_name'], r['exam']) for r in self.scores
                            if 'images' in r['input_condition']}
        self._resamples = {}
        mine =[r for r in scores if r['grader_tag'] == grader_tag]
        self.na = {(r['harness_version'], r['model_name'], r['exam']) for r in mine if r['status'] == 'not_applicable'}
        self.no_script = {(r['harness_version'], r['exam']) for r in mine
                          if (r.get('note') or '').startswith('* No course script')}
        self.components = {r['harness_version']: frozenset(k[len('component_'):] for k, v in r.items()
                                                           if k.startswith('component_') and v == 'True') for r in mine}

    def applicable(self, harness, model):
        """False if the model cannot receive the course script for some exam of this harness."""
        return not any(k[0] == harness and k[1] == model for k in self.na)

    def not_applicable_models(self, harnesses):
        return sorted({k[1] for k in self.na if k[0] in harnesses})

    def models(self, harness):
        return sorted({k[1] for k in self.cells if k[0] == harness})

    def percent(self, harness, model, exam):
        cell = self.cells.get((harness, model, exam))
        return None if cell is None else 100 * cell[0].sum() / cell[1].sum()

    def resample(self, model, exam, n):
        """The N_BOOT resampled criterion indices of one (model, exam): drawn once from a seed derived from SEED,
        the model and the exam, then reused by every harness and figure (paired, independent of figure order)."""
        key = (model, exam, n)
        if key not in self._resamples:
            rng = np.random.default_rng([SEED, zlib.crc32(f'{model}|{exam}'.encode())])
            self._resamples[key] = rng.integers(0, n, size=(N_BOOT, n))
        return self._resamples[key]

    def boot_means(self, harness, model, exams):
        """Bootstrap distribution of the mean exam percentage (same resampled criteria for every harness)."""
        per_exam = []
        for e in exams:
            awarded, maximum = self.cells[(harness, model, e)]
            idx = self.resample(model, e, len(awarded))
            per_exam.append(100 * awarded[idx].sum(1) / maximum[idx].sum(1))
        return np.mean(per_exam, axis=0)


def paired(data, new, ref, models):
    """Paired lift new - ref per model (mean over the exams both have), and the mean over models with a
    95% paired bootstrap interval (same resampled criteria for both). Models not applicable are left out."""
    per_model, boots = {}, []
    for model in models:
        if not (data.applicable(new, model) and data.applicable(ref, model)):
            continue
        exams = [e for e in data.exams if (new, model, e) in data.cells and (ref, model, e) in data.cells]
        if not exams:
            continue
        ref_boot = data.boot_means(ref, model, exams)
        new_boot = data.boot_means(new, model, exams)  # paired: same resampled criteria
        per_model[model] = float(np.mean([data.percent(new, model, e) - data.percent(ref, model, e) for e in exams]))
        boots.append(new_boot - ref_boot)
    if not per_model:
        return per_model, None, None, None
    low, high = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
    return per_model, float(np.mean(list(per_model.values()))), float(low), float(high)


INTERVAL_NOTE = ('* The 95% intervals come from a bootstrap over the rubric criteria of each exam. They show how much '
                 'a result depends on which criteria the rubric contains, not how much it varies between repeated runs.')


def script_note(data, harnesses, how):
    """Footnote for models that cannot receive the course script. how='marked': their cells carry '**';
    otherwise the end of the sentence, e.g. 'is left out of the means'. Empty if no such model."""
    models = data.not_applicable_models(harnesses)
    if not models:
        return ''
    names = ' and '.join(MODEL_NAMES.get(m, m) for m in models)
    pronoun = 'it' if len(models) == 1 else 'they'
    if how == 'marked':
        return (f'** {names} cannot read the whole course script (context window too small), so {pronoun} '
                + ('has' if len(models) == 1 else 'have') + ' no answer.')
    return f'{names} cannot read the whole course script (context window too small), so {pronoun} {how}.'


def essay_note(data, harnesses):
    """Footnote for the essay label marked '***' (no course script exists for it)."""
    if any((h, e) in data.no_script for h in harnesses for e in data.exams):
        return '*** The essay has no course script, so no script is provided for this exam.'
    return ''


def exam_count(data):
    """Number of exams in words for subtitles ('five'), digits above ten."""
    words = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
    n = len(data.exams)
    return words[n] if n < len(words) else str(n)


def pp(value):
    """Signed percentage points with a true minus sign; two decimals when one would print as 0.0."""
    text = f'{value:+.2f}' if value != 0 and round(value, 1) == 0 else f'{value:+.1f}'
    return text.replace('-', '−')


def tokens(n):
    """Token counts as 2k, 32k, 1.3M."""
    return f'{n / 1e6:.1f}'.removesuffix('.0') + 'M' if n >= 1e6 else f'{n / 1e3:.0f}k' if n >= 1e3 else f'{n:.0f}'


def calls(n):
    """Mean model calls per answer: '1 call', '9.4 calls'."""
    return '1 call' if round(n, 1) == 1 else f'{n:.1f} calls' if n % 1 else f'{n:.0f} calls'


def order_models(data, baseline):
    """Fixed model order for all figures: by baseline mean score, best first."""
    def mean(model):
        values = [data.percent(baseline, model, e) for e in data.exams]
        values = [v for v in values if v is not None]
        return np.mean(values) if values else -1
    models = sorted({k[1] for k in data.cells}, key=lambda m: (-mean(m), m))
    return models


def fig_leaderboard(data, harness, models, note, out):
    rows = [m for m in models if m in data.models(harness)]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.3))
    style(ax)
    for y, model in enumerate(rows):
        if not data.applicable(harness, model):
            ax.text(1, y, 'no answer: cannot read the course script (context window too small)', va='center',
                    fontsize=8.5, color=MUTED)
            continue
        exams = [e for e in data.exams if (harness, model, e) in data.cells]
        values = [data.percent(harness, model, e) for e in exams]
        ax.scatter(values, [y] * len(values), s=16, color=BASE_GRAY, alpha=0.75, zorder=2, linewidths=0,
                   clip_on=False)
        low, high = np.percentile(data.boot_means(harness, model, exams), [2.5, 97.5])
        mean = float(np.mean(values))
        ax.plot([low, high], [y, y], color=ACCENT_DARK, linewidth=2, solid_capstyle='round', zorder=3)
        ax.scatter([mean], [y], s=70, color=ACCENT, edgecolors='white', linewidths=1.5, zorder=4)
        label = f'{mean:.1f}%' + ('' if len(exams) == len(data.exams) else f'  ({len(exams)}/{len(data.exams)} exams)')
        ax.text(105, y, label, va='center', fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [MODEL_NAMES.get(m, m) for m in rows], fontsize=9.5, color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 103)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel('Score (% of rubric points)', fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], marker='o', color=ACCENT, markeredgecolor='white', linestyle='-', markersize=8,
                          label='mean over the exams, 95% interval*'),
               plt.Line2D([], [], marker='o', color=BASE_GRAY, linestyle='', markersize=5, label='one exam')]
    header(ax, f'Mean exam score per model — {hname(harness)}',
           f'Share of the rubric points earned, averaged over the {exam_count(data)} exams', handles)
    footnote(fig, note, INTERVAL_NOTE)
    return save(fig, out, f'fig1_leaderboard_{harness}')


def fig_heatmap(data, harness, models, note, out):
    rows = [m for m in models if m in data.models(harness)]
    grid = np.full((len(rows), len(data.exams)), np.nan)
    for i, model in enumerate(rows):
        for j, exam in enumerate(data.exams):
            value = data.percent(harness, model, exam)
            if value is not None:
                grid[i, j] = value
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.4))
    cmap = matplotlib.colormaps['Blues'].copy()
    cmap.set_bad('#f1efe8')
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i, model in enumerate(rows):
        for j, exam in enumerate(data.exams):
            value = grid[i, j]
            text = 'not graded' if np.isnan(value) else f'{value:.0f}%'
            if (harness, model, exam) in data.na:
                text = 'no answer**'
            if (harness, model, exam) in data.image_cells:
                text += ' ◆'
            dark = not np.isnan(value) and value >= 55
            ax.text(j, i, text, ha='center', va='center', fontsize=9, color='white' if dark else '#0C447C')
    ax.set_xticks(range(len(data.exams)), [EXAM_NAMES.get(e, e).replace(' ', '\n', 1)
                                           + ('***' if (harness, e) in data.no_script else '') for e in data.exams],
                  fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [MODEL_NAMES.get(m, m) for m in rows], fontsize=9.5, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(data.exams)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    header(ax, f'Score per model and exam — {hname(harness)}', 'Share of each exam\'s rubric points earned',
           base=30)
    fig.subplots_adjust(bottom=0.04)  # exam labels sit on top, so no bottom margin is needed
    footnote(fig, '◆ These models received the network-analysis figures as images (the other models received text '
             'descriptions of them).', note, script_note(data, [harness], 'marked'), essay_note(data, [harness]))
    return save(fig, out, f'fig2_heatmap_{harness}')


def fig_lift(data, harness, baseline, models, note, out):
    rows = [m for m in models if m in data.models(harness) and m in data.models(baseline)
            and data.applicable(harness, model=m) and data.applicable(baseline, m)]
    pairs = []
    for model in rows:
        exams = [e for e in data.exams if (harness, model, e) in data.cells and (baseline, model, e) in data.cells]
        base = np.mean([data.percent(baseline, model, e) for e in exams])
        new = np.mean([data.percent(harness, model, e) for e in exams])
        pairs.append((model, base, new))
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.4))
    style(ax)
    for y, (model, base, new) in enumerate(pairs):
        ax.plot([base, new], [y, y], color='#B4B2A9', linewidth=2, zorder=2)
        ax.scatter([base], [y], s=55, color=BASE_GRAY, edgecolors='white', linewidths=1.5, zorder=3)
        ax.scatter([new], [y], s=65, color=ACCENT, edgecolors='white', linewidths=1.5, zorder=4)
        ax.text(101.5, y, f'{pp(new - base)}', va='center', fontsize=8.5, color=INK)
    ax.text(101.5, -0.75, 'change', va='center', fontsize=8, color=MUTED)
    mean_delta = np.mean([new - base for _, base, new in pairs])
    below(fig, f'Mean change over the models: {pp(mean_delta)} percentage points')
    ax.set_yticks(range(len(pairs)), [MODEL_NAMES.get(m, m) for m, _, _ in pairs], fontsize=9.5, color=INK)
    ax.set_ylim(len(pairs) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Score (% of rubric points, mean over the exams)', fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], marker='o', color=BASE_GRAY, linestyle='', markersize=7, label='Baseline'),
               plt.Line2D([], [], marker='o', color=ACCENT, linestyle='', markersize=7, label=hname(harness))]
    header(ax, f'{hname(harness)} vs. baseline', 'Mean exam score of each model with and without the harness',
           handles)
    footnote(fig, note, script_note(data, [harness], 'is not shown'))
    return save(fig, out, f'fig3_lift_{harness}_vs_{baseline}')


def fig_overview(data, baseline, harnesses, models, note, out):
    """All harnesses at once: lift over the baseline per model (left) and solver cost per answer (right)."""
    colors = ['#2a78d6', '#c2410c', '#15803d', '#7c3aed', '#b45309']
    markers = ['o', 's', 'D', '^', 'v']
    rows = [m for m in models if m in data.models(baseline) and all(m in data.models(h) for h in harnesses)]
    harnesses = list(harnesses)
    fig, (ax, cost_ax) = plt.subplots(1, 2, figsize=(10, 0.42 * (len(rows) + 1) + 1.8),
                                      gridspec_kw={'width_ratios': [3, 1.2], 'wspace': 0.08})
    style(ax)
    offsets = np.linspace(-0.22, 0.22, len(harnesses))
    means = []
    for k, harness in enumerate(harnesses):
        deltas, deltas_boot = [], []
        for y, model in enumerate(rows):
            if not data.applicable(harness, model):
                ax.text(0.01, y, f'{hname(harness)}: no answer**', transform=ax.get_yaxis_transform(),
                        ha='left', va='center', fontsize=7.5, color=MUTED)
                continue
            exams = [e for e in data.exams if (harness, model, e) in data.cells and (baseline, model, e) in data.cells]
            base_boot = data.boot_means(baseline, model, exams)
            new_boot = data.boot_means(harness, model, exams)  # paired
            delta = np.mean([data.percent(harness, model, e) - data.percent(baseline, model, e) for e in exams])
            deltas.append(delta)
            deltas_boot.append(new_boot - base_boot)
            ax.scatter([delta], [y], s=42, color=colors[k], marker=markers[k], edgecolors='white', linewidths=1,
                       zorder=3, alpha=0.9)
        mean = np.mean(deltas)
        low, high = np.percentile(np.mean(deltas_boot, axis=0), [2.5, 97.5])
        y = len(rows) + 0.55 + 1.9 * offsets[k]  # the mean rows get more room than the model rows
        ax.plot([low, high], [y, y], color=colors[k], linewidth=2.2, zorder=2)
        ax.scatter([mean], [y], s=55, color=colors[k], marker=markers[k], edgecolors='white', linewidths=1, zorder=3)
        means.append((harness, mean, low, high))
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    ax.axhline(len(rows) - 0.35, color=GRID, linewidth=0.8)
    labels = [MODEL_NAMES.get(m, m) for m in rows] + ['Mean change (95% interval*)']
    ax.set_yticks(list(range(len(rows))) + [len(rows) + 0.55], labels, fontsize=9.5, color=INK)
    ax.set_ylim(len(rows) + 1.15, -0.6)
    span = max(10, np.ceil(max(abs(v) for _, m, lo, hi in means for v in (lo, hi)) + 2),
               np.ceil(np.max(np.abs(ax.collections[0].get_offsets()[:, 0])) + 2) if ax.collections else 10)
    ax.set_xlim(-span, span)
    ax.set_xlabel('Change in score vs. the baseline\n(percentage points, mean over exams)', fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], marker=markers[k], color=colors[k], linestyle='', markersize=7, label=hname(h))
               for k, (h, m, _, _) in enumerate(means)]
    for k, (h, m, lo, hi) in enumerate(means):
        ax.text(hi + 0.3, len(rows) + 0.55 + 1.9 * offsets[k], pp(m), va='center', fontsize=7.5, color=INK)
    # Cost per answer from the score rows: solver input and output tokens (log scale) and calls.
    style(cost_ax)
    names = [baseline] + list(harnesses)
    cost = []
    for h in names:
        rows_h = [r for r in data.scores if r['harness_version'] == h]
        get = lambda key: float(np.mean([float(r[key]) for r in rows_h if r.get(key) not in ('', None)] or [0]))
        cost.append((get('solver_prompt_tokens'), get('solver_completion_tokens'), get('solver_requests')))
    bar_colors = [BASE_GRAY] + colors[:len(harnesses)]
    total = [i + o for i, o, _ in cost]
    cost_ax.barh(range(len(names)), total, color=bar_colors, height=0.55)
    for i, (t_in, t_out, c) in enumerate(cost):
        cost_ax.text(total[i] * 1.15, i - 0.08, hname(names[i]), va='bottom', fontsize=8.5, color=INK)
        cost_ax.text(total[i] * 1.15, i + 0.02, f'{tokens(t_in)} in, {tokens(t_out)} out, {calls(c)}',
                     va='top', fontsize=7.5, color=MUTED)
    cost_ax.set_xscale('log')
    cost_ax.set_yticks([])
    cost_ax.set_ylim(len(names) - 0.4, -0.6)
    cost_ax.set_xlim(min(total) / 1.5, max(total) * 400)
    cost_ax.set_xlabel('Solver tokens per answer,\ninput + output (log scale)', fontsize=9, color=MUTED)
    cost_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tokens(v)))
    cost_ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_title('Change in score per model', loc='center', fontsize=10.5, color=INK, pad=8)
    cost_ax.set_title('Cost per answer', loc='center', fontsize=10.5, color=INK, pad=8)
    header(ax, 'Single components vs. baseline: effect per model and cost', '', handles, base=20)
    footnote(fig, 'Change: difference to the baseline for the same model and exam.', note, INTERVAL_NOTE,
             script_note(data, harnesses, 'marked'))
    return save(fig, out, f'fig4_overview_vs_{baseline}')


COMPONENTS = ('improved_prompt', 'multi_agent', 'self_check', 'retrieval')
COMPONENT_NAMES = {'improved_prompt': 'Improved prompt', 'multi_agent': 'Multi-agent', 'self_check': 'Self-check',
                   'retrieval': 'Whole course script'}


def harness_with(data, components):
    found = [h for h, c in data.components.items() if c == frozenset(components)]
    return found[0] if found else None


def fig_ablation(data, baseline, models, note, out):
    """Two-way ablation, both panels as the score gained: by adding each component to the baseline (left) and
    by removing it from the full harness (right; full without it - full, so negative = the component helps).
    Dots: models; bar: mean, 95% interval."""
    full = harness_with(data, COMPONENTS)
    panels = [('Added alone to the baseline', [(c, harness_with(data, [c]), baseline) for c in COMPONENTS]
               + ([('all four', full, baseline)] if full else [])),
              ('Removed from all four components', [(c, harness_with(data, [x for x in COMPONENTS if x != c]), full)
                                                    for c in COMPONENTS] if full else [])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, gridspec_kw={'wspace': 0.12})
    span, used = 5.0, set()
    for ax, (title, rows) in zip(axes, panels):
        style(ax)
        for y, (component, new, ref) in enumerate(rows):
            if not new or not ref:
                ax.text(0, y, 'not run', ha='center', va='center', fontsize=8, color=MUTED)
                continue
            used |= {new, ref}
            per_model, mean, low, high = paired(data, new, ref, models)
            if mean is None:
                continue
            ax.scatter(list(per_model.values()), [y] * len(per_model), s=14, color=BASE_GRAY, alpha=0.8, zorder=2,
                       linewidths=0)
            ax.plot([low, high], [y, y], color=ACCENT_DARK, linewidth=2.2, solid_capstyle='round', zorder=3)
            ax.scatter([mean], [y], s=60, color=ACCENT, edgecolors='white', linewidths=1.2, zorder=4)
            span = max(span, *(abs(v) for v in per_model.values()), abs(low), abs(high))
        ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
        ax.set_title(title, loc='center', fontsize=10.5, color=INK, pad=8)
        ax.set_xlabel('Score gained by removing it (percentage points)' if 'Removed' in title
                      else 'Score gained by adding it (percentage points)', fontsize=8.5, color=MUTED)
    labels = [COMPONENT_NAMES[c] for c in COMPONENTS] + ['All four components']
    axes[0].set_yticks(range(len(labels)), labels, fontsize=9.5, color=INK)
    axes[0].set_ylim(len(labels) - 0.4, -0.6)
    for ax in axes:
        ax.set_xlim(-np.ceil(span + 2), np.ceil(span + 2))
    handles = [plt.Line2D([], [], marker='o', color=BASE_GRAY, linestyle='', markersize=5, label='one model'),
               plt.Line2D([], [], marker='o', color=ACCENT, markeredgecolor='white', linestyle='-', markersize=8,
                          label='mean over the models, 95% interval*')]
    header(axes[0], 'Two-way ablation: what each component contributes', '', handles, base=20)
    footnote(fig, note, INTERVAL_NOTE, script_note(data, used, 'is left out'))
    return save(fig, out, 'fig5_ablation')


def fig_summary(data, baseline, models, note, out):
    """Every harness: mean score over a common set of models (those with answers in every harness) and all
    exams, with a bootstrap interval, plus solver tokens and calls per answer."""
    harnesses = harness_order(data, baseline)
    common = [m for m in models if all(data.applicable(h, m) and m in data.models(h) for h in harnesses)]
    stats = []
    for h in harnesses:
        boots, means = [], []
        for m in common:
            exams = [e for e in data.exams if (h, m, e) in data.cells]
            boots.append(data.boot_means(h, m, exams))
            means.append(np.mean([data.percent(h, m, e) for e in exams]))
        low, high = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
        rows = [r for r in data.scores if r['harness_version'] == h and r['model_name'] in common]
        get = lambda key: np.mean([float(r[key]) for r in rows if r[key] not in ('', None)]) if rows else 0
        stats.append((h, float(np.mean(means)), low, high, get('solver_prompt_tokens'),
                      get('solver_completion_tokens'), get('solver_requests')))
    fig, (ax, cost_ax) = plt.subplots(1, 2, figsize=(10.5, 0.42 * len(stats) + 1.6),
                                      gridspec_kw={'width_ratios': [2.2, 1.3], 'wspace': 0.05})
    style(ax)
    for y, (h, mean, low, high, *_ ) in enumerate(stats):
        color = BASE_GRAY if h == baseline else ACCENT
        ax.plot([low, high], [y, y], color=ACCENT_DARK if h != baseline else BASE_GRAY, linewidth=2, zorder=2)
        ax.scatter([mean], [y], s=60, color=color, edgecolors='white', linewidths=1.2, zorder=3)
        ax.text(high + 0.8, y, f'{mean:.1f}%', va='center', fontsize=8.5, color=INK)
    lo = min(s[2] for s in stats)
    hi = max(s[3] for s in stats)
    ax.set_xlim(np.floor(lo - 5), np.ceil(hi + 8))
    ax.set_yticks(range(len(stats)), [hname(s[0]) for s in stats], fontsize=9, color=INK)
    ax.set_ylim(len(stats) - 0.4, -0.6)
    ax.set_xlabel('Mean exam score (% of rubric points)', fontsize=8.5, color=MUTED)
    ax.set_title('Mean score with 95% interval*', loc='center', fontsize=10.5, color=INK, pad=8)
    style(cost_ax)
    inputs = [s[4] for s in stats]
    cost_ax.barh(range(len(stats)), inputs, color=[BASE_GRAY if s[0] == baseline else ACCENT for s in stats], height=0.55)
    for y, s in enumerate(stats):
        cost_ax.text(inputs[y] * 1.15, y, f'{tokens(s[4])} in, {tokens(s[5])} out, {calls(s[6])}',
                     va='center', fontsize=7.5, color=INK)
    cost_ax.set_xscale('log')
    cost_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tokens(v)))
    cost_ax.xaxis.set_minor_locator(NullLocator())
    cost_ax.set_yticks([])
    cost_ax.set_ylim(len(stats) - 0.4, -0.6)
    cost_ax.set_xlim(min(inputs) / 1.5, max(inputs) * 60)
    cost_ax.set_xlabel('Solver input tokens per answer (log scale)', fontsize=8.5, color=MUTED)
    cost_ax.set_title('Cost per answer', loc='center', fontsize=10.5, color=INK, pad=8)
    header(ax, 'All harnesses: mean exam score and cost',
           f'Mean over the {len(common)} models that can run every harness', base=20)
    footnote(fig, note, INTERVAL_NOTE, script_note(data, harnesses, 'is left out'))
    return save(fig, out, 'fig6_harness_summary')


def harness_order(data, baseline):
    """Baseline, single components, then the full harness and its leave-one-out versions."""
    def group(h):
        n = len(data.components.get(h, ()))
        return 0 if h == baseline else 1 if n == 1 else 2 if n == 4 else 3
    return sorted(data.harnesses, key=lambda h: (group(h), hname(h)))


def fig_exam_lift(data, baseline, models, note, out):
    """Where each harness helps: mean paired lift over the baseline per exam (models that can run it)."""
    harnesses = [h for h in harness_order(data, baseline) if h != baseline]
    grid = np.full((len(harnesses), len(data.exams)), np.nan)
    for i, h in enumerate(harnesses):
        for j, e in enumerate(data.exams):
            deltas = [data.percent(h, m, e) - data.percent(baseline, m, e) for m in models
                      if data.applicable(h, m) and (h, m, e) in data.cells and (baseline, m, e) in data.cells]
            if deltas:
                grid[i, j] = np.mean(deltas)
    span = max(10, np.nanmax(np.abs(grid)))
    fig, ax = plt.subplots(figsize=(8.2, 0.48 * len(harnesses) + 1.8))
    cmap = matplotlib.colormaps['RdBu'].copy()
    ax.imshow(grid, cmap=cmap, vmin=-span, vmax=span, aspect='auto')
    for i, h in enumerate(harnesses):
        for j, e in enumerate(data.exams):
            value = grid[i, j]
            star = '***' if (h, e) in data.no_script else ''
            ax.text(j, i, ('n/a' if np.isnan(value) else pp(value)) + star, ha='center', va='center',
                    fontsize=9, color='white' if abs(value) > 0.55 * span else INK)
    ax.set_xticks(range(len(data.exams)), [EXAM_NAMES.get(e, e).replace(' ', '\n', 1) for e in data.exams],
                  fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(harnesses)), [hname(h) for h in harnesses], fontsize=9.5, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(data.exams)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(harnesses)), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    header(ax, 'Change in score vs. baseline, per harness and exam',
           'Percentage points, mean over the models', base=30)
    fig.subplots_adjust(bottom=0.03)
    footnote(fig, note, essay_note(data, harnesses), script_note(data, harnesses, 'is left out of the means'))
    return save(fig, out, 'fig7_exam_lift_heatmap')


def common_models(data, harnesses, models):
    return [m for m in models if all(data.applicable(h, m) and m in data.models(h) for h in harnesses)]


def harness_means(data, harnesses, models):
    """Mean score (over common models and all exams) with bootstrap interval, plus mean cost and length."""
    out = {}
    for h in harnesses:
        boots, means = [], []
        for m in models:
            exams = [e for e in data.exams if (h, m, e) in data.cells]
            boots.append(data.boot_means(h, m, exams))
            means.append(np.mean([data.percent(h, m, e) for e in exams]))
        low, high = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
        rows = [r for r in data.scores if r['harness_version'] == h and r['model_name'] in models]
        get = lambda key: float(np.mean([float(r[key]) for r in rows if r.get(key) not in ('', None)]))
        out[h] = dict(mean=float(np.mean(means)), low=low, high=high, tokens_in=get('solver_prompt_tokens'),
                      tokens_out=get('solver_completion_tokens'), calls=get('solver_requests'),
                      words=get('answer_word_count'))
    return out


def place_labels(ax, points, fontsize=8):
    """Label points without overlaps: try positions around each point (right, above/below right, left, ...);
    a thin leader line joins a label that had to move away from its point."""
    fig = ax.figure
    to_pt = 72 / fig.dpi
    xy = [np.array(ax.transData.transform((x, y))) * to_pt for x, y, _ in points]
    frame = ax.get_window_extent()
    frame = (frame.x0 * to_pt, frame.y0 * to_pt, frame.x1 * to_pt, frame.y1 * to_pt)
    boxes = [(px - 5, py - 5, px + 5, py + 5) for px, py in xy]  # the markers themselves
    order = sorted(range(len(points)), key=lambda i: -xy[i][1])
    for i in order:
        x, y, text = points[i]
        px, py = xy[i]
        w, h = len(text) * fontsize * 0.56, fontsize * 1.35
        candidates = [(dx, dy) for dy in (0, 11, -11, 22, -22, 33, -33, 44, -44, 55, -55)
                      for dx in (7, -7 - w, 20)]
        def cost(dx, dy):  # overlapping area with labels and markers; leaving the plot counts as overlap too
            box = (px + dx, py + dy - h / 2, px + dx + w, py + dy + h / 2)
            area = sum(max(0, min(box[2], o[2]) - max(box[0], o[0])) * max(0, min(box[3], o[3]) - max(box[1], o[1]))
                       for o in boxes)
            outside = box[0] < frame[0] or box[2] > frame[2] + 40 or box[1] < frame[1] or box[3] > frame[3]
            return area + (1e6 if outside else 0)
        chosen = min(candidates, key=lambda c: (cost(*c) > 0, cost(*c), candidates.index(c)))
        dx, dy = chosen
        boxes.append((px + dx, py + dy - h / 2, px + dx + w, py + dy + h / 2))
        moved = dy != 0 or dx < 0
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=fontsize, color=INK,
                    ha='left', va='center', annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, shrinkA=0, shrinkB=4) if moved else None)


def fig_cost(data, baseline, models, note, out):
    """Score against cost: is a harness worth its tokens? (common models, so every point is comparable)"""
    harnesses = harness_order(data, baseline)
    common = common_models(data, harnesses, models)
    stats = harness_means(data, harnesses, common)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    colors = {}
    for h, s in stats.items():
        colors[h] = BASE_GRAY if h == baseline else ACCENT if 'retrieval' not in data.components.get(h, ()) else '#15803d'
        ax.scatter([s['tokens_in']], [s['mean']], s=60, color=colors[h], edgecolors='white', linewidths=1.2, zorder=3)
    ax.set_xscale('log')
    lo, hi = min(s['tokens_in'] for s in stats.values()), max(s['tokens_in'] for s in stats.values())
    ax.set_xlim(lo / 1.8, hi * 12)
    ax.set_xlabel('Solver input tokens per answer (log scale)', fontsize=9, color=MUTED)
    ax.set_ylabel('Mean exam score (% of rubric points)', fontsize=9, color=MUTED)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tokens(v)))
    ax.xaxis.set_minor_locator(NullLocator())
    place_labels(ax, [(s['tokens_in'], s['mean'], f"{hname(h)} ({calls(round(s['calls']))})")
                      for h, s in stats.items()])
    handles = [plt.Line2D([], [], marker='o', color=c, linestyle='', markersize=7, label=l)
               for c, l in ((BASE_GRAY, 'baseline'), (ACCENT, 'without course script'), ('#15803d', 'with course script'))]
    header(ax, 'Mean exam score vs. cost per answer',
           f'Mean over the {len(common)} models that can run every harness', handles)
    footnote(fig, 'In brackets: model calls per answer.', note, script_note(data, harnesses, 'is left out'))
    return save(fig, out, 'fig8_score_vs_cost')


def fig_length(data, baseline, models, note, out):
    """Score against answer length: longer answers might score higher by covering more criteria."""
    harnesses = harness_order(data, baseline)
    rows = [r for r in data.scores if r.get('answer_word_count') not in ('', None)]
    words = np.array([float(r['answer_word_count']) for r in rows])
    scores = np.array([float(r['percent']) for r in rows])
    rank = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rank(words), rank(scores))[0, 1])
    # Within model and exam: does the longer answer of the same model on the same exam score higher?
    groups = defaultdict(list)
    for r in rows:
        groups[(r['model_name'], r['exam'])].append((float(r['answer_word_count']), float(r['percent'])))
    within = [np.corrcoef(rank(np.array([w for w, _ in g])), rank(np.array([s for _, s in g])))[0, 1]
              for g in groups.values() if len(g) >= 4 and len({w for w, _ in g}) > 1]
    common = common_models(data, harnesses, models)
    stats = harness_means(data, harnesses, common)
    fig, (ax, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={'wspace': 0.22})
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    floor = 100  # shorter answers are drawn as arrowheads on the left edge (named in the footnote)
    ax.scatter(words[words >= floor], scores[words >= floor], s=10, color=BASE_GRAY, alpha=0.45, linewidths=0,
               zorder=2)
    ax.scatter(np.full((words < floor).sum(), floor), scores[words < floor], s=28, marker='<', color=BASE_GRAY,
               linewidths=0, zorder=2, clip_on=False)
    ax.set_xscale('log')
    ax.set_xlim(floor, words.max() * 1.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.set_xlabel('Answer length (words, log scale)', fontsize=9, color=MUTED)
    ax.set_ylabel('Score (% of rubric points)', fontsize=9, color=MUTED)
    ax.set_title(f'Every graded answer (Spearman ρ = {rho:.2f})', loc='center', fontsize=10.5, color=INK, pad=8)
    style(right)
    right.yaxis.grid(True, color=GRID, linewidth=0.8)
    for h, s in stats.items():
        color = BASE_GRAY if h == baseline else ACCENT
        right.scatter([s['words']], [s['mean']], s=55, color=color, edgecolors='white', linewidths=1.2, zorder=3)
    lo, hi = min(s['words'] for s in stats.values()), max(s['words'] for s in stats.values())
    right.set_xlim(lo * 0.8, hi * 1.6)
    ylo, yhi = min(s['mean'] for s in stats.values()), max(s['mean'] for s in stats.values())
    right.set_ylim(ylo - 3, yhi + 1.5)
    place_labels(right, [(s['words'], s['mean'], hname(h)) for h, s in stats.items()])
    right.set_xlabel('Mean answer length (words)', fontsize=9, color=MUTED)
    right.set_ylabel('Mean score (% of rubric points)', fontsize=9, color=MUTED)
    right.set_title(f'Mean per harness ({len(common)} models)', loc='center', fontsize=10.5, color=INK, pad=8)
    header(ax, 'Do longer answers score higher?',
           'Longer answers can cover more rubric criteria, so length may explain part of the harness effects', base=20)
    short = [r for r in rows if float(r['answer_word_count']) < floor]
    within_note = (f'Within the same model and exam, length and score have a median rank correlation of '
                   f'{np.median(within):.2f} across harnesses ({len(within)} model-exam pairs). ' if within else
                   'Not estimated within model and exam (needs at least four harness variants). ')
    footnote(fig, within_note
             + ''.join(f"Arrowhead: {float(r['answer_word_count']):.0f}-word answer "
                       f"({hname(r['harness_version'])}, {MODEL_NAMES.get(r['model_name'], r['model_name'])}, "
                       f"{EXAM_NAMES.get(r['exam'], r['exam'])}, {float(r['percent']):.0f}%). " for r in short),
             note, script_note(data, harnesses, 'is left out of the right panel'))
    return save(fig, out, 'fig9_score_vs_length')


def fig_model_harness(data, baseline, models, note, out):
    """Mean score per model and harness; the best harness of each model is framed."""
    harnesses = harness_order(data, baseline)
    grid = np.full((len(models), len(harnesses)), np.nan)
    for i, m in enumerate(models):
        for j, h in enumerate(harnesses):
            exams = [e for e in data.exams if (h, m, e) in data.cells]
            if exams and data.applicable(h, m):
                grid[i, j] = np.mean([data.percent(h, m, e) for e in exams])
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(models) + 2.2))
    cmap = matplotlib.colormaps['Blues'].copy()
    cmap.set_bad('#f1efe8')
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i in range(len(models)):
        best = np.nanargmax(grid[i]) if not np.all(np.isnan(grid[i])) else None
        for j in range(len(harnesses)):
            value = grid[i, j]
            text = 'no answer**' if np.isnan(value) else f'{value:.0f}'
            ax.text(j, i, text, ha='center', va='center', fontsize=9,
                    color='white' if not np.isnan(value) and value >= 55 else '#0C447C',
                    fontweight='bold' if j == best else 'normal')
        if best is not None:
            ax.add_patch(plt.Rectangle((best - 0.44, i - 0.44), 0.88, 0.88, fill=False, edgecolor=HIGHLIGHT,
                                       linewidth=2.4, zorder=5))
    short = {'Baseline': 'Baseline', 'Improved prompt': 'Improved\nprompt', 'Multi-agent': 'Multi-\nagent',
             'Self-check': 'Self-\ncheck', 'Whole course script': 'Course\nscript',
             'All four components': 'All four'}
    def column(h):  # 'All except improved prompt' -> three short lines so that neighbouring headers do not touch
        name = hname(h)
        return short.get(name) or 'All except\n' + name.removeprefix('All except ').replace(' ', '\n', 1)
    labels = [column(h) for h in harnesses]
    ax.set_xticks(range(len(harnesses)), labels, fontsize=8.5, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models], fontsize=9.5, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(harnesses)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    for j in range(1, len(harnesses)):  # separators: baseline | single components | full and leave-one-out
        if len(data.components.get(harnesses[j], ())) != len(data.components.get(harnesses[j - 1], ())) and \
                not {len(data.components.get(harnesses[j], ())), len(data.components.get(harnesses[j - 1], ()))} <= {3, 4}:
            ax.axvline(j - 0.5, color=INK, linewidth=1.2)
    header(ax, 'Mean exam score per model and harness', 'Framed: the best harness for each model', base=44)
    fig.subplots_adjust(bottom=0.03)
    footnote(fig, note, script_note(data, harnesses, 'marked'))
    return save(fig, out, 'fig10_model_harness_heatmap')


def best_harness(data, baseline, models):
    """The non-baseline harness with the highest mean score over the given models (None if there is none)."""
    others = [h for h in harness_order(data, baseline) if h != baseline]
    if not others:
        return None
    return max(others, key=lambda h: np.mean([np.mean([data.percent(h, m, e) for e in data.exams
                                                        if (h, m, e) in data.cells]) for m in models]))


def fig_exam_bars(data, baseline, models, note, out):
    """Score per exam for the baseline, all four components and the best harness (common models), with a
    95% interval; the last group is the mean over the exams, with the paired change vs. the baseline."""
    harnesses = harness_order(data, baseline)
    common = common_models(data, harnesses, models)
    shown = [baseline]
    for h in (harness_with(data, COMPONENTS), best_harness(data, baseline, common)):
        if h and h not in shown:
            shown.append(h)
    colors = [BASE_GRAY, ACCENT, ORANGE]
    groups = data.exams + ['all']
    fig, ax = plt.subplots(figsize=(10, 4.6))
    style(ax)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    width = 0.8 / len(shown)
    handles = []
    for k, h in enumerate(shown):
        for g, exam in enumerate(groups):
            exams = data.exams if exam == 'all' else [exam]
            boots = [data.boot_means(h, m, exams) for m in common]
            value = float(np.mean([np.mean([data.percent(h, m, e) for e in exams]) for m in common]))
            low, high = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
            x = g + (g == len(groups) - 1) * 0.5 + (k - (len(shown) - 1) / 2) * width
            ax.bar(x, value, width=width * 0.92, color=colors[k], zorder=2)
            ax.plot([x, x], [low, high], color=INK, linewidth=1, zorder=3)
            ax.text(x, high + 1.2, f'{value:.0f}', ha='center', va='bottom', fontsize=7.5, color=INK)
        handles.append(plt.Rectangle((0, 0), 1, 1, color=colors[k], label=hname(h)))
    ticks = [g + (g == len(groups) - 1) * 0.5 for g in range(len(groups))]
    names = [EXAM_NAMES.get(e, e).replace(' ', '\n', 1) + ('***' if any((h, e) in data.no_script for h in shown) else '')
             for e in data.exams] + ['Mean over\nthe exams']
    ax.set_xticks(ticks, names, fontsize=9, color=INK)
    ax.get_xticklabels()[-1].set_fontweight('bold')
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-0.6, ticks[-1] + 0.6)
    ax.set_ylabel('Score (% of rubric points)', fontsize=9, color=MUTED)
    header(ax, 'Exam scores: baseline vs. the strongest harnesses',
           f'Mean over the {len(common)} models that can run every harness, with 95% intervals*', handles)
    footnote(fig, note, INTERVAL_NOTE, essay_note(data, shown), script_note(data, harnesses, 'is left out'))
    return save(fig, out, 'fig11_exam_bars')


def fig_points_breakdown(data, baseline, models, note, out):
    """Where the rubric points go, per model: earned, lost on criteria with partial credit, lost on criteria
    with zero points; for the baseline and (if any) the best harness. Equal weight per exam, so 'earned'
    equals the mean exam score of the leaderboard."""
    harnesses = harness_order(data, baseline)
    best = best_harness(data, baseline, common_models(data, harnesses, models))
    panels = [baseline] + ([best] if best else [])
    parts = [('earned', ACCENT, 'white'), ('lost on criteria with partial credit', ORANGE_LIGHT, INK),
             ('lost on criteria with zero points', ORANGE, 'white')]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels) + 1.4, 0.42 * len(models) + 1.6),
                             sharey=True, squeeze=False, gridspec_kw={'wspace': 0.06})
    axes = axes[0]
    for ax, h in zip(axes, panels):
        style(ax)
        for y, m in enumerate(models):
            exams = [e for e in data.exams if (h, m, e) in data.cells]
            if not exams or not data.applicable(h, m):
                ax.text(1, y, 'no answer: cannot read the course script (context window too small)'
                        if not data.applicable(h, m)
                        else 'not graded', va='center', fontsize=8.5, color=MUTED)
                continue
            shares = np.zeros(3)
            for e in exams:
                awarded, maximum = data.cells[(h, m, e)]
                zero = awarded == 0
                shares += 100 * np.array([awarded.sum(), (maximum - awarded)[~zero].sum(), maximum[zero].sum()]) \
                    / maximum.sum() / len(exams)
            left = 0
            for (label, color, text_color), share in zip(parts, shares):
                ax.barh(y, share, left=left, color=color, height=0.62, edgecolor='white', linewidth=1.2, zorder=2)
                if share >= 6:
                    ax.text(left + share / 2, y, f'{share:.0f}%', ha='center', va='center', fontsize=8,
                            color=text_color, zorder=3)
                left += share
        ax.set_xlim(0, 100)
        ax.set_ylim(len(models) - 0.4, -0.6)
        ax.set_xlabel('% of the maximum rubric points', fontsize=8.5, color=MUTED)
        ax.set_title('Baseline' if h == baseline else f'Best harness: {hname(h)}', loc='center', fontsize=10.5,
                     color=INK, pad=8)
    axes[0].set_yticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models], fontsize=9.5, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c, _ in parts]
    header(axes[0], 'Where are the rubric points lost?', f'Mean over the {exam_count(data)} exams', handles, base=20)
    footnote(fig, note)
    return save(fig, out, 'fig12_points_breakdown')


DIFFICULTY = (('basic', '#a9c9ef'), ('intermediate', '#2a78d6'), ('advanced', '#0b3f7a'))


def fig_score_by_difficulty(data, baseline, models, note, out):
    """Mean score per harness on basic / intermediate / advanced criteria (rubric labels), over the models
    that can run every harness and the exams (equal weight per exam that has criteria of that level)."""
    harnesses = harness_order(data, baseline)
    common = common_models(data, harnesses, models)
    stats = {}
    for h in harnesses:
        for level, _ in DIFFICULTY:
            per_model = []
            for m in common:
                values = []
                for e in data.exams:
                    if (h, m, e) not in data.cells:
                        continue
                    awarded, maximum = data.cells[(h, m, e)]
                    keep = data.difficulty[e] == level
                    if keep.any():
                        values.append(100 * awarded[keep].sum() / maximum[keep].sum())
                if values:
                    per_model.append(np.mean(values))
            stats[(h, level)] = float(np.mean(per_model)) if per_model else np.nan
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(harnesses) + 1.9))
    style(ax)
    for y, h in enumerate(harnesses):
        values = [stats[(h, level)] for level, _ in DIFFICULTY]
        ax.plot([np.nanmin(values), np.nanmax(values)], [y, y], color='#d3d1c7', linewidth=2, zorder=1)
        for (level, color), value in zip(DIFFICULTY, values):
            ax.scatter([value], [y], s=62, color=color, edgecolors='white', linewidths=1.2, zorder=3)
    ax.set_yticks(range(len(harnesses)), [hname(h) for h in harnesses], fontsize=9.5, color=INK)
    ax.set_ylim(len(harnesses) - 0.4, -0.6)
    values = [v for v in stats.values() if not np.isnan(v)]
    ax.set_xlim(5 * np.floor(min(values) / 5) - 5, 5 * np.ceil(max(values) / 5) + 5)  # zoomed: a dot plot needs no zero
    ax.set_xlabel('Score on the criteria of that difficulty (% of their rubric points)', fontsize=9, color=MUTED)
    counts = {level: sum(int((data.difficulty[e] == level).sum()) for e in data.exams) for level, _ in DIFFICULTY}
    handles = [plt.Line2D([], [], marker='o', color=c, linestyle='', markersize=8, label=f'{l} ({counts[l]} criteria)')
               for l, c in DIFFICULTY]
    header(ax, 'Score by criterion difficulty',
           f'Mean over the {len(common)} models that can run every harness and the {exam_count(data)} exams', handles)
    footnote(fig, 'The rubric-generation model (Kimi) labelled the difficulty of every criterion when it wrote the '
             'rubric, before any answer was graded, following written definitions. Basic criteria cover what any '
             'answer that understood the question should contain, intermediate ones what a solid, well-prepared '
             'answer contains, advanced ones what distinguishes an excellent answer.', note,
             script_note(data, harnesses, 'is left out'))
    return save(fig, out, 'fig13_score_by_difficulty')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tables', type=Path, default=ROOT / 'results/tables')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/figures')
    parser.add_argument('--baseline', default='baseline_v1')
    parser.add_argument('--grader-tag', help='Grading folders to use (default: the unlabelled tag with the newest grading prompt)')
    args = parser.parse_args()
    scores = read_csv(args.tables / 'scores.csv')
    criteria = read_csv(args.tables / 'criteria.csv')
    tags = {r['grader_tag']: r['prompt_version'] for r in scores if not r['grader_label'] and r['status'] == 'graded'}
    # Default: the newest grading prompt (e.g. p3v2 over p3v1); several tags with that prompt need --grader-tag.
    newest = max(tags.values(), key=lambda v: int(v.rsplit('v', 1)[1]), default=None)
    candidates = sorted(t for t, v in tags.items() if v == newest)
    tag = args.grader_tag or (candidates[0] if len(candidates) == 1 else None)
    if tag is None:
        parser.error(f'Choose --grader-tag; found: {tags or "none"}')
    data = Data(scores, criteria, tag)
    if args.baseline not in data.harnesses:
        parser.error(f'Baseline {args.baseline} has no graded answers for {tag}.')
    models = order_models(data, args.baseline)
    # Footnote line shared by every figure: only the split (held-out) and repeated runs are mentioned (grader
    # and harness versions are recorded in the tables and metadata, not repeated in the figures).
    held_out = any(r.get('split') == 'held_out' for r in data.scores)
    runs = '' if data.max_runs <= 1 else f'Scores are means over up to {data.max_runs} runs per model and exam.'
    note = ' '.join(x for x in ('Held-out validation set.' if held_out else '', runs) if x)
    made = []
    for harness in data.harnesses:
        made.append(fig_leaderboard(data, harness, models, note, args.out))
        made.append(fig_heatmap(data, harness, models, note, args.out))
        if harness != args.baseline:
            made.append(fig_lift(data, harness, args.baseline, models, note, args.out))
    singles = [h for h in data.harnesses if h != args.baseline and len(data.components.get(h, ())) == 1]
    if singles:
        made.append(fig_overview(data, args.baseline, singles, models, note, args.out))
    if any(len(data.components.get(h, ())) > 1 for h in data.harnesses):
        if 'held_out_selected_v1' not in data.harnesses:
            made.append(fig_ablation(data, args.baseline, models, note, args.out))
    if len(data.harnesses) > 1:
        made.append(fig_summary(data, args.baseline, models, note, args.out))
        made.append(fig_exam_lift(data, args.baseline, models, note, args.out))
        made.append(fig_cost(data, args.baseline, models, note, args.out))
        made.append(fig_length(data, args.baseline, models, note, args.out))
        made.append(fig_model_harness(data, args.baseline, models, note, args.out))
        made.append(fig_exam_bars(data, args.baseline, models, note, args.out))
    made.append(fig_points_breakdown(data, args.baseline, models, note, args.out))
    made.append(fig_score_by_difficulty(data, args.baseline, models, note, args.out))
    print(f'{len(made)} figures (PNG + PDF) in {args.out}: ' + ', '.join(made))


if __name__ == '__main__':
    main()
