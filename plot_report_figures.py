"""Figures for the written report, drawn from the final development and held-out tables in the style of the
project figures (plot_results.py: colours, axes, readable names), but as paper figures: no title, subtitle or
footnote inside the image (the LaTeX caption carries them), only the legend above the plot. No API calls.
The pipeline diagram of the report is not drawn here.

  harness_comparison   every harness, development and held-out side by side: mean score over the six models
                       that can run every harness, 95% interval (plot_results.harness_means); the strongest
                       harness on development in orange
  model_baseline_vs_best
                       per model, development and held-out panels: baseline (grey) and the strongest harness
                       on development (orange, the one marked in harness_comparison), mean over the exams of
                       each split, no intervals; a model that cannot run that harness shows n/a

  python3 plot_report_figures.py --tables-root <folder> --out <folder> [--copy-to <report figures folder>]

--tables-root holds development/tables/ and held_out/tables/, each with scores.csv and criteria.csv.
Writes <out>/png/<name>.png and <out>/pdf/<name>.pdf; --copy-to also copies the PDFs there.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import plot_results as pr  # noqa: E402  (style, data, bootstrap and names shared with the project figures)

BASELINE = 'baseline_v1'
SPLITS = [('development', 'Development: 42 questions from 5 exams'),
          ('held_out', 'Held-out: 5 questions from 5 exams')]


def load(tables_root, split):
    tables = tables_root / split / 'tables'
    scores, criteria = pr.read_csv(tables / 'scores.csv'), pr.read_csv(tables / 'criteria.csv')
    tags = {r['grader_tag'] for r in scores if r['status'] == 'graded'}
    if len(tags) != 1:
        raise SystemExit(f'{split}: expected one grader tag, found {sorted(tags)}')
    return pr.Data(scores, criteria, tags.pop())


# Printed sizes in the acmart sigconf template (8.5 x 11 in, 54 pt margins, 2 pc column gap): the figures are
# drawn at these widths so that a font size here is the font size on paper (body text 9 pt).
TEXT_WIDTH, COLUMN_WIDTH = 504 / 72, 240 / 72   # inches: figure* (\textwidth) and figure (\columnwidth)
AXIS_INK = '#5f5e5a'  # tick numbers and axis titles: darker than pr.MUTED, which is too pale at print size
# Component letters used in the report text (P improved prompt, M multi-agent, S self-check, C course script),
# added to the harness names so the figure matches the text.
CODES = {'improved_prompt_v1': 'P', 'multi_agent_v1': 'M', 'self_check_v1': 'S', 'retrieval_v1': 'C',
         'full_harness_v1': 'P+M+S+C', 'full_minus_retrieval_v1': 'P+M+S', 'full_minus_improved_prompt_v1': 'M+S+C',
         'full_minus_multi_agent_v1': 'P+S+C', 'full_minus_self_check_v1': 'P+M+C'}


def harness_label(h):
    return f'{pr.hname(h)} ({CODES[h]})' if h in CODES else pr.hname(h)


def dot(color, label, size=4.5):
    return Line2D([0], [0], color=color, marker='o', markersize=size, markeredgecolor='white', linewidth=1.4,
                  label=label)


def print_style(ax, ticks):
    """pr.style (grid, spines, colours) at print size."""
    pr.style(ax)
    ax.tick_params(axis='x', labelsize=ticks, colors=AXIS_INK)
    ax.tick_params(axis='y', labelsize=ticks)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.xaxis.grid(True, color=pr.GRID, linewidth=0.5)


def legend(fig, handles, fontsize):
    """The legend centred just above the plots and their panel titles (no title, subtitle or footnote: the
    caption explains the figure)."""
    fig.canvas.draw()
    boxes = [ax.get_tightbbox(fig.canvas.get_renderer()) for ax in fig.axes]
    width, height = fig.bbox.width, fig.bbox.height
    x = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2 / width
    y = max(b.y1 for b in boxes) / height + 3 / 72 * fig.dpi / height  # 3 points above the content
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(x, y), ncol=len(handles), frameon=False,
               fontsize=fontsize, handletextpad=0.4, columnspacing=1.4, handlelength=1.6)


def strongest_harness(data):
    """The harness with the highest development mean over the models that can run every harness (the orange
    harness of harness_comparison)."""
    harnesses = pr.harness_order(data['development'], BASELINE)
    models = pr.common_models(data['development'], harnesses, sorted({k[1] for k in data['development'].cells}))
    stats = pr.harness_means(data['development'], harnesses, models)
    return max((h for h in harnesses if h != BASELINE), key=lambda h: stats[h]['mean'])


def harness_comparison(data, width):
    harnesses = pr.harness_order(data['development'], BASELINE)
    models = pr.common_models(data['development'], harnesses, sorted({k[1] for k in data['development'].cells}))
    stats = {split: pr.harness_means(data[split], harnesses, models) for split, _ in SPLITS}
    best = strongest_harness(data)
    lows = [v['low'] for s in stats.values() for v in s.values()]
    highs = [v['high'] for s in stats.values() for v in s.values()]
    fig, axes = plt.subplots(1, 2, figsize=(width, 0.22 * len(harnesses) + 0.7), sharey=True,
                             gridspec_kw={'wspace': 0.06})
    for ax, (split, title) in zip(axes, SPLITS):
        print_style(ax, 7)
        print(f'{split} ({len(models)} models)')
        for y, h in enumerate(harnesses):
            v = stats[split][h]
            color, line = ((pr.BASE_GRAY, pr.BASE_GRAY) if h == BASELINE else (pr.ORANGE, pr.ORANGE) if h == best
                           else (pr.ACCENT, pr.ACCENT_DARK))
            ax.plot([v['low'], v['high']], [y, y], color=line, linewidth=1.4, zorder=2)
            ax.scatter([v['mean']], [y], s=22, color=color, edgecolors='white', linewidths=0.7, zorder=3)
            ax.text(v['high'] + 0.6, y, f"{v['mean']:.1f}%", va='center', fontsize=7, color=pr.INK)
            print(f"  {harness_label(h):38s} {v['mean']:5.1f} [{v['low']:.1f}, {v['high']:.1f}]")
        ax.set_xlim(np.floor(min(lows) - 3), np.ceil(max(highs) + 7))
        ax.set_ylim(len(harnesses) - 0.4, -0.6)
        ax.set_yticks(range(len(harnesses)), [harness_label(h) for h in harnesses], fontsize=7.5, color=pr.INK)
        ax.set_xlabel('Mean exam score (% of rubric points)', fontsize=7, color=AXIS_INK, labelpad=3)
        ax.set_title(title, loc='center', fontsize=8, color=pr.INK, pad=5)
    legend(fig, [dot(pr.BASE_GRAY, 'Baseline'), dot(pr.ORANGE, 'Strongest harness on development'),
                 dot(pr.ACCENT, 'Other harnesses')], 7.5)
    return fig


def model_baseline_vs_best(data, width):
    """Per model: baseline (grey) and the strongest harness on development (orange), joined by a bar whose
    length is the gain; development and held-out panels, models ordered by development baseline. Means over
    the exams of each split, rounded to whole points on the plot; no intervals (the gains and their intervals
    are in the text). A model that cannot run the harness (Mistral: course script) shows n/a."""
    best = strongest_harness(data)

    def mean(split, harness, model):
        d = data[split]
        exams = [e for e in d.exams if (harness, model, e) in d.cells]
        if not exams or not d.applicable(harness, model):
            return None
        return float(np.mean([d.percent(harness, model, e) for e in exams]))

    models = sorted(data['development'].models(BASELINE), key=lambda m: -mean('development', BASELINE, m))
    fig, axes = plt.subplots(1, 2, figsize=(width, 0.25 * len(models) + 0.55), sharey=True,
                             gridspec_kw={'wspace': 0.12})
    for ax, (split, title) in zip(axes, [('development', 'Development'), ('held_out', 'Held-out')]):
        print_style(ax, 6.5)
        for y, m in enumerate(models):
            base, top = mean(split, BASELINE, m), mean(split, best, m)
            if top is None:
                ax.text(base + 4.5, y, 'n/a', va='center', fontsize=6, color=pr.MUTED)
            else:
                ax.plot([base, top], [y, y], color=pr.GRID, linewidth=2.2, zorder=1, solid_capstyle='round')
                ax.scatter([top], [y], s=20, color=pr.ORANGE, edgecolors='white', linewidths=0.6, zorder=3)
                ax.text(max(base, top) + 4.5, y, f'{top:.0f}', va='center', fontsize=6, color=pr.INK)
            ax.scatter([base], [y], s=20, color=pr.BASE_GRAY, edgecolors='white', linewidths=0.6, zorder=3)
            ax.text(min(base, top if top is not None else base) - 4.5, y, f'{base:.0f}', va='center', ha='right',
                    fontsize=6, color=pr.MUTED)
            print(f"  {pr.MODEL_NAMES[m]:24s} {split:12s} baseline {base:5.1f}  {CODES[best]} "
                  + ('n/a' if top is None else f'{top:5.1f}'))
        ax.set_xlim(10, 100)
        ax.set_xticks([25, 50, 75])
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_title(title, fontsize=7, color=pr.INK, pad=4)
        ax.set_xlabel('% of rubric points', fontsize=6.5, color=AXIS_INK, labelpad=3)
    axes[0].set_yticks(range(len(models)), [pr.MODEL_NAMES[m] for m in models], fontsize=7, color=pr.INK)
    legend(fig, [dot(pr.BASE_GRAY, 'Baseline'), dot(pr.ORANGE, f'Strongest harness ({CODES[best]})')], 7)
    return fig


def at_print_width(build, data, target, out, stem):
    """Draw, measure the cropped width (labels outside the axes included) and redraw with the figure width
    corrected until the saved image is `target` inches wide, so LaTeX prints it at 100% (fonts as set)."""
    width = target
    for _ in range(6):
        fig = build(data, width)
        fig.canvas.draw()
        actual = fig.get_tightbbox(fig.canvas.get_renderer()).width  # inches
        if abs(actual - target) < 0.5 / 72:
            break
        plt.close(fig)
        width -= actual - target
    for ext in ('png', 'pdf'):  # like pr.save, but no white margin around the crop: LaTeX spaces the figure
        (out / ext).mkdir(parents=True, exist_ok=True)
        fig.savefig(out / ext / f'{stem}.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print(f'{stem}: {actual * 72:.0f} pt wide (target {target * 72:.0f} pt)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tables-root', type=Path, required=True,
                        help='Final tables: development/tables/ and held_out/tables/')
    parser.add_argument('--out', type=Path, required=True, help='Folder for png/ and pdf/')
    parser.add_argument('--copy-to', type=Path, help='Also copy the PDFs here (e.g. the report figures/ folder)')
    args = parser.parse_args()
    data = {split: load(args.tables_root, split) for split, _ in SPLITS}
    at_print_width(harness_comparison, data, TEXT_WIDTH, args.out, 'harness_comparison')
    at_print_width(model_baseline_vs_best, data, COLUMN_WIDTH, args.out, 'model_baseline_vs_best')
    if args.copy_to:
        for name in ('harness_comparison', 'model_baseline_vs_best'):
            shutil.copy2(args.out / 'pdf' / f'{name}.pdf', args.copy_to / f'{name}.pdf')
        print(f'Copied the PDFs to {args.copy_to}')


if __name__ == '__main__':
    main()
