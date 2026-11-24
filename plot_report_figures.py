"""Plot the final development and held-out tables for the report; no API calls.

Input: --tables-root with development/tables and held_out/tables subfolders.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import plot_results as pr  # noqa: E402  (data loading and bootstrap shared with the project figures)

ROOT = Path(__file__).resolve().parent
ROWS = [  # (harness version, label), top to bottom as in the report
    ('baseline_v1', 'Baseline'),
    ('improved_prompt_v1', 'Improved prompt (P)'),
    ('multi_agent_v1', 'Multi-agent (M)'),
    ('self_check_v1', 'Self-check (S)'),
    ('retrieval_v1', 'Course context (C)'),
    ('full_harness_v1', 'P + M + S + C'),
    ('full_minus_improved_prompt_v1', 'M + S + C'),
    ('full_minus_multi_agent_v1', 'P + S + C'),
    ('full_minus_self_check_v1', 'P + M + C'),
    ('full_minus_retrieval_v1', 'P + M + S'),
]
BASE, BLUE, ORANGE, GRID = '#888888', '#1f66a8', '#bf4f2a', '#e6e6e6'
PANELS = [('development', 'Development set'), ('held_out', 'Held-out set')]


def means(tables_root, split):
    tables = tables_root / split / 'tables'
    scores, criteria = pr.read_csv(tables / 'scores.csv'), pr.read_csv(tables / 'criteria.csv')
    tags = {r['grader_tag'] for r in scores if r['status'] == 'graded'}
    if len(tags) != 1:
        raise SystemExit(f'{split}: expected one grader tag, found {sorted(tags)}')
    data = pr.Data(scores, criteria, tags.pop())
    harnesses = [h for h, _ in ROWS]
    models = pr.common_models(data, harnesses, sorted({k[1] for k in data.cells}))
    if not models:
        raise ValueError(f'{split}: no models have complete scores across all harnesses')
    return pr.harness_means(data, harnesses, models), models


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tables-root', type=Path, required=True,
                        help='Private final tables: development/tables/ and held_out/tables/')
    parser.add_argument('--out', type=Path, required=True, help='Folder for the figure (e.g. the report figures/)')
    parser.add_argument('--preview', action='store_true', help='Also write a PNG preview')
    args = parser.parse_args()
    panels = {split: means(args.tables_root, split) for split, _ in PANELS}
    development = panels['development'][0]
    highlight = max((h for h, _ in ROWS if h != 'baseline_v1'),
                    key=lambda h: development[h]['mean'])
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.5), sharey=True, gridspec_kw={'wspace': 0.08})
    for ax, (split, title) in zip(axes, PANELS):
        values, models = panels[split]
        print(f'{split} ({len(models)} models: {", ".join(models)})')
        for y, (h, label) in enumerate(ROWS):
            v = values[h]
            color = BASE if h == 'baseline_v1' else ORANGE if h == highlight else BLUE
            ax.plot([v['low'], v['high']], [y, y], color=color, lw=2.2, solid_capstyle='round', zorder=2)
            ax.plot(v['mean'], y, 'o', color=color, ms=7, zorder=3)
            ax.text(73, y, f"{v['mean']:.1f}", va='center', ha='left', fontsize=9.5)
            print(f"  {label:22s} {v['mean']:5.1f} [{v['low']:.1f}, {v['high']:.1f}]")
        ax.set_xlim(20, 79)
        ax.set_xticks([20, 40, 60])
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([label for _, label in ROWS])
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.set_xlabel('Mean rubric score (%)')
        ax.set_title(title, fontweight='bold', fontsize=11)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / 'harness_comparison.pdf', bbox_inches='tight')
    if args.preview:
        fig.savefig(args.out / 'harness_comparison.png', bbox_inches='tight', dpi=200)
    print(f"Wrote {args.out / 'harness_comparison.pdf'}")


if __name__ == '__main__':
    main()
