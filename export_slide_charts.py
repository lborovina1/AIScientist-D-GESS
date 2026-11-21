"""Create two compact development charts for a presentation slide; no API calls.

The baseline includes all seven models. Harness averages use the six models
eligible for every recorded development harness.
Scoring and criterion-bootstrap calculations come from plot_results.py.
"""
from pathlib import Path
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import plot_results as p

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/slide_figures'
NAMES = {
    'apertus_8b': 'Apertus v1.5 8B', 'apertus_70b': 'Apertus v1.5 70B',
    'gemma': 'Gemma 4 31B IT', 'mistral': 'Mistral Small 3.2 24B\nInstruct 2506', 'qwen': 'Qwen3.6 35B-A3B',
    'nemotron': 'Nemotron 3 Super\n120B-A12B', 'glm_flash': 'GLM-5.3 Flash',
}
HARNESSES = ['baseline_v1', 'improved_prompt_v1', 'multi_agent_v1', 'self_check_v1',
             'retrieval_v1', 'full_harness_v1', 'full_minus_retrieval_v1',
             'full_minus_self_check_v1', 'full_minus_multi_agent_v1', 'full_minus_improved_prompt_v1']
LABELS = ['Baseline', 'Improved prompt', 'Multi-agent', 'Self-check',
          'Full course-script context', 'All four combined', 'All except course context',
          'All except self-check', 'All except multi-agent', 'All except improved prompt']


def draw(rows, title, stem, limits, ticks):
    fig, ax = plt.subplots(figsize=(8.5, max(4.1, .39 * len(rows) + 1.2)))
    fig.subplots_adjust(left=.39, right=.94, top=.89, bottom=.15)
    if len(rows) == 10:
        ax.axhline(4.5, color='#d1d5db', lw=.9)
    for y, (label, mean, low, high, color) in enumerate(rows):
        ax.plot([low, high], [y, y], color=color, lw=2.4, solid_capstyle='round')
        ax.scatter([mean], [y], s=54, color=color, edgecolors='white', linewidths=.8, zorder=3)
        ax.text(high + (limits[1]-limits[0])*.025, y, f'{mean:.1f}%', va='center', fontsize=12,
                color='#1f2937', fontweight='normal')
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12)
    ax.set_ylim(len(rows)-.55, -.55)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.tick_params(axis='both', length=0, labelsize=11, pad=7)
    ax.grid(axis='x', color='#e5e7eb', lw=.7)
    ax.set_axisbelow(True)
    for side in ('top','left','right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#d1d5db')
    ax.set_xlabel('Mean rubric score (%)', fontsize=12, labelpad=7)
    ax.set_title(title, fontsize=16, fontweight='bold', pad=12, loc='center')
    for ext in ('png','pdf','svg'):
        folder=OUT/ext
        folder.mkdir(parents=True,exist_ok=True)
        fig.savefig(folder/f'{stem}.{ext}', dpi=240, facecolor='white')
    plt.close(fig)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', type=Path, default=ROOT/'results/tables')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out
    scores=p.read_csv(args.tables/'scores.csv')
    criteria=p.read_csv(args.tables/'criteria.csv')
    tags={r['grader_tag']:r['prompt_version'] for r in scores if not r['grader_label'] and r['status']=='graded'}
    newest=max(tags.values(),key=lambda v:int(v.rsplit('v',1)[1]))
    choices=[t for t,v in tags.items() if v==newest]
    if len(choices)!=1:
        raise ValueError('Ambiguous grading tag; select it explicitly before exporting slide charts.')
    data=p.Data(scores,criteria,choices[0])
    held_out = any(r.get('split') == 'held_out' for r in data.scores)
    split = 'held-out' if held_out else 'development'
    baseline_models=p.order_models(data,'baseline_v1')
    common=p.common_models(data,data.harnesses,baseline_models)
    rows=[]
    for m in baseline_models:
        boot=data.boot_means('baseline_v1',m,data.exams)
        low,high=np.percentile(boot,[2.5,97.5])
        mean=float(np.mean([data.percent('baseline_v1',m,e) for e in data.exams]))
        rows.append((NAMES[m],mean,float(low),float(high),'#287acb'))
    draw(rows,'Held-out baseline scores by model' if held_out else 'Baseline scores by model','slide_baseline_models',(0,112),[0,20,40,60,80,100])
    stats=p.harness_means(data,HARNESSES,common)
    rows=[]
    for h,label in zip(HARNESSES,LABELS):
        s=stats[h]
        color='#8b8b87' if h=='baseline_v1' else '#287acb'
        if h.startswith('full_'):
            color='#12568d'
        rows.append((label,s['mean'],float(s['low']),float(s['high']),color))
    limits = (44, 76)
    ticks = [45,50,55,60,65,70,75]
    if held_out or min(r[2] for r in rows) < 44 or max(r[3] for r in rows) + 4 > 76:
        limits = (max(0, 5*np.floor((min(r[2] for r in rows)-3)/5)),
                  min(112, 5*np.ceil((max(r[3] for r in rows)+8)/5)))
        ticks = np.arange(5*np.ceil(limits[0]/5), min(100, limits[1])+1, 10)
    draw(rows,'Held-out scores by harness method' if held_out else 'Scores by harness method',
         'slide_harness_components',limits,ticks)
    OUT.joinpath('README.md').write_text(
        f'# Charts for the {split}-results slide\n\n'
        'Use png/ for slides or svg/ for scalable artwork; pdf/ is also provided.\n\n'
        f'Caption: Mean rubric scores across {len(data.exams)} ETH D-GESS {split} exam datasets (baseline: {len(baseline_models)} models; harness comparison: {len(common)} models). '
        'Intervals: 95% bootstrap over rubric criteria, not repeated model runs.\n\n'
        'Mistral is included in the baseline chart and excluded from harness averages because its context window cannot accommodate the course scripts. '
        'Exams receive equal weight; the methods chart also weights models equally. '
        'The all-four combination includes improved prompting, multi-agent, self-check and full course-script context. '
        'There is no course script for the essay.\n\n'
        f'The methods chart uses a {limits[0]:g}–{limits[1]:g}% axis; the model chart shows 0–100% ticks. '
        'All ten configurations are shown, including the full harness and all four leave-one-out combinations.\n\n'
        f'Regenerate with `python export_slide_charts.py --tables {args.tables} --out {OUT}`.\n')
    OUT.joinpath('chart_values.json').write_text(json.dumps({'split':split, 'grader_tag':choices[0], 'baseline_models':baseline_models, 'harness_comparison_models':common,
        'exams':data.exams,'harness_means':{h:{k:float(v) for k,v in stats[h].items()} for h in HARNESSES}},indent=2))
    print('Slide charts saved:',OUT)


if __name__=='__main__':
    main()
