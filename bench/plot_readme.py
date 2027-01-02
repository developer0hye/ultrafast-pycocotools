"""Plot the README headline chart from a multi-backend hotcoco_benchmark.py run.

Writes light and dark SVGs. ultrafast is the accent colour; the other backends
share one neutral colour, so every bar is identified by its axis label.
"""
import argparse
import json
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BACKENDS = [('pycocotools', 'pycocotools'), ('faster', 'faster-coco-eval'),
            ('hotcoco', 'hotcoco'), ('ufcoco', 'ultrafast')]
DISTRIBUTIONS = {'pycocotools': 'pycocotools', 'faster': 'faster-coco-eval',
                 'hotcoco': 'hotcoco', 'ufcoco': 'ultrafast-pycocotools'}
TASKS = [('bbox', 'Bounding boxes'), ('segm', 'Segmentation'), ('keypoints', 'Keypoints')]
METRICS = [('wall_total', 'Wall time (s)', '{:.3f}'), ('peak_rss_mb', 'Peak RSS (MB)', '{:,.0f}')]
THEMES = {
    'light': dict(surface='#fcfcfb', text='#0b0b0b', muted='#52514e', grid='#e4e3df',
                  accent='#2a78d6', neutral='#8d8c86'),
    'dark': dict(surface='#1a1a19', text='#ffffff', muted='#c3c2b7', grid='#383835',
                 accent='#3987e5', neutral='#6b6a64'),
}


def cpu_name(raw):
    return raw.replace('(R)', '').replace('(TM)', '').replace(' CPU', '').split(' @ ')[0]


def compact_results(result):
    """Keep per-process measurements and checks, omitting local paths and telemetry traces."""
    if 'completed_utc' not in result:
        raise ValueError('The benchmark run has not finished')
    report = {key: value for key, value in result.items() if key not in ('command', 'runs')}
    report['runs'] = []
    report['native_sha256'] = {}
    for run in result['runs']:
        if run['returncode'] != 0:
            raise ValueError(f"Failed benchmark process {run['name']}")
        sample = {key: run[key] for key in ('task', 'mode', 'threads', 'impl', 'label', 'diagnostic')}
        measurement = run['result']
        native = {Path(path).name: digest for path, digest in measurement['source_file_sha256'].items()
                  if path.endswith(('.so', '.pyd'))}
        if report['native_sha256'].setdefault(run['impl'], native) != native:
            raise ValueError(f"Native extension changed during the run for {run['impl']}")
        for key in ('wall_total', 'cpu_total', 'eval_total', 'peak_rss_mb', 'stats', 'digests'):
            sample[key] = measurement[key]
        sample['host_cpu_percent_median'] = median(t['cpu_percent'] for t in run['telemetry'])
        report['runs'].append(sample)
    return report


def plot(result, theme, out):
    colors = THEMES[theme]
    summary, threads = result['summary'], result['threads'][0]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
                         'svg.hashsalt': 'ultrafast-pycocotools-readme',
                         'text.color': colors['text'], 'axes.labelcolor': colors['muted'],
                         'xtick.color': colors['muted'], 'ytick.color': colors['text']})
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.4), facecolor=colors['surface'])
    fig.subplots_adjust(left=.12, right=.97, top=.8, bottom=.1, hspace=.6, wspace=.35)
    source = result.get('ultrafast_source')
    for row, (metric, metric_label, fmt) in enumerate(METRICS):
        for col, (task, task_label) in enumerate(TASKS):
            ax = axes[row, col]
            ax.set_facecolor(colors['surface'])
            values = [summary[f'{task}-files-t{threads}-{key}'][metric]['median'] for key, _ in BACKENDS]
            bar_colors = [colors['accent'] if key == 'ufcoco' else colors['neutral'] for key, _ in BACKENDS]
            y = range(len(BACKENDS))
            ax.barh(y, values, color=bar_colors, height=.62)
            for position, ((key, _), value) in enumerate(zip(BACKENDS, values)):
                ax.annotate(fmt.format(value), (value, position), xytext=(4, 0), textcoords='offset points',
                            va='center', fontsize=9, color=colors['text'],
                            weight='bold' if key == 'ufcoco' else 'normal',
                            gid=f'{task}-{metric}-{key}')
            ax.set_yticks(list(y), [label for _, label in BACKENDS] if col == 0 else [])
            ax.invert_yaxis()
            ax.set_xlim(0, max(values) * 1.3)
            ax.tick_params(axis='both', length=0)
            ax.grid(axis='x', color=colors['grid'], linewidth=.8)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f'{task_label} · {metric_label}', loc='left', fontsize=10.5,
                         color=colors['text'], pad=6)
    versions = ', '.join(f'{DISTRIBUTIONS[key]} {result["packages"][DISTRIBUTIONS[key]]}'
                         for key, _ in BACKENDS if key != 'ufcoco' or not source)
    if source:
        fig.text(.97, .94, f'ultrafast · main @ {source[:7]}',
                 ha='right', fontsize=11, weight='bold', color=colors['text'])
        versions = f'PyPI wheels · {versions}     /     ultrafast built from source'
    fig.text(.12, .94, 'COCO val2017 evaluation, 5,000 images (lower is better)',
             fontsize=13, weight='bold', color=colors['text'])
    fig.text(.12, .89, f'{cpu_name(result["cpu"])} · {threads} threads per native pool · pycocotools single-threaded'
             f' · median of {result["rounds"]} runs · JSON loading included', fontsize=9, color=colors['muted'])
    fig.text(.12, .02, versions, fontsize=8, color=colors['muted'])
    fig.savefig(out, facecolor=colors['surface'], metadata={'Date': None})
    plt.close(fig)
    # Matplotlib leaves spaces at the ends of multiline SVG path coordinates.
    lines = out.read_text(encoding='utf-8').splitlines()
    out.write_bytes(''.join(line.rstrip() + '\n' for line in lines).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True, help='results.json from hotcoco_benchmark.py')
    parser.add_argument('--out', type=Path, default=Path('docs/assets/readme-benchmark'))
    parser.add_argument('--ultrafast-source', help='Measured commit SHA for an unreleased source build')
    parser.add_argument('--summary-out', type=Path, help='Save a compact copy of a completed raw run')
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    if args.ultrafast_source:
        if not re.fullmatch(r'[0-9a-f]{7,40}', args.ultrafast_source):
            parser.error('--ultrafast-source expects a Git commit SHA')
        if result.get('ultrafast_source', args.ultrafast_source) != args.ultrafast_source:
            parser.error('Source revision conflicts with the saved benchmark')
        result['ultrafast_source'] = args.ultrafast_source
    if args.summary_out:
        result = compact_results(result)
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        plot(result, theme, args.out.with_name(f'{args.out.name}-{theme}.svg'))


if __name__ == '__main__':
    main()
