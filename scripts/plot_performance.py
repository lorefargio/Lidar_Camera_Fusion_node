#!/usr/bin/env python3
"""Statistics and plots of the CSV written by the fusion node with profile_path:=<file>.

    python3 plot_performance.py profile.csv [--output folder]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STAGES = {'lookup_tf_ms': 'TF', 'conversions_ms': 'Conversions', 'fusion_ms': 'Fusion'}
WARM_UP = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', nargs='?', default='fusion_performance_profile.csv')
    parser.add_argument('--output', default='.')
    args = parser.parse_args()

    with open(args.csv, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))[WARM_UP:]
    if not rows:
        raise SystemExit(f'No data in {args.csv}')
    times = {label: np.array([float(row[column]) for row in rows]) for column, label in STAGES.items()}
    # P99 of the total, not the sum of the P99 of each stage: they do not happen in the same scan
    times['Total'] = sum(times.values())

    print(f'{len(rows)} scans, without rendering')
    for label, values in times.items():
        print(f'  {label:<12} mean {values.mean():6.2f} ms | P50 {np.percentile(values, 50):6.2f} ms | P99 {np.percentile(values, 99):6.2f} ms')

    fig, (bars, boxes) = plt.subplots(1, 2, figsize=(12, 5))
    positions = np.arange(len(times))
    bars.bar(positions - 0.2, [v.mean() for v in times.values()], 0.4, label='Mean')
    bars.bar(positions + 0.2, [np.percentile(v, 99) for v in times.values()], 0.4, label='P99')
    bars.set_xticks(positions, times.keys())
    bars.legend()
    boxes.boxplot(list(times.values()))
    boxes.set_xticks(positions + 1, times.keys())
    for ax in (bars, boxes):
        ax.set_ylabel('Time (ms)')
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle('Fusion latency')
    fig.tight_layout()
    path = os.path.join(args.output, 'fusion_performance_profile.png')
    fig.savefig(path, dpi=150)
    print(f'Plot: {path}')


if __name__ == '__main__':
    main()
