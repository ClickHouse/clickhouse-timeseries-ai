"""Plot the blog's CA_1 holdout from the three compare_points.py CSVs."""

import argparse
import csv
from datetime import date, timedelta

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as dates
import matplotlib.pyplot as plt


def read(filename):
    with open(filename, newline='') as f:
        return sorted((r for r in csv.DictReader(f) if r['store'] == 'CA_1' and r['start'] == '2016-03-28'),
                      key=lambda r: r['day'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('kumo', 'timesfm', 'timestral', 'output'):
        parser.add_argument(field)
    args = parser.parse_args()
    series = [read(path) for path in (args.kumo, args.timesfm, args.timestral)]
    days = [date(2016, 3, 28) + timedelta(days=i) for i in range(28)]
    actual = [float(r['actual']) for r in series[0]]
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    for rows, label, color, style in zip(series, ['Kumo-Forecast', 'TimesFM 3.0', 'Timestral-209M'],
                                         ['#b04700', '#2266ad', '#11806a'], ['-', '--', ':']):
        if [r['day'] for r in rows] != list(map(str, days)) or [float(r['actual']) for r in rows] != actual:
            raise ValueError('Expected aligned CA_1 holdouts')
        ax.plot(days, [float(r['forecast']) for r in rows], style, color=color, label=label, linewidth=2)
    ax.plot(days, actual, '-o', color='#242424', markersize=3, label='Observed sales', linewidth=1.6)
    ax.set(title='CA_1 daily unit sales | 28-day holdout', ylabel='Units per day')
    ax.xaxis.set_major_locator(dates.WeekdayLocator(byweekday=dates.MO))
    ax.xaxis.set_major_formatter(dates.DateFormatter('%b %d'))
    ax.grid(axis='y', alpha=0.22)
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.11), frameon=False)
    fig.savefig(args.output, dpi=150)
