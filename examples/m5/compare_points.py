"""Repeat the blog's M5 sales forecasts through aiForecast (ClickHouse Local)."""

import argparse
import csv
from datetime import date, timedelta
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.sax.saxutils import escape
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_SHA = 'cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774'
ORIGINS = [date(2016, 2, 1), date(2016, 2, 29), date(2016, 3, 28)]  # first held-out day
STORES = sorted(f'{state}_{i + 1}' for state, n in [('CA', 4), ('TX', 3), ('WI', 3)] for i in range(n))
HISTORY, HORIZON = 730, 28


def store_sales(archive):
    with open(archive, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != ARCHIVE_SHA:
            raise ValueError('Expected the pinned M5 validation archive; see README')
    totals = {store: [0] * 1913 for store in STORES}
    with ZipFile(archive) as z, z.open('sales_train_validation.csv') as f:
        rows = csv.reader(io.TextIOWrapper(f))
        header = next(rows)
        start, store_col = header.index('d_1'), header.index('store_id')
        if header[start:] != [f'd_{i}' for i in range(1, 1914)]:
            raise ValueError('Expected 1,913 ordered M5 sales days')
        for row in rows:
            counts = totals[row[store_col]]
            for i, v in enumerate(row[start:]):
                counts[i] += int(v)
    return totals


def metrics(rows, method):
    errors = [r[method] - r['actual'] for r in rows]
    absolute = sum(map(abs, errors))
    return dict(mae=absolute / len(rows), rmse=math.sqrt(sum(e * e for e in errors) / len(rows)),
                wape_percent=100 * absolute / sum(r['actual'] for r in rows))


def evaluate(archive, folder, model):
    totals = store_sales(archive)
    first = date(2011, 1, 29)  # calendar.csv d_1
    executable = folder / 'timeseries_udf'
    shutil.copyfile(ROOT / 'clickhouse/udf.py', executable)
    executable.chmod(0o755)
    config = folder / 'local.xml'
    config.write_text('<clickhouse><user_scripts_path>' + escape(str(folder)) + '/</user_scripts_path>'
                      '<user_defined_executable_functions_config>' + escape(str(ROOT / 'clickhouse/functions.xml')) +
                      '</user_defined_executable_functions_config></clickhouse>')
    points = []
    env = {**os.environ, 'TIMESERIES_MODEL': model}
    for cutoff in ORIGINS:
        offset = (cutoff - first).days
        # Only the 730 history dates enter ClickHouse; actuals never enter the model request.
        data = ''.join(f'{store}\t{first + timedelta(days=i)}\t{counts[i]}\n'
                       for store, counts in totals.items() for i in range(offset - HISTORY, offset))
        query = '''SELECT store_id, arrayMap(p -> p.expected, aiForecast(arrayMap(p -> p.2,
            arraySort(p -> p.1, groupArray((day, units)))), toUInt32(28))) AS prediction
            FROM store_daily GROUP BY store_id ORDER BY store_id SETTINGS max_threads=1 FORMAT JSONEachRow'''
        out = subprocess.run(['clickhouse', 'local', '--path', str(folder / cutoff.isoformat()),
                              '--config-file', str(config), '--table', 'store_daily', '--input-format', 'TSV',
                              '--structure', 'store_id String, day Date, units Float64', '--query', query],
                             env=env, input=data, text=True, stdout=subprocess.PIPE, check=True)
        forecasts = [json.loads(line) for line in out.stdout.splitlines()]
        if [r['store_id'] for r in forecasts] != STORES:
            raise ValueError('Incomplete store forecasts')
        for r in forecasts:
            store, preds = r['store_id'], r['prediction']
            if len(preds) != HORIZON or not all(map(math.isfinite, preds)):
                raise ValueError('Invalid forecast')
            counts = totals[store]
            for step, pred in enumerate(preds):
                points.append(dict(store=store, start=str(cutoff), day=str(cutoff + timedelta(days=step)),
                                   actual=counts[offset + step], forecast=pred,
                                   weekly_naive=counts[offset - 7 + step % 7],
                                   weekday_mean_4w=sum(counts[offset - 7*k + step % 7] for k in range(1, 5)) / 4))
    return points


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--model', default='kumo-forecast')
    parser.add_argument('--points', type=Path, help='Optional CSV for auditing individual forecasts')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        rows = evaluate(args.archive, Path(folder), args.model)
    if args.points:
        with args.points.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for start in [*map(str, ORIGINS), 'pooled']:
        subset = [r for r in rows if start == 'pooled' or r['start'] == start]
        print(json.dumps(dict(start=start, points=len(subset), **{
            m: metrics(subset, m) for m in ('forecast', 'weekly_naive', 'weekday_mean_4w')})))
