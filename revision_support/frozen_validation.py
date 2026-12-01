"""Independent frozen-source transfer and blackout tests for the Array revision."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reconstruction'))

import numpy as np
import pandas as pd
from array_rebuild.control import evaluate
from array_rebuild.hmm import fit, fit_mixture
from array_rebuild.model import Generator, generate, records
from array_rebuild.round2 import bootstrap_grid
from array_rebuild.run import dump
from array_rebuild.statistics import summary

METHODS = ['joint_imm', 'value_only_imm', 'learned_pdf_gmm_kf', 'huber_kf']
CONFIGS = {
    'matched': {},
    'delay_contraction': {'c': 1.},
    'persistent_state': {'pbb': .95},
    'near_zero_floor': {'eta': .9999},
    'logistic_reception': {'scenario': 'logistic'},
    'combined_shift': {'c': 4., 'pbb': .95, 'eta': .9999},
}
N = 20000
SEEDS = list(range(16000, 16040))
BLACKOUT_START = N // 2
BLACKOUT_LENGTHS = [50, 200, 500]
RECOVERY_LIMIT = 1000
RECOVERY_WINDOW = 50
RECOVERY_THRESHOLD = 1.


def recovery_metrics(x, start, release):
    outage = x[start:release]
    post = x[release:release + RECOVERY_LIMIT]
    rolling = np.sqrt(np.convolve(post ** 2, np.ones(RECOVERY_WINDOW) / RECOVERY_WINDOW, mode='valid'))
    recovered = np.flatnonzero(rolling <= RECOVERY_THRESHOLD)
    return dict(
        outage_peak_us=float(np.max(abs(outage))),
        post100_rmse_us=float(np.sqrt(np.mean(post[:100] ** 2))),
        post1000_rmse_us=float(np.sqrt(np.mean(post ** 2))),
        recovery_attempts=int(recovered[0] + RECOVERY_WINDOW) if len(recovered) else None,
        recovered_in_1000=bool(len(recovered)),
    )


def trial(seed, frozen):
    base = Generator()
    receive, values = records(generate(seed, N, base, stream=30))
    hmm, gmm = fit(receive, values), fit_mixture(receive, values)
    source_fits = {'hmm': hmm.to_dict(), 'gmm': gmm.to_dict()}
    transfer_rows, blackout_rows = [], []
    nominal = generate(seed, N, base, stream=31)
    for case, changes in CONFIGS.items():
        trace = nominal if not changes else generate(seed, N, replace(base, **changes), stream=31)
        for method in METHODS:
            model = gmm if method == 'learned_pdf_gmm_kf' else hmm
            scores = evaluate(trace, model, method, *frozen[method])
            transfer_rows.append(dict(seed=seed, case=case, method=method,
                                      received=int(trace['received'].sum()),
                                      bad_received=int(np.sum(trace['received'] & (trace['z'] == 1))),
                                      **scores))
    for length in BLACKOUT_LENGTHS:
        end = BLACKOUT_START + length
        receive = nominal['received'].copy()
        receive[BLACKOUT_START:end] = False
        trace = dict(nominal, received=receive)
        for method in ['joint_imm', 'value_only_imm', 'huber_kf']:
            scores, x = evaluate(trace, hmm, method, *frozen[method], keep=True)
            blackout_rows.append(dict(seed=seed, length=length, method=method, **scores,
                                      **recovery_metrics(x, BLACKOUT_START, end)))
    return seed, source_fits, transfer_rows, blackout_rows


def summarize(output):
    transfer = pd.read_csv(output / 'transfer_seedwise.csv')
    blackout = pd.read_csv(output / 'blackout_seedwise.csv')
    metrics = [dict(case=case, method=method, **summary(group.rmse, True),
                    over_1us=int((group.rmse > 1.).sum()))
               for (case, method), group in transfer.groupby(['case', 'method'], sort=False)]
    pd.DataFrame(metrics).to_csv(output / 'transfer_summary.csv', index=False)

    contrasts, keys = [], []
    for case in CONFIGS:
        wide = transfer.loc[transfer.case == case].pivot(index='seed', columns='method', values='rmse')
        for baseline in METHODS[1:]:
            contrasts.append((wide.joint_imm - wide[baseline]).to_numpy())
            keys.append((case, baseline))
    means, lows, highs, simultaneous_lows, simultaneous_highs = bootstrap_grid(np.stack(contrasts, axis=1))
    rows = [dict(case=case, baseline=baseline, n=len(SEEDS), mean_delta=means[i],
                 low=lows[i], high=highs[i], simultaneous_low=simultaneous_lows[i],
                 simultaneous_high=simultaneous_highs[i])
            for i, (case, baseline) in enumerate(keys)]
    pd.DataFrame(rows).to_csv(output / 'transfer_paired.csv', index=False)

    rows = []
    for (length, method), group in blackout.groupby(['length', 'method'], sort=False):
        recovered = group.loc[group.recovered_in_1000, 'recovery_attempts']
        rows.append(dict(length=length, method=method, n=len(group),
                         mean_outage_peak_us=group.outage_peak_us.mean(),
                         p95_outage_peak_us=group.outage_peak_us.quantile(.95),
                         mean_post1000_rmse_us=group.post1000_rmse_us.mean(),
                         recovered_count=int(group.recovered_in_1000.sum()),
                         median_recovery_among_recovered=float(recovered.median()) if len(recovered) else None))
    pd.DataFrame(rows).to_csv(output / 'blackout_summary.csv', index=False)

    assert len(transfer) == len(SEEDS) * len(CONFIGS) * len(METHODS)
    assert len(blackout) == len(SEEDS) * len(BLACKOUT_LENGTHS) * 3
    assert transfer.finite.all() and blackout.finite.all()
    assert transfer.groupby(['case', 'method']).seed.nunique().eq(len(SEEDS)).all()
    assert blackout.groupby(['length', 'method']).seed.nunique().eq(len(SEEDS)).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output', type=Path, default=ROOT / 'revision_support' / 'validation')
    args = parser.parse_args()
    output = args.output.resolve()
    settings = ROOT / 'reconstruction' / 'results' / 'core_settings.json'
    frozen = json.loads(settings.read_text(encoding='utf-8'))
    protocol = dict(seed_list=SEEDS, calibration_stream=30, test_stream=31, training_and_test_attempts=N,
                    source=vars(Generator()), targets=CONFIGS, methods=METHODS,
                    frozen_settings={m: frozen[m] for m in METHODS},
                    blackout_start=BLACKOUT_START, blackout_lengths=BLACKOUT_LENGTHS,
                    recovery_window=RECOVERY_WINDOW, recovery_limit=RECOVERY_LIMIT,
                    recovery_threshold_us=RECOVERY_THRESHOLD,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    settings_sha256=hashlib.sha256(settings.read_bytes()).hexdigest())
    dump(output / 'protocol.json', protocol)
    start = perf_counter()
    transfer_rows, blackout_rows = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (seed, models, transfer, blackout) in enumerate(pool.map(partial(trial, frozen=frozen), SEEDS), 1):
            dump(output / 'source_fits' / f'{seed}.json', models)
            transfer_rows.extend(transfer)
            blackout_rows.extend(blackout)
            if index == 1 or index % 5 == 0:
                print(f'Revision validation {index}/{len(SEEDS)} seeds, {perf_counter() - start:.1f} s', flush=True)
    pd.DataFrame(transfer_rows).to_csv(output / 'transfer_seedwise.csv', index=False)
    pd.DataFrame(blackout_rows).to_csv(output / 'blackout_seedwise.csv', index=False)
    summarize(output)
    print(f'Paired transfer and blackout checks passed in {perf_counter() - start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
