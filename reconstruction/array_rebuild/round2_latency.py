"""Per-frame wall-clock latency, randomized method order in repeated blocks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
import json
import time
import platform
import numpy as np
import pandas as pd
from .control import METHODS
from .model import Generator,generate
from .run import OUT,dump,frame,model_cached
from .round2 import R2
from .streaming import StreamFilter


def main():
    settings=json.loads((OUT/'core_settings.json').read_text())
    model,gmm=model_cached(8000,Generator(),20000)
    # Warm the dispatcher and all branches before collecting any latency.
    for method in METHODS:
        kp,sd=settings[method];state=StreamFilter(gmm if method=='learned_pdf_gmm_kf' else model,method,kp,sd)
        for t in range(30):state.update(t%3!=0,5.)
    rng=np.random.default_rng(202611253);rows=[];storage=[];block_rows=[]
    for block in range(10):
        tr=generate(15000+block,2000,Generator(),stream=21)
        for method in rng.permutation(METHODS):
            kp,sd=settings[method]
            state=StreamFilter(gmm if method=='learned_pdf_gmm_kf' else model,method,kp,sd)
            x,b=25.,.2
            for t,received in enumerate(tr['received']):
                y=x+tr['delay'][t]+tr['noise'][t] if received else 0.
                begin=time.perf_counter_ns();control,_=state.update(received,y);elapsed=time.perf_counter_ns()-begin
                rows.append(dict(block=block,method=method,received=bool(received),latency_ns=elapsed))
                x=x+b+control+tr['w'][t];b+=tr['nu'][t]
            storage.append(dict(block=block,method=method,persistent_array_bytes=state.array_storage_bytes()))
        print(f'LATENCY {block+1}/10 blocks',flush=True)
    frame(R2/'frame_latency_raw.csv',rows);frame(R2/'frame_storage.csv',storage)
    df=pd.DataFrame(rows);result=[]
    for (method,received),g in df.groupby(['method','received']):
        a=g.latency_ns.to_numpy()/1000
        result.append(dict(method=method,received=received,n_frames=len(a),
            p50_us=float(np.quantile(a,.5)),p95_us=float(np.quantile(a,.95)),p99_us=float(np.quantile(a,.99)),max_us=float(a.max())))
        for block,h in g.groupby('block'):
            block_rows.append(dict(method=method,received=received,block=block,
                p50_us=float(np.quantile(h.latency_ns,.5)/1000),p95_us=float(np.quantile(h.latency_ns,.95)/1000),
                p99_us=float(np.quantile(h.latency_ns,.99)/1000)))
    frame(R2/'frame_latency_summary.csv',result);frame(R2/'frame_latency_blocks.csv',block_rows)
    dump(R2/'latency_protocol.json',dict(blocks=10,frames_per_block=2000,method_order_seed=202611253,
        total_frames=len(rows),compilation_excluded=True,plant_and_scoring_excluded=True,
        python_dispatch_and_allocations_included=True,platform=platform.platform(),
        memory_definition='Persistent numpy array payload only; excludes Python/Numba runtime and transient allocations.',
        interval_definition='Empirical frame quantiles; correlated frames are not independent replicates. Block table retained.'))


if __name__=='__main__':main()
