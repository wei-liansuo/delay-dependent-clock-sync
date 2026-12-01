"""Warm, serial calibration and full-loop cost measurements on this host."""
import json
import time
import numpy as np
from .model import Generator,generate,records
from .hmm import fit,fit_mixture
from .run import OUT,dump,frame,runtime


def main():
    rec,y=records(generate(8000,20000,Generator()))
    fit(rec,y);fit_mixture(rec,y) # compile/warm both before isolated timings
    rows=[]
    for name,fn in [('hmm',fit),('received_gmm',fit_mixture)]:
        for repeat in range(5):
            start=time.perf_counter();model=fn(rec,y);elapsed=time.perf_counter()-start
            rows.append(dict(model=name,repeat=repeat,calibration_attempts=len(y),seconds=elapsed,
                             selected_converged=model.starts[model.selected]['converged']))
    frame(OUT/'calibration_runtime.csv',rows)
    runtime()
    print('Serial calibration and online batch timing finished.')


if __name__=='__main__':main()
