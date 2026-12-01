"""Independent recomputation of selected generated/calibrated/controlled results."""
import json
import numpy as np
import pandas as pd
from .model import Generator,generate,records
from .hmm import fit
from .control import evaluate
from .run import OUT,model_cached,dump,theory_task


def main():
    cfg=Generator(c=.5);old,_=model_cached(2000,cfg,20000)
    new=fit(*records(generate(2000,20000,cfg)))
    discrepancies={k:float(np.max(abs(getattr(old,k)-getattr(new,k)))) for k in ['P','q','mu','var','initial']}
    assert max(discrepancies.values())<1e-10
    cfg=Generator();model,_=model_cached(3000,cfg,20000)
    settings=json.loads((OUT/'core_settings.json').read_text())
    kp,sd=settings['joint_imm']
    metrics=evaluate(generate(3000,20000,cfg,stream=1),model,'joint_imm',kp,sd)
    rows=pd.read_csv(OUT/'core_seedwise.csv')
    row=rows[(rows.seed==3000)&(rows.profile=='stationary_c3')&(rows.method=='joint_imm')].iloc[0]
    diff=abs(metrics['rmse']-row.rmse)
    assert diff<1e-12
    original=pd.read_csv(OUT/'theory_seedwise.csv').query('seed==100').set_index('c')
    rerun=pd.DataFrame(theory_task(100)).set_index('c')
    theory_diff=float(np.max(abs(original.exact_contrast-rerun.exact_contrast)))
    assert theory_diff<1e-12
    result=dict(status='VERIFIED_FOR_NEW_IMPLEMENTATION',historical_identity_verified=False,
                hmm_parameter_max_absolute_errors=discrepancies,clock_rmse_absolute_error=diff,
                theory_contrast_max_absolute_error=theory_diff,
                scope='Recomputed from deterministic inputs without loading fitted HMM for fit check; original historical code remains unavailable.')
    dump(OUT/'replay_verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
