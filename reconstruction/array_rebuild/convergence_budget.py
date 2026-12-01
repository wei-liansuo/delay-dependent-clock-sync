"""Post-hoc diagnostic only: preserve 60-iteration primary fits, extend to 300."""
import json
import numpy as np
import pandas as pd
from .run import OUT,dump,frame
from .model import Generator,generate,records
from .hmm import Fit,fit,fit_mixture
from .control import evaluate


def main():
    audit=pd.read_csv(OUT/'fit_diagnostics.csv');targets=audit[audit.selected&~audit.converged]
    results=[]
    for row in targets.itertuples():
        d=json.loads((OUT/'fits'/row.file).read_text());spec=d['spec'];cfg=Generator(**spec['cfg'])
        stored=d[row.model]
        old=Fit(*(np.array(stored[k]) for k in ['P','q','mu','var','initial']),stored['starts'],stored['selected'])
        tr=generate(spec['seed'],spec['n'],cfg);rec,y=records(tr)
        fn=fit if row.model=='hmm' else fit_mixture
        new=fn(rec,y,max_iter=300)
        oldll=old.starts[old.selected]['loglikelihood'][-1]
        newll=new.starts[new.selected]['loglikelihood'][-1]
        method='joint_imm' if row.model=='hmm' else 'learned_pdf_gmm_kf'
        setting_path=OUT/'core_settings.json' if cfg.scenario=='nominal' else OUT/'misspec'/f'{cfg.scenario}_settings.json'
        settings=json.loads(setting_path.read_text())
        kp,sd=settings[method]
        test=generate(spec['seed'],20000,cfg,stream=1)
        oldmetric=evaluate(test,old,method,kp,sd);newmetric=evaluate(test,new,method,kp,sd)
        result=dict(seed=spec['seed'],n=spec['n'],scenario=cfg.scenario,pbb=cfg.pbb,model=row.model,
                    converged_300=new.starts[new.selected]['converged'],iterations_300=new.starts[new.selected]['iterations'],
                    ll_gain_per_attempt=(newll-oldll)/spec['n'],
                    contrast_60=float(old.mu[1]-old.mu[0]),contrast_300=float(new.mu[1]-new.mu[0]),
                    diagnostic_rmse_60=oldmetric['rmse'],diagnostic_rmse_300=newmetric['rmse'])
        results.append(result)
        dump(OUT/'convergence_budget'/row.file.replace('.json',f'_{row.model}.json'),new.to_dict())
    frame(OUT/'convergence_budget.csv',results)
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':main()
