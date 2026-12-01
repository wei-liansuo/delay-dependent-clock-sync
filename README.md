# Clock Synchronization with Delay-Dependent Reception

This repository provides the reconstructed experiment code for studying selection bias and clock tracking when a packet's reception probability depends on its delay. It includes simulation generators, six clock controllers, calibration and transfer experiments, trace benchmarks, tests, and scripts for regenerating numerical tables and figures. Seeds, stream assignments, and model settings are defined in the runners and recorded in the generated manifests.

## Setup and tests

The reported runs used Python 3.14 with the versions in `reconstruction/requirements-lock.txt`. From the repository root, create and activate a virtual environment before installing dependencies.

```sh
python -m venv .venv
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, use `source .venv/bin/activate`.

```sh
python -m pip install -r reconstruction/requirements-lock.txt
python -m pytest -q reconstruction/tests
```

The tests run on generated or in-memory inputs. `reconstruction/requirements.txt` lists the direct dependencies for environments that need a different version set.

## Reproduce the experiments

Set both `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` to `1` before starting workers to limit thread contention. Run the commands in order from a fresh checkout. Adjust the worker counts for your machine. Run timing commands after the parallel jobs finish. The first run compiles Numba kernels and measured latencies depend on the host.

```sh
cd reconstruction
python -m array_rebuild.run all --workers 6
python -m array_rebuild.diagnostics
python -m array_rebuild.traces all
python -m array_rebuild.performance
python -m array_rebuild.verify_replay
python -m array_rebuild.audit
python -m array_rebuild.convergence_budget
python -m array_rebuild.report
python -m array_rebuild.audit
python -m array_rebuild.round2 all --workers 6
python -m array_rebuild.round2_network --workers 4
python -m array_rebuild.round2_latency
python -m array_rebuild.round2_report
python -m array_rebuild.round2_audit
cd ..
python revision_support/frozen_validation.py --workers 6
python revision_support/prepare_evidence.py
```

For an initial simulation run, `python -m array_rebuild.run theory --workers 2` from `reconstruction` generates the reception-selection tables before the more expensive closed-loop experiments. The main comparison selects controller settings on eight validation seeds and evaluates them on 40 separate test seeds over five profiles. Fitted methods use independent calibration records matched to each profile's initial link conditions. The separate frozen-source evaluation holds the nominal model and controller fixed when changing the test distribution.

## Outputs and external data

The simulation and wired benchmark write manifests, reports, and per-seed or per-trace outputs to `reconstruction/results/`. The longer calibration and perturbation experiments write to `reconstruction/results/round2/`. The frozen-source and blackout experiments write to `revision_support/validation/`. The figure and table generator writes to `revision_support/build/`.

The trace runner downloads SLATE-PTP v1, checks the published MD5, and records a local SHA-256. The data are distributed by the dataset authors under CC BY 4.0. The wired evaluation uses chronological holdouts and causal pairing of directional timestamp messages. The network replay uses measured disturbances with simulated oscillators and topologies. [SLATE-PTP v1 dataset](https://doi.org/10.5281/zenodo.21770838) · [Dataset descriptor](https://doi.org/10.1016/j.dib.2026.113183)
