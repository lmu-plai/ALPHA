# ALPHA

The official implementation of paper "ALPHA: Active Learning with PAC-Bayesian Theory for Android Malware Detection" [(pdf)](https://www.plai.ifi.lmu.de/publications/asiaccs26-alpha.pdf)

Authors: Yaomengxi Han*, Yunru Wang*, Debarghya Ghoshdastidar, Johannes Kinder

*: Equal contributions in alphabetical order. 

**Citation:**
```bibtex
@inproceedings{asiaccs26-alpha,
  author      = {Yaomengxi Han and Yunru Wang and Debarghya Ghoshdastidar and Johannes Kinder},
  title       = {ALPHA: Active Learning with PAC-Bayesian Theory for Android Malware Detection},
  booktitle   = {Proc. 21st ACM ASIA Conf. Computer and Commun. Security (AsiaCCS)},
  publisher   = {ACM},
  year        = {2026},
  note        = {To appear},
}
```

## Repository Layout

- `alpha/`: reusable ALPHA core.
- `experiments/`: refactored experiment runner and validation tuner.
- `hcc_wrappers/`: small HCC compatibility wrappers used by the new runner.
- `hcc_original/`: copy of the HCC code from `wagner-group/active-learning`, used for baseline reproduction and compatibility. See `THIRD_PARTY.md`.
- `*.sh`: dataset/feature-specific launch scripts.
- `nohup_logs/`: generated runtime logs.
- `alpha_refactor_runs/`: generated ALPHA summaries and checkpoints.
- `baseline_work/`, `baseline_results/`: generated baseline work/output dirs.

## Environment

Install runtime dependencies:

```bash
pip install -r requirements.txt
```

## Data

By default, scripts read data from:

```bash
data/
```

Override this with:

```bash
export DATA_ROOT=/path/to/data
```

The expected dataset names are the ones used by the scripts, for example
`gen_androzoo_drebin_org`, `gen_apigraph_drebin`, and
`gen_apigraph_drebin_year`.

## Running ALPHA

Run scripts from the repository root.

AndroZoo, encoded features:

```bash
bash alpha_androzoo.sh
```

AndroZoo, raw features:

```bash
bash alpha_androzoo_raw.sh
```

APIGraph:

```bash
bash alpha_apigraph.sh
bash alpha_apigraph_raw.sh
```

APIGraph-year:

```bash
bash alpha_apigraph_year.sh
bash alpha_apigraph_year_raw.sh
```

Set `BEST_RATIO=-1` to run validation tuning before the test-window loop:

```bash
BEST_RATIO=-1 bash alpha_apigraph_year.sh
```

### Key ALPHA Parameters

Some parameter values in the launch scripts are provided as runnable defaults during debugging and thus may differ from the exact settings reported in the paper; for reproduction, please follow the paper settings, for example for `PCADIM`.

The launch scripts expose the most common settings as environment variables or
positional arguments. Environment variables are usually clearer:

```bash
COUNT=100 BEST_RATIO=0.6 SEED=7 GPU=1 bash alpha_androzoo.sh
```

- `COUNT`: monthly labeling budget. This is the total number of samples ALPHA
  can request per test window. Default: `50`.
- `BEST_RATIO`: fraction of the budget assigned to OOS selection before
  disagreement selection. For example, `BEST_RATIO=0.4` with `COUNT=50` uses
  about 20 OOS samples and 30 disagreement samples. Set `BEST_RATIO=-1` to tune
  the ratio on validation windows before running test windows.
- `RATIO_GRID`: comma-separated candidates used when `BEST_RATIO=-1`. Default:
  `0.0,0.2,0.4,0.6,0.8,1.0`.
- `TUNE_WORKERS`: number of parallel validation tuning workers. Default: `1`.
- `CRITERION`: evaluation criterion passed through to the runner, usually
  `pre` or `post`. Default: `pre`.
- `SEED`: random seed for sampling, model training, and selection. Default:
  `153`.
- `GPU`: CUDA device id exported through `CUDA_VISIBLE_DEVICES`. Default: `0`.
- `DATA_ROOT`: dataset root. Default: `data`; override with
  `DATA_ROOT=/path/to/data`.
- `NUM_NEIGHBORS`: neighbor count used by the diversity/reweighting component.
  Default: `5`.

The encoded launchers, such as `alpha_androzoo.sh`, train/load the encoder and
run ALPHA in encoded feature space. The raw launchers, such as
`alpha_androzoo_raw.sh`, skip encoder retraining and use raw drebin features for
the SVM classifier. 



## Running Baselines

HCC baselines call `hcc_original/relabel.py`.

```bash
bash baseline_hcc_androzoo.sh
bash baseline_hcc_apigraph.sh
bash baseline_hcc_apigraph_year.sh
```

SVM uncertainty baselines also use `hcc_original/`:

```bash
bash baseline_svm_unc_androzoo.sh
bash baseline_svm_unc_androzoo_raw.sh
bash baseline_svm_unc_apigraph.sh
bash baseline_svm_unc_apigraph_raw.sh
bash baseline_svm_unc_apigraph_year.sh
bash baseline_svm_unc_apigraph_year_raw.sh
```


## Outputs

ALPHA runs write JSON summaries and checkpoints under:

```bash
alpha_refactor_runs/
```

Logs are written under:

```bash
nohup_logs/
```

Baseline scripts write temporary work dirs and CSV outputs under:

```bash
baseline_work/
baseline_results/
```

These directories are generated artifacts and are ignored by git.



## Notes

The ALPHA core components (three stages) live in `alpha/`; dataset loading, model setup,
monthly runs, and validation tuning live in `experiments/`.

The files in `hcc_wrappers/` are compatibility code for ALPHA using HCC pipelines. They are not a replacement for the upstream HCC code.

Parts of this artifact were refactored with assistance from AI coding tools and reviewed by the authors.
