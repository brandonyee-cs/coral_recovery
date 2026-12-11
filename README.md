# Random-split scores and site transfer in coral bleaching surveys

Code and aggregate results for the paper of the same name (Brandon Yee). It audits random-split evaluation of coral bleaching models in one bay survey and three public coral datasets, and provides a small module, `clusterceiling`, that reports a leave-one-out recall benchmark, repeated-profile statistics and the loss between random and held-out folds.

- `clusterceiling/`: the module (about 80 lines) and `tests_cc/` (7 tests; `python -m pytest tests_cc`).
- `code/`: the analysis scripts. Each script's docstring states its design; run from the repository root.
- `results/`: aggregate outputs (JSON, CSV and a few logs) that the paper's numbers are taken from. No record-level data.
- `data/README.md`: where to download the public datasets. The bay survey file is not included.

```
pip install -r requirements.txt
python -m pytest tests_cc
```

The earlier pipeline that this repository used to hold (random-split models of a "recovery" label) is on the `legacy` branch. Its reported accuracy comes from a random split of records whose covariates are constant within each site visit, and it should not be read as evidence of predictive skill; see the paper.
