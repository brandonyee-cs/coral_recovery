# Data

No data are stored in this repository. The analysis reads three public datasets from `data/public/`:

- Global coral-bleaching database (van Woesik and Kratochwill 2022): `global_bleaching_environmental.csv` from BCO-DMO, https://www.bco-dmo.org/dataset/773466
- Reef Check survey table (Johnson et al. 2022): `RC_ERG_SST_DHW_Pop_MPA.csv` from Zenodo record 7029064
- Maui colony tracking (McCarthy et al. 2024): `All_sites_bleaching_by_genet.csv` from Zenodo record 10966510

The Kaneohe Bay survey file used in the paper is not included and is not redistributed here. The scripts that read it (`code/common.py`, `code/audit_splits.py`, `code/final_table.py` for the bay rows, `code/learner_dependence.py`, `code/bay_extra.py`, `code/bay_within_paired.py`, `code/colony_transition.py`, `code/cell_tasks.py`, `code/forecast_diff.py`, `code/ceiling_table.py`, `code/profile_stats.py`, `code/null_check.py`, `code/nulls.py`) need that file at `data/bleaching.csv`. The survey is that of Yadav et al. (2023, Frontiers in Marine Science 10:1108365); requests for the data should go to its authors.
