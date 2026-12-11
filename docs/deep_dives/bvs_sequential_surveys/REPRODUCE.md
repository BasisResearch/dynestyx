# Reproducing the deep dive "Before the first survey"

The notebook `bvs_sequential_surveys.ipynb` in this folder is committed with its
outputs. The Dynestyx documentation does not execute notebooks
(`mkdocs-jupyter: execute: false`), so the page builds without any data. To
re-run it, generate the derived files locally as below.

## 1. Inputs

| Input | Source | Access |
|---|---|---|
| ISSP 2020 Environment IV, ZA7650 v2.0.0 | GESIS, https://doi.org/10.4232/1.14153 | Free registration; not redistributable |
| CIS study 3391, Encuesta Social General Española 2023 (ESGE) / Medioambiente (III) (ISSP) | Centro de Investigaciones Sociológicas, https://www.cis.es | Open reuse with attribution |
| Ruokamo et al. (2022), model 2 coefficients and base rate | https://doi.org/10.1016/j.jclepro.2022.134720 | Typed in the notebook (Section 3) |

## 2. Steps

1. Download ZA7650 v2.0.0 (`ZA7650_v2-0-0.dta`) from GESIS and the CIS 3391
   microdata from the CIS data bank.
2. Run the estimation steps of the original implementation (not part of this
   pull request), which produce the posterior draws of the 16 ISSP country
   networks (`target_networks.pkl`) and of the CIS 3391 network
   (`cis_joint_posterior.pkl`).
3. Export the derived files:

   ~~~
   python -m bn.export_deep_dive_data --tag _v3 --cell-counts ES --small-source FI \
       --original-summary transport_output/joint_validation_summary_v3.json \
       --validation-summary transport_output/dynestyx_validation_summary_v3_small_cross_2_outcomes.json \
       --out deep_dive_review/deep_dive_data
   ~~~

   This writes nine files and `MANIFEST.json` with their SHA-256. The notebook
   checks every file against the manifest before using it.
4. Check that the functions copied into `bvs_model.py` are identical to the
   original ones: `python -m bn.check_deep_dive_helpers` (expected output:
   "31 functions and 10 constants identical").
5. Put `bvs_model.py` and `deep_dive_data/` next to the notebook and run
   `jupyter nbconvert --to notebook --execute bvs_sequential_surveys.ipynb`.

## 3. Files

| File | SHA-256 (first 8) | Distributed with the PR |
|---|---|---|
| `bvs_sequential_surveys.ipynb` (executed) | e3734a3f | Yes |
| `bvs_model.py` | a1570189 | Yes |
| `scripts/export_deep_dive_data.py` | 4bc9187a | Yes, for reference: it imports modules of the original implementation and does not run on its own |
| `scripts/check_deep_dive_helpers.py` | 12b3cc96 | Yes, for reference, as above |
| `issp_country_estimates.csv` | 0b918c35 | Redistributable; not in this pull request |
| `issp_small_source_fits.csv` | a1b99536 | Redistributable; not in this pull request |
| `issp_observed.csv` | 1ac05512 | Redistributable; not in this pull request |
| `cis3391_projection.npz` | e2455e94 | Redistributable; not in this pull request |
| `hierarchical_transport.json` | fe0c7668 | Redistributable; not in this pull request |
| `original_validation_summary.json` | f3621d61 | Redistributable; not in this pull request |
| `dynestyx_validation_summary_v3_small_cross_2_outcomes.json` | 3bd18711 | Redistributable; not in this pull request |
| `issp_target_networks.npz` | 3c38e5b3 | Pending confirmation by GESIS; not in this pull request |
| `issp_cell_counts_ES.csv` | 160f9238 | No (GESIS terms): generated locally |
| ZA7650 microdata | – | No |

The derived data files are not part of this pull request; where the
redistributable ones will be hosted, at a fixed version with these SHA-256, is
to be agreed with the maintainers.

## 4. Versions used for the outputs shown

Python 3.12.12, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, JAX 0.12.1, jaxlib
0.12.1, NumPyro 0.22.0, cuthbert 0.1.3, Dynestyx 0.9.0 (commit 750ea634).

## 5. References

- Gilks and Berzuini (2001), https://doi.org/10.1111/1467-9868.00280
- Martins, Gonçalves and Galletti (2024), https://doi.org/10.48550/arXiv.2402.17915
- Ruokamo, Räisänen and Kauppi (2022), https://doi.org/10.1016/j.jclepro.2022.134720
- Regulation (EU) 2025/40, http://data.europa.eu/eli/reg/2025/40/oj
- ISSP Research Group (2023), ZA7650 v2.0.0, https://doi.org/10.4232/1.14153
- CIS (2023), Estudio 3391, https://www.cis.es
