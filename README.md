# Yield and buckling of 3D-printed concrete walls

A longer correlation length lowers the strength at equal odds of first yield and buckling across 145 parameter series. Does the same ordering persist as imperfect walls grow, redistribute load and reach the ground? These calculations distinguish the onset comparison from the subsequent dynamics.

This is the numerical companion to the research manuscript *Spatial correlation shifts the competition between yielding and buckling in 3D-printed concrete walls*, by Lijian Ren. The archive describes simulations, not observed frequencies in repeated printing tests.

**Version 1.0.0** · [Zenodo data and code](https://doi.org/10.5281/zenodo.25643675) · [Numerical runbook](REPRODUCIBLE_RUNBOOK.md) · [External sources](DATASETS_AND_LINKS.csv)

## Check the main results

Use the files in this repository or extract `Wall_computations.zip` into a new writable directory. Run the following commands there with Python 3.12.10. Install from a clean virtual environment. Run the integrity check before any regeneration.

```sh
python verify_distribution.py
python -m pip install -r requirements.txt
python compare_strength.py
python contact_ranges.py
python interruption_modes.py
```

1. Read `results/matched_strength.csv`. For each model, all 145 series have a lower endpoint median at the longest length. Of 580 adjacent decreases, the simultaneous intervals separate 573 with proportional fields and 579 with independent fields at 2,048 draws per setting. The initial 1,024-draw sweep is separate. The script also counts the individual completion bits and checks fixed-grid contrasts.
2. Read `results/contact_ranges.csv`. The 290 short-to-long contrasts cover two widths. The observed range changes in four contrasts. All 290 retain the same direction, including ties, within the settings examined. These ranges quantify solver sensitivity for the simulated paths. Each nominal dynamic setting uses one draw.
3. Read `results/interruption_modes.csv`. Stopping codes distinguish loss of a positive tangent from numerical limits. The first interrupted course and first ground contact are separate events.

## Rebuild from histories

Download both history archives from Zenodo if you need the stored arrays. Only the second one is needed for the classification command. Place the unopened archives beside the extracted code directory.

| Archive | Contents |
| --- | --- |
| `Wall_computations.zip` | Python code, reference heights, derived tables, eight numerical plots, documentation and file hashes |
| `Proportional_histories.zip` | 768 reference or uniform cases, 768 endpoint cases, strip states, continuation branches, controls and sampled motions |
| `Independent_histories.zip` | 2,226 dynamic paths including numerical comparisons, 145 iteration records and 16 CSV files under run/ |

```sh
python interruption_modes.py --run ../Independent_histories.zip
python figures.py
python figure17_o.py
python figure18_o.py
python figure19_r.py
```

The output plots retain their calculation identifiers 1–5 and 17–19. The full regeneration sequence, process counts and output directories are documented in the runbook. Repeated integrations of the same wall are numerical checks. The records do not cover motion after the first ground contact.

## Layer-height comparison

The file `results/scan_age_summary.csv` gives 54 aggregated tests on readings by S. Andersen (2025), [Layer heights during 3D mortar print](https://doi.org/10.17632/ttv58c9435.1), CC BY 4.0. These tests vary the depth offset, the allowance for an unrecorded course and the clock origin. An empty maximum means that there were no eligible pairs. The tests diagnose a joint set of assumptions. A rise alone cannot identify irreversible yield.

To check the counts, download the three numeric files from the linked provider and save them in a separate folder using the names below. Their file identifiers and SHA-256 values fix the order. Run `python check_layer_heights.py PATH_TO_DIRECTORY` from the code folder.

- `layers1` — file `82de5758-e3ee-4740-934f-287c30c59d2e`, SHA-256 `231859b0654baa7c4f6de1d1ea256a31dcb1e7377f26fee1539fc1b79ca159b4`
- `layers2` — file `deb05007-3bb9-49c8-9640-95aad6571222`, SHA-256 `1754e6e900482a19af47ab6331288aa497fc0f073d5199b800d83829bdf6acca`
- `layers3` — file `baa7a8cd-ef06-46c2-87b1-9d5ffe2fb33a`, SHA-256 `d911e25256780fb267248d825418fd9d83163237796b1065bfce3b6b3ace0357`

## Scope and attribution

This distribution focuses on the numerical comparisons. DATASETS_AND_LINKS.csv lists the external sources. Their photographs, full sensor records, publications and manually transcribed observation tables are excluded. The transformed compression metrics in `results/material.csv` are derived from Rizzieri et al. and Deetman and Suiker under CC BY 4.0. Their original data remain with their respective providers. The parameter sweeps compare prescribed scenarios without fitting to observed wall collapse.

Cite the versioned Zenodo record for the numerical data and code.

> Ren, L. (2026). Yield and buckling of 3D-printed concrete walls under spatially correlated material variation (Version 1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25643675

See [LICENSE](LICENSE) for the software and [DATA_LICENSE.md](DATA_LICENSE.md) for the data, graphics and attribution requirements.
