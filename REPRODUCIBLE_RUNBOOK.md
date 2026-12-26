# Reproducing the numerical results

Use a clean, writable copy for each run. Install the pinned versions in requirements.txt with Python 3.12.10. Run commands from the folder containing this document. For quick checks, follow README.md. The additional steps below start from the supplied numerical tables and do not require downloading experimental observations. The scripts can overwrite tables and figures. Some full calculations take hours or longer on multiple CPU cores. Small floating-point differences can affect changes of event order near ties.

The study concerns straight walls at first yield and imperfect walls in continued deposition. Each row in a contrast fixes geometry and the growth parameters and changes the latent correlation length along the print path. The early and late events have distinct definitions. A draw repeated at a finer time step is the same wall.

## Files and parameters

All tabulations are in results/. The symbol xi denotes the dimensionless stiffness growth rate a, k = 10a, c is the relative strength growth rate, v or V the coefficient of variation, ell the dimensionless correlation length, and s dimensionless strength. The value ell = 0 in tables labels a spatially uniform comparator. The positive lengths span 0.25 to 4. B is the continuous bifurcation height. The files carry the original analysis identifiers. Figure numbers in file names can differ from print numbers.

The 1,920 heights in data/plate_reference.csv are an independent numerical comparison from a quadratic interior-penalty discretization. checks.py regenerates the associated random fields. The file is a frozen benchmark. The comparison solver that produced the heights is outside this release.

The file results/material.csv supplies processed compression metrics and the slope used by the continued-growth calculations. The column data identifies the source records R (Rizzieri et al.) and D2 and D3 (Deetman and Suiker). The downstream analysis starts at this table. See DATASETS_AND_LINKS.csv for attribution. The independent material fields describe stochastic scenarios. Neither the numerical histories nor the matched comparisons measure a first-yield probability in a printing experiment.

To recompute the core onset tables, run pole.py, study.py, checks.py, separation.py, frontiers.py, tail.py, interaction.py, robust.py and verify.py in order with Python. The observation-specific validation workflows are outside this numerical distribution.

## Correlation length at fixed geometry and interaction after first yield

To reproduce Tables S51 and S52 and redraw Figures 4 and 5 from the supplied numerical inputs, run the following commands in the extracted directory.

    python length_series.py

    python tangent_order.py

    python order_replay.py

    python -c "import figures as f; f.envelope(); f.limits()"

These four commands need no extra experimental files. The first two use up to five worker processes. In this study ell changes the persistence of the material field along a fixed print path. The separate schedule comparison in Supplement S4 changes the actual path length.

* In sweep.csv, xi denotes a and ell = 0 codes the separate uniform model, not a zero correlation length. Use the five positive correlation lengths for the field. length_series.csv contains 145 rows. Columns m025 to m4 hold the original equal-odds strengths and repeat025 to repeat4 the repeat with 2,048 fields per setting. At a = 0 both hardening ratios give the same result, so only the c = 0.1 row is retained. The endpoint percentage is 100 times (1 - m4/m025). The s50-to-seq increment in Fig. 4c has a different denominator, 100 times (catch/mode - 1) at one length. The gap column of scope.csv is a height difference at equal odds.

* length_repeat.csv records the seed and simultaneous median limits at all 725 settings. At fixed xi, use matched random inputs across V, ell and c. The repeated computation uses seed 202612240 + k for a = k/10. Its order statistics are indexed from one. steps_separated counts strict non-overlap between consecutive median intervals. These limits measure simulation sampling only.

* stiffness_probe.csv joins face-yield counts and a separate tangent test at the first detected layer. The denominator is 512 per model, including walls without an earlier yield. tangent_order.csv repeats the same cases at 30, 72 and 110 terms. No changes to the 48 material cells. The stiffness penalty is a sensitivity probe.

* order_replay.py reassembles the 30-term stiffness by ten-point integration and scans all completed layers to bifurcation. See tangent_replay.csv and tangent_wall.csv. A blank first_below_B or unstable_at_hit means no eligible hit. inversion_replay.csv uses recorded buckling heights and regenerated fields to compare direct yield heights with the scalar test over six strengths. These are repeated evaluations of common inputs.

* For the independent repeat and tangent check, the length series and displacement-order diagnostics report sensitivities to different inputs. They do not supply an empirical probability of a printed wall yielding first.


## Continued growth, strength brackets and contact

To reproduce Table 4, Figure 8 and Sections S24–S26 from the included upstream tables, use a fresh extraction and run

    python run_o.py

No experimental downloads are needed for this stage alone. The measured compression slope comes from material.csv and the fixed reference strengths from length_series.csv. The scripts do not use wall heights to select parameters. Set WALL_WORK to an empty directory if the default scratch_o is unsuitable. The command retains large arrays for inspection. The contact calculations can occupy many cores for hours. Adjust WALL_WORKERS, PWORK, CAP_WORK, GWORK, SUBWORK, FACTORWORK, COMMON_WORK, END_WORK and CURVEWORK for available CPU and memory. Use python run_o.py --resume only to continue the identical calculation with unchanged code and inputs. Use a new empty directory for sensitivity calculations. Each wall simulated to ground contact retains its own time samples in that directory. The distributed tables give all courses with motion and the terminal events.

### What to reproduce

1. plates_o.py constructs 256 innovations per growth block and evaluates the elastic first-hit tests. growth_o.py condenses the axial tangent and retains the rotations. control_o.py integrates the plate independently on four draws per plate setting and repeats growth on selected controlling strips using the original dense equations. assess_o.py and compare_o.py produce grid_o, directions_o, strengths_o, widths_o, phase_o, interval_o and zone_o. All table names here have the .csv extension. In grid_o the width columns with suffix early record failure to complete the target. In contrast the column lead refers to the elastic face-yield test. An interrupted equilibrium calculation may reflect a numerical stop.

2. capacity_o.py and capacity_tables_o.py test the strength grid and its refinement. For each a, c, V, ell and width, brackets_o gives the exact number of target completions and a bit per wall. In Python use numpy.unpackbits(numpy.frombuffer(bytes.fromhex(row.success_bits), dtype=numpy.uint8)) in draw order. In capacity_o a missing finite upper crossing is stored as inf. The columns prefixed A and B use separate halves and ci uses only the fixed grid. In contrast_o dn and up use disjoint intervals, with endpoints ordered from 0.25 to 4. common_o.py uses a common target at the two endpoints, giving common_o and common_bits_o. right_o.py tests the separate extended grid and the yield-suppressed limit. No open interval is replaced with an extrapolated point.

3. substeps_o.py and increment_o.py change only the course load subdivision at the reference strength. factor_o.py separates the effect of an initial bow from the effect of allowing yield. A value of 78 is the observation limit when no stop was found. Use target completion for comparisons across these branches. difference_o.py uses common draws to form the risk differences and interaction for Table S56. Arrays stored as hexadecimal bytes in substeps_o and factor_o represent one unsigned byte per wall with no bit packing. Stop codes are 0 for reaching the computational window, 1 for a non-positive-definite converged tangent, 2 for a small axial pivot, 3 for a failed rotation elimination, 4 for a trial increment over 3 and 5 for reaching the iteration limit. The fixed-strength completion tests retain these numerical stops.

4. starts_o.py recovers the last equilibria of all 11,136 strips. growth_o.py control cross-checks the counts with the condensed implementation. curves_o.py saves the accepted points of all growth branches and the resistance traces in branch_*.npz, with field names in columns. Each arc or strain trace begins at the last complete self-weight equilibrium. Its continuation parameter is separate from the time coordinate of the deposition calculation.

5. contact_o.py, march_o.py and contact_tables_o.py follow competing strips until ground contact. Base histories have draw = 1 to 96, group = 0 for U or 1, 6, 48 cells for F and s = 1.90 or 2.30. contact_o and episodes_o give the wall and strip-course tables. first is the first interrupted course. In contact_o lag is contact_course minus first. Use disjoint for the comparison of complete sets. changed tests the first indexed winner only. Strips in all CSV files in this stage are zero-based. Add one for printed strip numbers. Time restarts on each strip and course. The history ends at the first contacting course, including ties. There is no simulation of impact, rebound or print cessation by the operator.

6. resolution_o.py compares the band solve against the original example and checks draw 8 at a reduced time cap. ends_o.py retains the quarter-step check and the paired endpoint panel for 96 draws. ends_o and ends_episodes_o use ell, draw, group and s as the wall key. The first 24 draws at s = 2.30 are a subset of this panel. endpoint_o.py computes the paired differences and sign checks for Table S58. The endpoint and original inputs share innovations. They cannot be pooled as independent observations.

7. asynchronous_p.py solves heterogeneous multi-cell strips (all cells and 16 fibres per course without homogenizing multipliers) for independent and partially correlated stiffness and strength fields, writing asynchronous_p.csv for Table S57. Use python figure17_o.py to render article Figure 8 alone. Source files fig11 to fig16 continue to denote supplementary Figures S1 to S6. Run python figure18_o.py for Figure S7, which uses the two separate 768-case panels.

### Reading a time history

The file base_8_1_190.npz, for example, stores the histories for draw 8, width 1, strength 1.90. Prefixes ell025 and ell4 denote the two additional correlation lengths. Each jJ_nN array refers to strip J and course N and has 12 columns in this order.

    elapsed  fill  tip  z  rotation  gap  K  gravity  incoming  U  plastic  damping

Values are nondimensional. Tip displacement is in thicknesses. The column rotation is the maximum absolute rotation. Samples are saved after the first time step, at about 0.5-unit intervals, at first horizontal and at termination. Time marching checks all accepted steps. The episode residual is gravity + incoming + initial_U - U - K - plastic - damping. initial_U, age, relax, pre_plastic, projection and post_plastic are in the episode table. Apply the final projection only when the next episode uses it. The example draw 0 belongs to Section S7 and is separate from the 96-draw panel.

### Within-course yielding and its matched control (Section S25.7)

For a separate replay use the upstream length_series, capacity_o and material tables with Python 3.12. Run these commands from the extracted code folder. A new run overwrites derived tables and plots. Use a new copy to retain the supplied results.

    python asynchronous_p.py

    python paired_p.py

    python control_p.py

    python figure17_o.py

The first script uses ASYNC_WORK threads for the endpoint scans (default 12). On Windows keep the project path short for Numba cache file names. The calculation retains 256 walls from seed 2026122450 + k for stiffness and 2026122490 + k for an independent Gaussian field, where k = 10a. The partial-correlation test is a single setting. The two full sweeps with independent properties use only the endpoints. All fields use the same hardening law, reference strength and completion target per matched comparison. The uniform-stiffness example uses its own homogeneous target.

asynchronous_p gives 60 example and 580 endpoint records. decisions_p adds the 290 course-mean controls to these scans. One row per strength records 256 wall outcomes. Decode success_bits as np.unpackbits(np.frombuffer(bytes.fromhex(text),np.uint8)), preserving leading zeros. Fixed levels are flagged, with adaptive points kept separately in the same table. No imputation is applied. Four independent-field example scans repeat the endpoint sweep exactly. They are not independent replicates. Count each sweep setting once.

bounds_p supplies the brackets in units of s_r, including infinite right limits. pairs_p gives four counts for paired wall outcomes and exact two-sided discordance tests across the family of 435 endpoint comparisons. averages_p aggregates differences using shared innovations for c and V in each a block. control_p compares cell and course-mean brackets. level_p records excess misses in percentage points for each fixed strength, with an empty ratio on the final equally weighted summary row. Its contrast is short minus long, whereas delta in averages_p is long minus short. These are numerical growth checks. Contact histories use proportional fields only.

## Vertical position and scan coverage (Supplement S27)

To reproduce the two additional tables from the supplied files, run:

    python course_support.py

    python scan_cross.py

course_support.py regenerates the primary random fields with the original seeds, recomputes each buckling height and checks the median at the midpoint against sweep.csv. It changes the height used in the local age and pressure terms while holding the plate solution fixed. The columns bottom, mid and top in results/course_support.csv are sample median demands for these vertical locations. The two extreme locations bound the midpoint event demand on these walls under this depth-based strength law.

scan_cross.py counts individual outcomes from brackets_o.csv and decisions_p.csv. The short_open and long_open flags in results/scan_cross.csv refer to the complete scan, including adaptive levels. The last column compares the simultaneous bounds obtained from the fixed levels only. The two tests can classify different series. No wall-test outcome enters these calculations.

## Time-step sensitivity of disjoint strip sets (S26.3)

After run_o.py, run python contact_sets.py. The file results/contact_sets.csv uses one-based strip labels for the set I at the first interruption and the set J at first contact. The raw output arrays use zero-based indexing. The last column replaces one case at a time within the original nominal panel. For a fresh calculation, resolution_o.py obtains the nominal and half-cap comparisons and ends_o.py includes the quarter cap. Article Figure 8 compares numerical search brackets with fixed-grid directions and identifies pairs with an open end. Recreate it with python figure17_o.py after the growth and independent-field tables.

## Independent-field extension (S28 and Figure S8)

Run this block separately from the earlier workflow. It reads the supplied numerical tables length_series.csv, material.csv and decisions_p.csv. It also uses the earlier proportional-field tables for regression tests. No measured failure heights are inputs to this extension. For S28, use a fresh extraction and a new output folder. By default the history folder is named run beside the extracted code folder. The environment variable WALL_R can specify its absolute path. Do not reuse old cached paths with altered parameters. The numerical commands use Python 3.12 and the packages in requirements.txt.

    python onset_r.py
    python iterate_r.py 5
    python run_r.py --draws 0 1 --workers 13 --log block00 --widths 48 1
    python refine_r.py 4
    python adverse_r.py 2
    python delay_r.py 6
    python strict_r.py 13
    python exception_r.py 5
    python run_r.py --draws 0 1 --profiles eighth --widths 1 --indices 144 145 --lengths 4 --workers 1 --log tail
    python audit_r.py --reset
    python summary_r.py --all
    python paired_r.py
    python sensitive_r.py
    python settle_r.py
    python restart_r.py
    python example_r.py
    python figure19_r.py
    python regress_r.py

Indices start at zero, ranges end before the upper limit, and the dynamic block uses only index zero. Run each stage to completion. To resume a stage run the same command. Valid NPZ records are kept. Inspect a matching .err if a case does not finish. An unresolved path is never a contact. retry_r.py runs only cases with an error report and no corresponding NPZ. A complete calculation takes considerable CPU time. Worker counts can be reduced without changing draws. The optional environment variable R_B_WORKERS controls independent onset processes.

- Onset. The random seeds are 202612240+k for E and 2026122590+k for Y, where k=10a. The stiffness control is the repeat in S23. Compare onset_independent_r.csv and onset_series_r.csv, including the order statistics. Five lengths are in increasing order, starting at 0.25 and doubling to 4.
- Growth. The separate seeds are 2026122450+k and 2026122490+k. For each k the same two innovations at each index serve all lengths, c, V and widths. A different fixed reference strength is used in each series, equal to the original proportional-field median at length 1. Files iteration_grid_r.csv, iteration_pairs_r.csv and iteration_totals_r.csv cover all 256 draws. Column draw0 counts completed courses before interruption, so the active course is one higher. The 60-iteration replay reuses the exact 30-iteration result when the limit was never reached. The tight residual replay uses no such shortcut.
- Contact. Files dynamic_grid_r.csv and dynamic_pairs_r.csv give every nominal history and endpoint contrast. first and course are the active interruption and contact courses, respectively. I and J are sets of one-based strip numbers. For tied contacts firsttime stores the minimum local duration for diagnostics, never an order across different clocks. The lag is in courses. The history files store the static summary and terminal records of every active strip episode with subsampled local traces. For each trace the columns are elapsed time, added mass fraction, normalized tip displacement, elevation, rotation, edge gap, kinetic energy, gravity work, incoming kinetic energy, strain energy, plastic loss and damping loss.
- Numerical comparisons. legacy is the nominal profile. h and q halve and quarter the step cap. iter doubles both iteration limits. tol also tightens both solvers' tolerances fourfold. tight combines the latter changes with the half cap. eighth gives a smaller cap for the difficult one-cell path of series 144 at length 4. The post-ramp rule of S26 still applies. The 34 benchmark cases are reported separately from 10 endpoint histories selected for reversal and two unusually delayed histories. See refinement_cases_r.csv, refinement_pairs_r.csv and refinement_totals_r.csv. The full endpoint comparison and three additional interior checks use strict_cases_r.csv, strict_pairs_r.csv and strict_totals_r.csv. Within a profile, audit_r checks the saved work and motion records independently of the solver. balance_totals_r.csv collects bounds and counts. sensitive_paths_r.csv compares the repeated course discrepancies, reversals and unusually delayed paths. A blank cell denotes a numerical setting that was outside the test for that path. Hashes identify a particular saved file. Compare physical columns, since record layouts and floating-point roundoff may differ between platforms or builds.
- Arrest check. If an episode still has kinetic energy above 1e-7 at the end of the 2,405-unit window, repeat that episode from the same incoming state at the smaller post-ramp cap. The episode records its actual cap. This affected one episode of a tol run, in series 144 at length 4, strip 48 on course 53. The discarded run is visible in settle_strip_r.csv. Separate smaller-cap runs of that strip all gave arrest. See min_episode_cap in the audit results.
- Crossed restart. restart_matrix_r.csv holds the four complete incoming states at the end of course 51 in turn, then varies the integration cap for course 52 only. The 16 diagnostic continuations do not count as additional histories.
- Figure S8. The selected example is series 44. Use example_checks_r.csv, example_episodes_r.csv and example_traces_r.csv with onset_series_r.csv. The figure file is fig19. Its strip labels start at one. These paths show a mechanism. They are not independent population replicates. Solver cross-checks and the explicit 48-cell comparison run separately with regress_r.py.

### Cross-setting check of contact order (Supplement S28.6)

Run `python contact_ranges.py` after the summary tables are present. The supplied results also allow this step alone. It takes four input tables (dynamic_grid_r, strict_cases_r, refinement_cases_r and sensitive_paths_r, all CSV), identifies repeated histories by series, length index, width and numerical profile, and verifies that duplicate records agree. Each row in results/contact_ranges.csv compares the longest and shortest paths in one series at one width. The two counts report the number of distinct solver settings available at the two endpoints. The smallest shift is the least observed contact course at the long end minus the greatest at the short end. The largest shift uses the opposite extremes. The flag consistent includes preservation of a tie. The range uses complete histories only. The restart tests within a course are separate. These ranges describe the numerical settings tested, not statistical uncertainty across realizations.

### Stopping codes (Supplement S28.7)

Run python interruption_modes.py to classify all tied initial strips from results/interruption_modes.csv. To regenerate that table, run python interruption_modes.py --run PATH with PATH pointing to the completed WALL_R output directory. The table includes the nominal and combined-refinement paths. The strip and code columns are aligned lists joined by +. Strip numbers start at 1. Code 1 indicates a converged but non-positive-definite tangent, codes 2 and 3 indicate small axial and unusable rotation pivots, code 4 an excessive trial increment, and code 5 the iteration cap. The table retains every code on the first interrupted course. Only draw zero enters the dynamic comparison.

### Matched draws and grid thresholds (Supplement S23, S25, S27 and S28)

Run python compare_strength.py using the distributed observation tables. It checks the stiffness seeds and matching medians across the two 2,048-draw calculations, retains the 1,024-draw sweep separately, and writes results/matched_strength.csv. Its second step counts completions from the individual bit strings, checks the binomial cutoffs, and classifies each pair. Cases where a certified upper endpoint equals the other lower endpoint count as separated because the lower endpoint is excluded. The final calculation uses discordant pairs at the reference strength to test changes in the miss rate. The two tests address different quantities.
