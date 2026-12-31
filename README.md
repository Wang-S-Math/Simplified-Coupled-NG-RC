# Simplified Coupled NG-RC (SCNG-RC) — reproduction code

Code, data and result dumps for the manuscript *"A simplified coupled
next-generation reservoir computer for the prediction of networks of coupled
oscillators"*.  Every number, table and figure in the paper can be regenerated
from this repository, and the comparison against the library of reference [40]
can be inspected as a **two-commit code history** (defect → fix) rather than as
a claim (see [The CNG-RC library defect](#the-cng-rc-library-defect)).

Everything is in English.  The reference-[40] comparison code under `legacy/`
is a faithful English translation of the original (Chinese-commented) source;
its class and function names were translated, but a few local variable names
are left in the original pinyin so that the translation stays traceable to the
published code it reproduces.

---

## Repository layout

```
.
├── README.md               this file
├── requirements.txt        numpy / scipy / matplotlib
├── scngrc/                 the clean re-implementation of the SCNG-RC pipeline
│   ├── core.py             dynamics, delay embedding, feature masks, ridge solve, rollout
│   ├── exp.py              batched rollouts, the feature-set ladder, data loading
│   └── pipe.py             fit → select-λ-on-validation → report-test protocol
├── data/                   coupled-Lorenz networks: trajectory + adjacency matrix
│   ├── llzc7.npz           (N = 7, 10, 20, 50)   arr_0 = W (N×N), arr_1 = traj (50000×3N for N=7,10,20; 42000×150 for N=50)
│   ├── llzc10.npz          NOTE: llzc100.npz (N = 100, 101 MB) exceeds the 100 MB
│   ├── llzc20.npz          Git limit; it is published as a Release asset:
│   └── llzc50.npz          https://github.com/Wang-S-Math/Simplified-Coupled-NG-RC/releases/tag/dataset-n100
│                           or regenerate it with scripts/make_n100.py.
├── scripts/                one driver per experiment (161 scripts, see below)
├── results/                JSON / npz dumps and console logs the manuscript
│   │                       numbers are read from (360 files; the raised-cap,
│   │                        Kuramoto, screened and scope-perturbation
│   │                        artifacts are listed in §4b)
│   └── trainscale/         per-method training-time measurements
├── figures/                PDF of every figure produced for the manuscript
│                           (18 are \includegraphics'd by the manuscript; the kept
│                            extras are earlier variants: fig04/05, fig18/19,
│                            fig15/16 without `_oos`, the N=7 `_oos` panel,
│                            and fig20_lyap)
└── legacy/                 English translation of the reference-[40] code,
    │                       at its *fixed* commit (its parent cad0058 is the defect)
    ├── ngrc_lib/           utils / next_gen_rc / validpt / lorenz
    ├── coupled_lorenz_vps_time.py            N = 7 / 10 / 20, six-method VPS + timing
    ├── fifty_oscillators_six_methods.py      N = 50, six-method VPS + timing
    ├── seven_node_size_scaling.py            N = 7 size scaling
    ├── degree_p2_vs_p3.py                     degree p = 2 vs p = 3
    └── network_inference*.py                  structure-inference drivers
```

The four drivers `coupled_lorenz_vps_time.py` and `fifty_oscillators_six_methods.py`
are the reference-[40] comparison as originally run.  `legacy/` is checked out at
its **fixed** commit; the defective state it was translated from is the *parent*
commit `cad0058`, and the CNG-RC cross-term fix is commit `cffdf14` (see below).

---

## Environment

```
python -m pip install -r requirements.txt
```

Numbers were produced with CPython 3.13, numpy 2.5.5, scipy 1.18.1,
matplotlib 3.9.4.  Any recent versions reproduce them; the ridge solves are
exact (no iterative solver whose tolerance would move the answer).

**Threading note.**  The ridge solves are exact, but every reported VPS comes
from a closed-loop rollout of a chaotic system: BLAS threading perturbs only the
last bits of the assembled readout, which a 3000-step rollout amplifies into a
horizon shift of tens of steps.  Every dump in `results/` was produced with a
single-threaded BLAS — set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` — and the timing runs use the same
setting.  Re-running a driver in that environment reproduces its dump bit-for-bit;
multi-threaded runs give statistically equivalent but not bit-identical horizons.

---

## Data format

`data/llzcN.npz` stores two arrays:

| key     | shape        | meaning                                                          |
|---------|--------------|------------------------------------------------------------------|
| `arr_0` | `(N, N)`     | adjacency `W`, `w_ij = 1` ⇔ node *j drives node i*; directed, binary |
| `arr_1` | `(50000, 3N)` for N=7,10,20; `(42000, 150)` for N=50 | trajectory, RK4 with `dt_int = 0.0025`, sampled at `dt = 0.01` |

Model: `du_i/dt = f(u_i) + ε Σ_j w_ij Γ (u_j − u_i)`, Lorenz `f` with
`(10, 28, 8/3)`, diffusive coupling on the `y` component, `ε = 0.30`.
Data are stored **unscaled**; the division by `ceil(max+1)` happens inside
`scngrc.exp.load_repo`, so the stored file is model-exact.

Realised mean in-degrees of the four deposited networks are
**1.86 / 2.90 / 2.80 / 3.02** at `N = 7 / 10 / 20 / 50` — the in-degree stays
bounded as `N` grows, which is the hypothesis behind the O(N) cost claim.

---

## The CNG-RC library defect

The library of reference [40] is meant to build, for node *i*, the **complete
local polynomial** on the target block plus its in-neighbour blocks.  With
`L = 9(1+M)` lagged coordinates (`k = 3` delays × 3 state dimensions, `M`
in-neighbours), a complete quadratic has `L + L(L+1)/2 + 1` terms.

The comparison code as published instead assembled, per in-neighbour `j`, only

* `u_j` (linear), `u_j·u_j` (own quadratic) and `u_i·u_j` (target × neighbour)

and **omitted the cross terms `u_j·u_j'` between two distinct
in-neighbours** (`j ≠ j'`).  This is not visible at `M = 1` (there are no
neighbour pairs) but bites from `M = 2` onward:

| in-degree `M` | as published | complete local poly. | missing |
|:-------------:|:------------:|:--------------------:|:-------:|
| 1 | 190 | 190 | 0 |
| 2 | **325** | **406** | **81** |
| 3 | **460** | **703** | **243** |

So CNG-RC, as coded, built a *smaller* library than the complete local polynomial
its description specifies — the baseline was not the library it is meant to be.
The headline result (SCNG-RC reaches the complete library's horizon with far fewer
features) does not rest on CNG-RC and is unaffected; the baseline was corrected so
the comparison uses the complete library.

**How to audit this in the git history:**

```bash
git log --oneline -- legacy/         # exactly two commits touch legacy/
git show cffdf14 -- legacy/          # the FIX commit: adds the u_j·u_j' block
```

* The **parent** commit is the English translation of the published
  reference-[40] code, at the defective state — `coupled_lorenz_vps_time.py`
  and `fifty_oscillators_six_methods.py` build `325` / `460` features.
* The **fix** commit appends, in both files and on both the *fit* side and the
  *rollout* side, the missing `Σ_{j<j'} u_j ⊗ u_j'` columns and adds the term
  `num_nei·(num_nei−1)/2 · n_cross_nei` to the feature-count formula.  The
  original column order is otherwise untouched, so
  `git show cffdf14 -- legacy/` is exactly the recovered cross terms — nothing else.
* In `scngrc/core.py`, `index_pairs(..., mask=...)` exposes the ladder side by
  side: `"...local_nn"` is the reference-[40] (defective) mask — annotated
  *"as coded in ref.[40]: no neighbour-neighbour"* — and `"full"` is the
  complete local polynomial.  Diff the two masks to see the same 81-feature
  gap from the clean re-implementation.

---

## Reproducing the manuscript, in order

Run drivers from the repository root.  Each prints progress and writes a JSON
under `results/` (its default; no `cd` into `results/` is needed).  Times are
single-thread estimates on the reference 128 GB machine; the whole suite is a
few hours, most of it in the `N = 50` runs.

### 1. Main four-scale benchmark (Figs. 4–6, Tables of §IV.B–C)

```bash
OMP_NUM_THREADS=1 python scripts/redraw_all.py          # N = 7/10/20 ladder + VPS/time -> results/redraw_vps_N.json, ~15 min total
OMP_NUM_THREADS=1 python scripts/redraw_protocol.py 7 10 20 50   # all four Fig. 5 panels under the baseline protocol (10 000-sample fitting block, 20 test starts, 19 penalties) -> results/redraw_vps_N_protocol.json
OMP_NUM_THREADS=1 python scripts/run_n50_full.py        # N = 50, all eight methods (dual/kernel form), ~1–2 h, needs the N=50 net
OMP_NUM_THREADS=1 python scripts/retrain_scope_vps.py 7 10 20 50   # restate the VPS fields of redraw_vps_N.json under the fitting-block normaliser (scale = np.std(Xtr)), timing fields untouched
python scripts/draw_data_figs.py                         # renders fig04/05/06-14/08/15/16 from results/
```

### 2. Ablations (§IV.B)

```bash
python scripts/run_ablation_unified.py                   # unified ablation matrix, N = 7
python scripts/run_ablation_curves.py                     # one-step-error curves at fixed horizons (two degrading regimes)
python scripts/run_ps2.py ; python scripts/run_ps3.py     # library-degree ladder (p = 2 vs p = 3)
python scripts/run_p2p3_cap1000.py                        # Table V / Fig. 4 (fig08_p2p3.pdf) p=2 vs p=3 cap-extension check -> results/p2p3_cap1000.json, results/p2p3_curves.json
python scripts/run_families.py ; python scripts/run_families_ng.py   # Table X coupling rows (auxiliary nbr_sq/tanh controls included)
python scripts/run_fam_cubic.py ; python scripts/run_fam_cubic_p3extra.py   # cubic family, p = 3 rows
```

The baseline protocol uses a 600-step rollout window for both validation (17
common starts) and test rollouts (Table I, first row). In the polynomial-degree
experiment only (Table V), several small penalties drive the 600-step
validation rollouts to the end of their window, so penalty selection and the
first eighteen of the twenty test starts use a 1,000-step window (15 common
validation starts); the last two test starts keep the 600-step baseline
window. Equation (17) defines VPS as the number of consecutive valid
prediction steps before the normalised error first exceeds the prescribed
threshold $\delta=0.5$; if no crossing occurs within the rollout window $H$,
VPS is recorded as $H$, matching the shipped implementations in
`scngrc/exp.py` (`vps_multi`) and `scngrc/core.py` (`vps`).
`run_p2p3_cap1000.py` reproduces Table V (384.0 [320.0, 404.75] for $p=2$ at
$\lambda=3.16\times10^{-8}$ and 506.0 [452.0, 537.0] for $p=3$ at
$\lambda=1.0\times10^{-9}$) and `figures/fig08_p2p3.pdf` under the unified
fitting-block rescaling and the validation-selected penalties; per-start VPS
lists are stored in `results/p2p3_cap1000.json`.  Run it single-threaded: the
small-penalty Gram matrices are ill-conditioned, and multi-threaded BLAS
shifts the validation argmax within the flat tail of the curve.

### 3. Structure inference and its robustness (§IV.F)

```bash
python scripts/run_infer.py ; python scripts/run_infer2.py          # inference matrices (N=7/10) + noise/short-data robustness (E8b)
python scripts/run_infer_scope_final.py                             # three-axis scope probe (Rössler / coupling / topology)
python scripts/run_infer_topo.py                                        # inference on ER / WS / BA topologies
python scripts/run_sindy_infer.py                                     # E9a: SINDy (STLSQ) topology baseline -> the SINDy row of tab:basecomp
python scripts/run_te_fullstate.py                                    # E9b: transfer entropy with no y-component restriction -> results/te_fullstate.json
python scripts/run_auc_bootstrap.py                                   # E9e: node-bootstrap 95% CIs on every tab:basecomp AUC (post-processing of the stored score matrices)
python scripts/make_infer_fig_oos.py                                # renders fig15_*_oos (and an older fig16_*_oos, superseded by make_figs_zw.py below) from results/infer*.json
python scripts/make_figs_zw.py                                      # Fig. 9 candidate graphs (ROC / row-mean / K*) + fig21 K-sweep curves for the Granger-inspired score -> figures/fig16_infer_N10_oos.pdf, figures/fig21_infer_threshold_vps.pdf
python scripts/run_infer_n20n50_r276.py                             # tab:inferlarge rows: the tab:inferfpr estimator re-run at N = 20/50 -> results/infer_table_n20n50.json
python scripts/run_infer_insample_r278.py                           # its "in sample" diagnostic rows: same estimator on the training-fit score G_in, FPR ladder + cover-all cut-offs -> results/infer_table_insample.json
```

`run_sindy_infer.py` builds the SINDy dictionary `[1, x, quad(x)]` (constant +
linear + all degree-2 monomials), fits each target block with STLSQ
(threshold-and-refit, τ chosen on the validation block) and scores an edge
`i←j` by the L2 norm of the coefficients on the dictionary columns that touch
node `j`; `run_auc_bootstrap.py` resamples whole *nodes* (not lone ordered
pairs) so the CI reflects which oscillators were drawn — it is pure
post-processing of the `S` matrices that `run_infer.py`, `run_base_best.py`,
`run_te_fullstate.py` and `run_sindy_infer.py` store.

### 3b. Supplementary checks (tab:solvers, tab:ks, tab:infer-quality)

```bash
OMP_NUM_THREADS=1 python scripts/run_solver_compare.py 7            # ridge vs LASSO vs OMP vs elastic-net on one library -> results/solver_compare_n7_*.json
OMP_NUM_THREADS=1 python scripts/run_solver_compare.py 10           # same at N = 10
python scripts/check_solver_conv.py                                 # selected-penalty FISTA vs exact coordinate descent (LASSO, elastic net) -> results/solver_conv_selected.json
python scripts/run_solver_n10_consistency.py                        # E9c: resolve the ridge N=10 row of tab:solvers -> results/solver_n10_consistency.json
python scripts/run_ks_stepfix.py                                     # audit of tab:ks: closed-loop rollout honouring the delay step -> results/ks_stepfix_full.json
python scripts/run_trainlength.py                                    # E9d: horizon vs the NUMBER of training samples (N=7) -> results/trainlength_n7.json
python scripts/run_infer_quality_asym.py                             # tab:infer-quality: short fitting blocks and observation noise at N = 7 -> results/infer_quality_asym.json
```

`run_solver_compare.py` answers "does a sparse readout buy a longer horizon?":
ridge, LASSO (FISTA, checked against an exact cyclic-descent solve), OMP and
elastic-net all fit the *same* library under the main protocol, so the only
thing that varies is the solver.  The elastic net minimises
$\lambda(|W|_1+\tfrac{\alpha}{2}|W|_2^2)$ with the bias column exempt from both
penalties, and $\lambda_{\mathrm{reg,max}}$ is taken over predictor columns only;
`check_solver_conv.py` re-solves the validation-selected penalties by exact cyclic
coordinate descent and stores the comparison in `results/solver_conv_selected.json`.
The sparse rows do not beat ridge on the horizon, which is why the manuscript keeps ridge.  `run_solver_n10_consistency.py`
re-derives the one row where two stored dumps disagreed by half a λ grid step
(339.5 vs 342.5 at `N = 10`), and `run_ks_stepfix.py` re-runs the `tab:ks`
delay-basis sweep with the closed-loop rollout honouring the integer delay step.
`run_trainlength.py` fixes the network and protocol of `tab:ablation` and only
shortens the *fit block* (`2{,}000 / 5{,}000 / 10{,}000` samples) — the horizon
barely moves, so the method is not data-starved at the record lengths used here.
`run_infer_quality_asym.py` produces the rows of `tab:infer-quality`: the
baseline (`full`), fitting blocks cut to 5 000 and 2 000 samples (each with
its own fitting-block rescaling scalar $C=\lceil\max_{\mathrm{fit}}+1\rceil$),
and i.i.d. observation noise of 1/5/10% added to the whole record before
splitting.  Besides SCNG-RC and ACNG-RC it evaluates the three canonical
ZCNG-RC / JCNG-RC draws of `run_ablation_unified.py`, so the short-data and
noise columns are matched to Table IV.

### 4. Generality checks (§IV.D–E)

```bash
python scripts/run_rossler.py ; python scripts/run_rossler_ladder2.py   # Rössler network
python scripts/run_extras.py                                          # E6/E7/E9/E10: Lyapunov spectrum, k-s sweep, second oscillator, observation noise -> results/{lyap,ks,systems,noise}.json
python scripts/run_kuramoto.py                                          # phase oscillators (ambient cubic)
python scripts/run_topo_full.py ; python scripts/run_topo_vps.py        # ER / small-world / BA
python scripts/run_attractor.py                                         # attractor-dimension / Lyapunov checks; Table XIII uses the baseline Δt=0.02 (3 000 steps ≈ sixty Lyapunov times)
python scripts/run_lyap_model.py          # Lyapunov spectrum of the learned closed-loop map -> results/lyap_model.json
python scripts/make_fig_lyap_overlay.py   # fig20 overlay (learned vs true spectrum) from lyap_model.json + ks.json
```

Reproduction note for Table XIII (`run_attractor.py`).  The three reported
growth values (1.07, 1.19, 0.98) are unchanged by the first-crossing fix in
`growth()` (r480): the separation series is monotone in all three runs, so
the old `good.sum()` slice and the new `flatnonzero` truncation select the
same fit window.  The 3 000-step closed-loop summaries (std error, mean
shift, Wasserstein, PSD correlation, GP dimension) are chaotic time
averages: an ulp-level change in the floating-point environment (BLAS build
or thread count) re-decorrelates the twenty rollouts after about sixty
Lyapunov times and moves these summaries in the second decimal, while the
selected penalty, the survival rate and every qualitative conclusion are
stable.  `results/attractor.json` stores the values from the single-threaded
environment that generated the manuscript tables.

### 4b. Raised-cap reruns, Kuramoto chain and the screened library (§IV.D–F)

The experiments whose best starts had been censored by the 3000-step rollout
cap were rerun with the cap raised above the observed horizons, so no test
start is truncated.  These drivers back Tables X, XI, XII and XV, the
synchronised-regimes paragraph of §IV.D and Fig. 7.  Each writes its own
dump under `results/`; the earlier dumps are left untouched.

```bash
# raised-cap reruns
python scripts/run_epssweep_cap3000.py 0.30     # one eps per run -> results/epssweep_cap3000_0.30.json; summary: epssweep_cap3000.json
python scripts/make_fig_validity_cap3000.py     # -> figures/fig17_validity.pdf
python scripts/run_rossler_cap6000.py           # -> results/rossler_cap6000.json (+ _0.02 / _0.05 shards; superseded by the fitnorm rerun below)
python scripts/run_rossler_cap6000_fitnorm.py   # Table XI (current values): same rerun with the input rescaling taken over the FITTING block only -> results/rossler_cap6000_fitnorm.json
python scripts/run_families_cap1200.py          # -> results/families_cap1200_{lin,quad_self,tanh,tgt_nbr}.json (tanh auxiliary)
python scripts/run_tgt_strength_cap1200.py      # -> results/tgt_nbr_strength_cap1200.json
python scripts/run_ws7_cap5000.py               # -> results/topo_ws7_cap5000.json  (WS N = 7 control dump; see note below)
python scripts/check_ws7_extend.py              # -> results/topo_ws7_extended.json (identical-split window extension for the quoted N = 7 WS record)
python scripts/run_noise_cap1500.py             # -> results/noise_cap1500.json

# §IV.D synchronised regimes: the two evidence dumps quoted in the prose
python scripts/run_ps_cap1200.py                # -> results/ps_tiers_cap1200.json
python scripts/run_ps_transverse.py             # -> results/ps_transverse_gamma21.json
```

`ps_tiers_cap1200.json` holds the VPS mean / median / IQR `[q1,q3]` of the four
feature tiers at ε = 1 / 3 / 8 on the γ₂₁ network, with the order parameter and
synchronisation error of each record; `ps_transverse_gamma21.json` holds the
transverse Lyapunov exponent and order parameter at ε = 0.3 / 1 / 3 / 8.
`run_ps_transverse.py` measures the γ₂₁ rows separately because
`results/ps.json` stores the laplacian block of `run_ps2.py`.

One note on the small-world and Erd\H{o}s--R\'enyi numbers quoted in
§IV.D.1.  The reported medians at N = 7, 20, 50 and 100 are $1\,373.0$,
$1\,130.0$, $613.0$ and $697.0$ for the small-world graphs (directed ring
lattice with four in-neighbours per node; each edge source is resampled
independently with probability 0.1, self-loops excluded, duplicate edges
merged), and $909.0$, $779.0$, $801.0$ and $815.5$ for
Erd\H{o}s--R\'enyi graphs with expected mean in-degree two
(range $779.0$--$909.0$; $3.63$~s at N = 100).  They are the `vps_med` entries of
`results/topo_full.json` (keys `N_ws` and `N_er2`; fit / validation / test =
12 000 / 3 600 / 10 400 samples, cap 3 000).  Only the N = 7 small-world
entry records a start at the cap (one, lambda = 1e-9); the others have none.
`scripts/check_ws7_extend.py` re-integrates that record with a
10 000-step window on the same fit and validation split and the same twenty
test starts: the prefix reproduces the original trajectory point for point,
the capped start records a VPS of 4 177 (its first threshold crossing falls
at step 4 178), and the median and interquartile range are unchanged
(`results/topo_ws7_extended.json`).  The raised-cap dump
`results/topo_ws7_cap5000.json` from `run_ws7_cap5000.py` uses a different
split (12 000 / 6 000 / 8 000) and cap and is kept only as a control; its
value must not be mixed with the reported one.

The published Kuramoto rows of Table XI come from one driver only,
`scripts/run_kuramoto_mean.py` (see §5b below and the note at the end of this
section).  The drivers below are auxiliary: they extend that axis with the
topology, scope, design-rank and negative-control records, they share
`run_kuramoto.py`'s record and the `cc_sets` construction of
`run_kuramoto_graph.py`, and some of them keep the earlier λ-selection
convention (validation-window std), so their self-check constants differ
slightly from the published entries and they must not be used to regenerate
the table:

```bash
python scripts/run_kuramoto_uniform_scope.py    # -> results/infer_scope_kuro_uniform.json (auxiliary scope record)
python scripts/run_kuramoto_final.py            # -> results/kuramoto_final.json (auxiliary; earlier λ-selection convention, see its header)
python scripts/run_kuramoto_zj.py               # -> results/kuramoto_zj.json
python scripts/run_kuramoto_graph.py            # -> results/kuramoto_graph.json
python scripts/check_kuramoto_dt05.py           # -> results/kuramoto_zj_dt05.json
python scripts/check_kuramoto_ranks.py          # -> results/kuramoto_ranks.json (per-node design ranks, T2/T3)
python scripts/check_kuramoto_rms.py            # stdout only: RMS(coupling)/RMS(natural frequency) of Sec. III.A
python scripts/run_rawphase_control.py          # -> results/rawphase_control.json (auxiliary unwrapped-phase negative control)
```

`check_kuramoto_rms.py` recomputes the single dynamical quantity quoted in Sec. III.A --
the RMS magnitude of the coupling term relative to the RMS natural frequency -- on
the same two records as Table XI (21.49% at dt = 0.02, 21.41% at dt = 0.05; the text
rounds this to approximately 21.5%).  It fits nothing and writes no file.

`kuramoto_ranks.json` holds the per-node feature counts and numerical ranks of
the T2 and T3 designs at ε = 0.20 (rank 55/54/55 at nodes 0, 4, 5 for T2 and
65 for T3, against 93–94 elsewhere); these are supplementary diagnostics,
not quoted in the manuscript text.

The `scope_screened` family backs the two all-neighbour ("permissive") and
self-check channels behind the scope table `tab:inferscope`: for every row it
recomputes the true-library and all-neighbour VPS in one round and asserts
agreement with the archived reference (<1e-6), which is what makes the
permissive column same-round comparable with the true column.  Its
`--only=` / `--seeds=` flags select row / seed shards (run from the repository
root so `--out=results/...` resolves correctly); `collect_screened.py` folds
the dump and its shards into one record per (case, seed), writing
`results/scope_screened_merged.json` (the provenance `_src` field is stored
repo-relative).  `run_scope_screened_ext.py` adds the later seeds of the cheap
rows to the same channel, and `run_scope_scr_auc.py` back-fills the screening
AUC of those extended rows without repeating any fit or rollout:

```bash
python scripts/run_scope_screened.py                                          # -> results/scope_screened.json
python scripts/run_scope_screened.py --out=results/scope_scr_graph.json --only=ba7,dense7
python scripts/run_scope_screened_ext.py                                      # -> results/scope_scr_ext.json
python scripts/run_scope_scr_auc.py                                           # fills the "auc" field in scope_scr_ext.json
python scripts/collect_screened.py                                             # -> results/scope_screened_merged.json
```

The constructive +2 / −2 perturbation rows of `tab:inferscope` (ZCNG adds two
uniformly drawn non-edges, JCNG drops two uniformly drawn true edges — no
score, no threshold) come from `run_scope_zj_r274.py`, one driver call per row
shard, and `collect_zj_r274.py` folds the shards into the per-seed table view
the manuscript's horizon columns are read from:

```bash
python scripts/run_scope_zj_r274.py                       # all rows, own seeds -> results/scope_zj_<case>.json
python scripts/run_scope_zj_r274.py --rows=ba7,dense7     # row sharding (parallel-safe)
python scripts/run_scope_zj_r274.py --rows=fam_cubic_p3 --seeds=1
python scripts/collect_zj_r274.py                         # -> results/scope_zj_table.json + console retention
```

Each of the three seed columns in Table XIV is an independent trajectory
integration carrying its own perturbation draw (RNG seed `2740 + seed`); it is
not an average over the three independent topology perturbations used by default
elsewhere in the manuscript, exactly as the table caption states.

`check_topo_graphs.py` audits the two graph constructions the manuscript draws
— the regular floor((N−1)/2)-in-degree dense block of Table IX and the
Bernoulli(0.6) / BA scope graphs of §IV.F.1 — and writes
`results/tab_topo_graph_check.json`, pinning the edge counts the captions
quote (21/180/1200/4900; 25; 10).

### 5. External baselines (PCMCI / TE / LASSO) and timings

```bash
OMP_NUM_THREADS=1 python scripts/run_base_best.py        # unified-tuning baseline config -> results/base_best.json
OMP_NUM_THREADS=1 python scripts/run_base_table.py       # baseline comparison table (Table XVII, §IV.F.3 baselines)
OMP_NUM_THREADS=1 python scripts/timing.py               # per-method training times (Table III / Fig. 6); min over 3 runs (build, Gram) / 5 runs (solve)
OMP_NUM_THREADS=1 python scripts/timing_spread.py        # separate timing-variability pass at N = 7: 3 runs (build, Gram) + 10 runs (solve), mean +- std -> results/timing_spread7.json
```

### 5b. Inference-chain drivers and the Table XI mean track (§IV.F)

The revision-round drivers for the score matrices, the six global rankings and
the Table XVII entries are shipped as standalone scripts; they import each
other by name and write into `results/`:

```bash
python scripts/run_zw_scores.py          # raw / row-centred pairwise prediction-error score matrices -> results/zw_scores.json, zw_scores_val.json
python scripts/run_zw_improved.py        # centred score on the validation block
python scripts/run_sweep_zw.py ; python scripts/run_sweep_zw_improved.py   # raw / centred top-K rankings quoted in Table XVII
python scripts/run_infer_sweep_vps.py    # exhaustive top-K sweeps, N = 7/10 -> results/infer_sweep_vps.json
python scripts/run_infer20.py                                   # criterion scores at N = 20 (same rule as run_infer.py) -> results/infer_extra.json
python scripts/run_infer_n20_scores.py                            # TE / SINDy score matrices at N = 20 -> results/n20_scores.json
python scripts/run_infer_sweep_n20.py criterion,te,sindy,kcov    # N = 20 grid (results/infer_sweep_n20.json); kcov adds the exact first-coverage graphs
python scripts/run_zw2025_repro.py ; python scripts/run_zw_aux.py ; python scripts/run_zj_table_r274.py
python scripts/run_r308_merge_ci.py ; python scripts/run_r308_ci20.py            # node-bootstrap CIs -> results/r308_*.json
python scripts/run_r311_base20.py ; python scripts/run_r311_base20_timing.py    # N = 20 PCMCI / LASSO screening and clean timing
python scripts/run_r311_sweep_baselines.py   # six rankings at N = 7/10/20 -> results/r311_sweep_baselines_N*.json
python scripts/analyze_r311.py ; python scripts/analyze_infer_sweep.py         # table assembly and sweep summaries
```

`run_infer_sweep_vps.py` also supplies the criterion rows behind the
minimum-improvement diagnostic of §IV.F.2 (a candidate is kept only if its
validation error improves on the self-only predictor by tau_0 in
{0, 0.001, 0.005, 0.01}: all true edges are retained at N = 7, four or five
are missed at N = 10 (median VPS 82.0--84.5), and thirteen or fourteen
are missed at N = 20 (median VPS 54.5--60.0).

`run_zj_table_r274.py` owns the `evaluate_dec8` protocol used by every sweep;
`zw_scores*.json`, `n20_scores.json`, `infer_sweep_*.json`, `r308_*.json`,
`r311_*.json` and the matching `log_*.txt` are the dumps from which the
manuscript's AUC/CI, K*, K_cov and VPS columns are read.

Table XI reports the median over test starts on both halves.  Its Rössler half is
`results/rossler_cap6000_fitnorm.json` (fitting-block rescaling and the
fitting-block `scale` in `vps_multi`, where `median` is the reported median and
`vps` is the mean), and its Kuramoto half is
`results/kuramoto_mean.json`, produced by `scripts/run_kuramoto_mean.py`; both
drivers pin BLAS to one thread before importing numpy.  The Kuramoto phase
velocities are bilinear in the lifted (cos, sin) variables and the lifted
vector field is cubic, so the quadratic library is only a low-order polynomial
approximation.

The unwrapped-phase negative control (`11.5`, `3.0` and `5.0` steps for
LCNG-RC / SCNG-RC / CNG-RC, design condition number about `2e19`) was reported
in an earlier version of Sec. IV.D.2; neither the current manuscript nor the
response letter quotes it, and `results/rawphase_control.json` from
`scripts/run_rawphase_control.py` still backs those values.  The condition
number and the largest
quadratic feature are fitting-block quantities (span 2.06--280.49 on the fitting
block, 2.06--446.60 over the whole record, feature maximum 7.9e4 on the fitting
block against 2.0e5 over the record), which is why the prose quotes the fitting
block only; the horizons are medians over the 20 test starts and are identical
under both lambda-selection conventions the driver computes.

### 6. Regenerate / obtain the N = 100 dataset (Release asset)

```bash
python scripts/make_n100.py        # writes data/llzc100.npz (101 MB), prints self-checks
# or download the published file instead of regenerating:
#   https://github.com/Wang-S-Math/Simplified-Coupled-NG-RC/releases/download/dataset-n100/llzc100.npz
```

`figures/` already contains the rendered PDFs.  `draw_data_figs.py`,
`make_new_figs.py`, `make_fig19_full.py`, `make_infer_fig_oos.py`,
`make_figs_zw.py` and `make_fig_lyap_overlay.py` rebuild them from
`results/`.  The three schematic figures (fig01–03) come from
`draw_schematics.py` and need no data.  The eight VPS / timing panels
(fig06/07/09/10/11/12/13/14) are the single-column versions used by the
manuscript, without per-panel legends; `redraw_narrow.py` renders them
(`draw_data_figs.py` with `narrow=True, legend=False`) together with the two
shared legends `fig_shared_legend_vps.pdf` and `fig_shared_legend_time.pdf`.
Calling `draw_data_figs.py` without arguments instead renders the wide
full-text-width variants with the legend inside each panel.

---

## Figure → script map

| fig | script producing it | needs |
|-----|---------------------|-------|
| fig01–03 | `draw_schematics.py` | — |
| fig04 errheat, fig05 true-pred, fig15/16 infer | `draw_data_figs.py` | `results/redraw_vps_N.json`, `results/infer.json` |
| fig08 p2/p3 (Fig. 4) | `run_p2p3_cap1000.py` + `draw_data_figs.py` (`fig_p2p3`) | `results/p2p3_curves.json` (median over 20 test starts, unified fitting-block rescaling, 1,000-step window for the first eighteen test starts, 600 for the last two), `results/p2p3_cap1000.json` (validation-selected penalties `3.16e-8` / `1.0e-9` and per-start `vps_list`) |
| fig06/09/11/13 VPS(N), fig07/10/12/14 time(N), shared legends | `redraw_narrow.py` (calls `draw_data_figs.py` with `narrow=True, legend=False`, then `legend_vps()` / `legend_time()`; the four VPS panels via `redraw_protocol.py`, `run_n50_full.py`, `retrain_scope_vps.py`) | `results/redraw_vps_N_protocol.json`, `results/timing_N.json`; wide variants via `draw_data_figs.py` |
| fig15 `*_oos` (kept extra) | `make_infer_fig_oos.py` | `results/infer*.json` |
| fig16 `*_oos` (Fig. 9: ROC / row-mean / $K^*$ panels), fig21 K-sweep | `make_figs_zw.py` | `results/zw_scores.json`, `results/infer_sweep_zw{,_improved}.json`, `results/infer_sweep_vps.json` |
| fig17 (validity boundary) | `make_fig_validity_cap3000.py` | `results/epssweep_cap3000.json` |
| fig18/19 (Rössler, topology) | `make_new_figs.py`, `make_fig19_full.py` | `results/*.json` |
| fig20 overlay (two panels: true spectra, learned-vs-true at ε=0.3) | `make_fig_lyap_overlay.py` | `results/lyap_model.json`, `results/ks.json` |

---

## Notes on faithfulness

* `scngrc/` is a clean re-implementation written for the validation-selection
  protocol (λ chosen on a held-out validation block, out-of-sample inference); `legacy/` is the
  reference-[40] code kept as-is except for the two English-ification passes and
  the CNG-RC fix.  The two are cross-checked to agree on identical feature
  layouts (`core.index_pairs` vs. the legacy assembly).
* Random seeds are fixed (`np.random.seed(42)` in the legacy drivers, explicit
  RNG seeds in `scngrc/pipe.py`), so re-runs are bit-reproducible modulo BLAS.
* All four panels of Fig. 5 are drawn from `results/redraw_vps_N_protocol.json`
  (baseline protocol: 10 000-sample fitting block, twenty test starts,
  nineteen penalties; medians and interquartile ranges) rather than from
  `redraw_vps_N.json`; the timing panels of Fig. 6 use the 10 000-sample
  baseline fitting block.  The maxima quoted in §IV.C are the baseline-protocol values (for
  example SCNG-RC 322.5 [266.25, 382.75] and CNG-RC 333.0 [261.75, 371.25] at N=20; the stored
  `ladder_N20.json` dump gives 297.2 [252.0, 366.75] for CNG-RC, differing because
  of the conditioning of the ridge solve at the selected penalty).
* `results/` holds dumps regenerated by the published drivers, not copies of
  intermediate working files.  For instance `redraw_vps_20.json` and
  `redraw_vps_50.json` include the `ACNG-RC` / `NG-RC` method keys, and no
  raised-cap rerun overwrites them: every such rerun writes a new, separately
  named dump.
* The permissive-library paragraph of §IV.F was condensed into the two-sentence
  lead-in of Table XVI (now in §IV.F.2); the table data come from the same
  drivers, and no reported number was changed.
* The baseline test rollout cap is 600 steps (Table I, first row).  The
  polynomial-degree experiment (Table V) departs from the baseline: 15
  validation starts with a 1,000-step validation window; the first eighteen
  test starts use a 1,000-step window and the last two retain the 600-step
  window; the validation-selected penalties are 3.16e-8 (p=2) and 1.0e-9
  (p=3).  The rollout cap was raised for the experiments listed in §4b.  Diagnostic sweeps superseded by the threshold-free
  rewrite of Table XVI (VCS / score-λ / threshold-sweep) and print-only table
  summarisers are deliberately not shipped: nothing in the current manuscript
  is computed from them.
* Two controls of the earlier draft were removed from the manuscript during
  revision: the saturating (`tanh`) coupling row of Table X and the
  α-interpolation scan of §IV.B. Their drivers (`run_families*.py`,
  `run_families_ng.py`, `run_alpha_cap1500.py`), the shared `run_alpha.py`
  helper and the corresponding dumps remain in the tree as auxiliary material
  only; nothing reported in the current manuscript is computed from them. The
  non-redundant Kuramoto dictionary (`run_kuramoto_pruned.py`,
  `results/kuramoto_pruned.json`) is likewise an auxiliary control no longer
  used in §IV.D.3.
