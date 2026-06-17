# PACR: Parameter-Optimized AC Power Flow Restoration for DCOPF

DC-optimal power flow warm-start pipeline with custom AC power flow solvers and IFT-based parameter optimization.

---

## Pipeline Stages

### `Complete_Pipeline_DCbase_ACbase/`

| Script | Stage | What it does |
|---|---|---|
| `1_Load_Pert_DCOPF.jl` | DCOPF | Perturbs loads (Gaussian on Pd, random power factor on Qd), solves DCOPF via PowerModels.jl/Ipopt across multiple perturbation levels. Outputs per-bus setpoints and voltage warm-start guesses. |
| `2_ACOPF_pert_pd_qd.jl` | ACOPF | Re-solves the same perturbed loads as a full nonconvex ACOPF — the ground-truth target for stage 4. |

### `Complete_Pipeline_DCbase_ACprincipled/`

| Script | Stage | What it does |
|---|---|---|
| `3_DCOPF_custom_ACPF_*.py` | ACPF | Four ACPF engine configurations (see below). Each warm-starts from stage 1's DCOPF setpoints and runs a custom Newton-Raphson AC power flow. |
| `4_ACPF_Parameter_Optimizer_v3.py` | Optimizer | Trains voltage setpoints and/or participation factors via IFT (Implicit Function Theorem) gradients so the ACPF output tracks the stage 2 ACOPF ground truth. Uses Adam with L1 loss. |

---

## ACPF Configurations

The four `3_*` scripts differ in two independent choices:

**Distributed slack** — how the DC→AC generation mismatch is redistributed across generators:

| | Reserve-based (`RDIST`) | Equal-capped (`EQCDIST`) |
|---|---|---|
| Allocation | Proportional to generator headroom (softplus + softmax) | Equal share up to each generator's capacity cap |
| Differentiable | Yes (smooth sigmoid weighting) | Yes (smooth sigmoid weighting) |

**PV/PQ voltage switching** — how generators enforce voltage setpoints vs reactive power limits:

| | Smooth (`_smooth`) | Discrete (`_DISCPV`) |
|---|---|---|
| Switching | Continuous sigmoid transition between PV and PQ mode | Hard switch when Q-limit is hit |
| Differentiable | Yes — IFT gradient is valid everywhere | No — gradient is undefined at the switch point |

The four combinations:

| File | Slack | Q-V control |
|---|---|---|
| `3_DCOPF_custom_ACPF_RDIST.py` | Reserve-based | Smooth sigmoid |
| `3_DCOPF_custom_ACPF_EQCDIST.py` | Equal-capped | Smooth sigmoid |
| `3_DCOPF_custom_ACPF_RDIST_DISCPV.py` | Reserve-based | Discrete switching |
| `3_DCOPF_custom_ACPF_EQCDIST_DISCPV.py` | Equal-capped | Discrete switching |

Only the two smooth variants (RDIST, EQCDIST) are supported as training engines in the parameter optimizer, since the IFT gradient requires F(x,p) = 0 to be differentiable everywhere.

---

## Case Data

- `1_MData_seq/` — MATPOWER `.m` case files (input to Julia stages)
- `1_MDATA_22/` — pandapower JSON case files (input to Python stages)
