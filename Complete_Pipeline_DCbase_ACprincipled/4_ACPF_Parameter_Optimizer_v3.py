"""
ACPF Parameter Optimizer 
============================
Optimizes voltage setpoints and participation factors for a smooth distributed-slack ACPF using
proper IFT (Implicit Function Theorem) gradients.

Engine: acpf_engine.py (shared Newton-Raphson solver).
  The `acpf_variant` constructor parameter selects the *driver behaviour*
  (RDIST = reserve-based slack warm-states, EQCDIST = equal-capped slack
  warm-states). Both variants use smooth_q_control + smooth_capped_equal, so
  F(x,p) = 0 is differentiable everywhere and the same IFT math applies.
  The *_DISCPV variants (discrete PV/PQ switching) are NOT supported as
  training engines.

IFT derivation
--------------
  F(x, p) = 0  at convergence x*(p).
  dx*/dp = -J^{-1} dF/dp
  Adjoint: lambda = J^{-T} (dL/dx)^T
  dL/dp  = -lambda^T dF/dp

  For v_sp_i:
    dF_Q_k / d(v_sp_i) = (q_max-q_min)*q_steep*sigma*(1-sigma)  [only k==bus_i]
    Gradient sign fix: dL/dx from Pg uses -J_P rows (not +J_P rows).

  Smooth Jacobian:
    The calc_jacobian call includes capped_equal_slack=True, smooth_capped_equal=True,
    giving a smooth distributed-slack column (marginal_vec from sigmoid weighting).
    This makes the Jacobian well-conditioned everywhere.

  Participation factors (alpha_g / beta_g):
    With capped-equal slack, per-generator participation is determined by headroom,
    not by the softmax participation factors.  optimize_alpha_g defaults to False.
"""

import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
import pandapower as pp
import warnings
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
import acpf_engine as _eng

warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_VALID_VARIANTS = {"RDIST", "EQCDIST"}

logger.info("ACPF engine loaded from acpf_engine.py")


# ===========================================================================
class ACPFParameterOptimizer:
    """
    Optimizes voltage setpoints and participation factors using IFT gradients through the fully-differentiable
    smooth Jacobian.
    """

    def __init__(
        self,
        case_name: str,
        script_dir: str,
        *,
        perturb_range: str = "15_percent",
        vm_method: str = "from_case",
        acpf_variant: str = "RDIST",
        train_frac: float = 0.8,
        batch_size: int = 32,
        max_iter: int = 100,
        w_P: float = 0.5,
        w_V: float = 1.0,
        w_reg: float = 1e-4,
        q_steepness: float = 50.0,
        q_tolerance: float = 0.001,
        slack_steepness: float = 200.0,
        optimize_v_sp: bool = True,
        optimize_alpha_g: bool = False,
        v_sp_bounds: tuple = (0.95, 1.05),
        use_sparse_solve: bool = True,
        adam_lr: float = 5e-4,
    ):
        self.case_name        = case_name
        self.script_dir       = script_dir
        self.perturb_range    = perturb_range
        self.vm_method        = vm_method
        if acpf_variant not in _VALID_VARIANTS:
            raise ValueError(f"acpf_variant must be one of {_VALID_VARIANTS}, got '{acpf_variant}'")
        self.acpf_variant     = acpf_variant
        self._eng             = _eng
        self.train_frac       = train_frac
        self.batch_size       = batch_size
        self.max_iter         = max_iter
        self.w_P              = w_P
        self.w_V              = w_V
        self.w_reg            = w_reg
        self.q_steepness      = q_steepness
        self.q_tolerance      = q_tolerance
        self.slack_steepness  = slack_steepness
        self.optimize_v_sp    = optimize_v_sp
        self.optimize_alpha_g = optimize_alpha_g
        self.v_sp_bounds      = v_sp_bounds
        self.use_sparse_solve = use_sparse_solve
        self.adam_lr          = adam_lr

        self._obj_log = []

        self._load_network()
        self._load_dcopf_scenarios()
        self._load_acpf_warm_states()
        self._load_acopf_targets()
        self._init_params()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_network(self):
        # ACbase folder holds DCOPF_* and ACOPF_* output directories
        root_dir  = os.path.join(os.path.dirname(self.script_dir), "Complete_Pipeline_DCbase_ACbase")
        # pandapower JSON lives in the ACprincipled sibling 1_MDATA_22 folder
        json_path = os.path.join(self.script_dir, "1_MDATA_22", f"{self.case_name}.json")
        self.network  = pp.from_json(json_path)
        self.n_buses  = len(self.network.bus)
        self.root_dir = root_dir

        self.pv_gen_buses = sorted(self.network.gen["bus"].tolist())
        self.n_pv = len(self.pv_gen_buses)

        self.slack_bus = None
        if hasattr(self.network, "ext_grid") and len(self.network.ext_grid) > 0:
            self.slack_bus = int(self.network.ext_grid["bus"].iloc[0])

        all_gen = set(self.network.gen["bus"].tolist())
        if self.slack_bus is not None:
            all_gen.add(self.slack_bus)
        self.all_gen_buses = all_gen

        logger.info(
            f"[{self.case_name}] n_buses={self.n_buses}, n_pv={self.n_pv}, "
            f"slack_bus={self.slack_bus}"
        )

    def _load_dcopf_scenarios(self):
        dcopf_folder = os.path.join(
            self.root_dir,
            f"DCOPF_{self.case_name}_{self.perturb_range}_{self.vm_method}",
        )
        self.dcopf_folder = dcopf_folder
        with open(os.path.join(dcopf_folder, "all_samples.json")) as f:
            raw = json.load(f)

        self.pd_perturbed = np.array(raw["pd_perturbed"], dtype=float)
        self.qd_perturbed = np.array(raw["qd_perturbed"], dtype=float)
        self.va_dcopf     = np.array(raw["va"],           dtype=float)
        self.vm_dcopf     = np.array(raw["vm"],           dtype=float)
        self.pg_dcopf     = np.array(raw["pg"],           dtype=float)
        self.n_scenarios  = len(self.pd_perturbed) // self.n_buses
        logger.info(f"[{self.case_name}] {self.n_scenarios} DCOPF scenarios loaded")

    def _load_acpf_warm_states(self):
        """
        Load converged Vm and theta from a previous 3_DCOPF_custom_ACPF_* run.
        Used as warm starts during optimization so each ACPF forward pass
        converges quickly near the pre-trained operating point.
        Falls back to DCOPF voltages if the file is not found.
        """
        variant_suffix = self.acpf_variant.lower()
        candidates = [
            os.path.join(self.dcopf_folder, f"custom_acpf_results_{variant_suffix}.json"),
            os.path.join(self.dcopf_folder, "custom_acpf_results_rdist.json"),
            os.path.join(self.dcopf_folder, "custom_acpf_results.json"),
        ]
        acpf_file = next((p for p in candidates if os.path.exists(p)), None)

        n, b = self.n_scenarios, self.n_buses
        self.vm_warm  = self.vm_dcopf.reshape(n, b).copy()
        self.va_warm  = self.va_dcopf.reshape(n, b).copy()
        self.pg_warm  = self.pg_dcopf.reshape(n, b).copy()

        if acpf_file is None:
            logger.info(f"[{self.case_name}] No ACPF warm-state file found; using DCOPF voltages")
            return

        try:
            with open(acpf_file) as f:
                data = json.load(f)
            loops = data.get("AugmentedResults", [])
            for loop_idx, records in enumerate(loops):
                if loop_idx >= n or not records:
                    continue
                for rec in records:
                    bus = int(rec["bus"])
                    if 0 <= bus < b:
                        self.vm_warm[loop_idx, bus] = float(rec.get("vmag_pu",  self.vm_warm[loop_idx, bus]))
                        self.va_warm[loop_idx, bus] = float(rec.get("delta_rad", self.va_warm[loop_idx, bus]))
                        self.pg_warm[loop_idx, bus] = float(rec.get("Pg_pu",     self.pg_warm[loop_idx, bus]))
            logger.info(f"[{self.case_name}] ACPF warm states loaded from {os.path.basename(acpf_file)}")
        except Exception as exc:
            logger.warning(f"[{self.case_name}] Could not load ACPF warm states: {exc}; using DCOPF fallback")

    def _load_acopf_targets(self):
        """Load ACOPF reference Vm and Pg from the Julia 2_ACOPF output JSON."""
        candidates = [
            os.path.join(self.root_dir, f"ACOPF_{self.case_name}_{self.perturb_range}", "acopf_results.json"),
            os.path.join(self.root_dir, f"ACOPF_{self.case_name}_0_percent",            "acopf_results.json"),
        ]
        acopf_file = next((p for p in candidates if os.path.exists(p)), None)
        if acopf_file is None:
            raise FileNotFoundError(
                f"ACOPF results not found for {self.case_name}/{self.perturb_range}. "
                f"Checked: {candidates}"
            )

        with open(acopf_file) as f:
            raw = json.load(f)

        sample_data: dict = {}
        for entry in raw:
            s   = entry["Sample"]
            bid = entry["BusID"] - 1    # Julia 1-based -> Python 0-based
            if s not in sample_data:
                sample_data[s] = {"Pg": np.zeros(self.n_buses), "Vm": np.zeros(self.n_buses)}
            if 0 <= bid < self.n_buses:
                sample_data[s]["Pg"][bid] = entry["Pg"]
                sample_data[s]["Vm"][bid] = entry["Vm"]

        self.acopf_pg_ref = np.zeros((self.n_scenarios, self.n_buses))
        self.acopf_vm_ref = np.zeros((self.n_scenarios, self.n_buses))
        for loop_idx in range(self.n_scenarios):
            src = sample_data.get(loop_idx + 1, sample_data.get(1))
            if src is not None:
                self.acopf_pg_ref[loop_idx] = src["Pg"]
                self.acopf_vm_ref[loop_idx] = src["Vm"]

        logger.info(f"[{self.case_name}] ACOPF targets loaded ({len(sample_data)} samples)")

    # ------------------------------------------------------------------
    # Parameter initialization
    # ------------------------------------------------------------------

    def _init_params(self):
        # v_sp from network generator setpoints, clipped to bounds
        vset_map = dict(zip(self.network.gen["bus"], self.network.gen["vm_pu"]))
        self.v_sp_init = np.clip(
            np.array([vset_map.get(b, 1.0) for b in self.pv_gen_buses], dtype=float),
            *self.v_sp_bounds,
        )

        # Build a template system to determine n_gen and gen_buses ordering
        system0, _ = self._eng.load_pandapower_case(
            self.network, enforce_q_limits=True, distributed_slack=True,
            slack_gens=np.array([]), numba=False, q_tolerance=self.q_tolerance,
        )
        gens = system0["generators"]
        self.n_gen    = len(gens)
        self.gen_buses = list(gens["bus"])

        # Equal initial participation -> all beta_g = 0 (softmax(0,...,0) = 1/n)
        self.beta_g_init = np.zeros(self.n_gen, dtype=float)

        logger.info(
            f"[{self.case_name}] n_gen={self.n_gen}, "
            f"v_sp init [{self.v_sp_init.min():.4f}, {self.v_sp_init.max():.4f}]"
        )

    # ------------------------------------------------------------------
    # Parameter packing / unpacking / bounds
    # ------------------------------------------------------------------

    def _pack(self, v_sp, beta_g):
        parts = []
        if self.optimize_v_sp:
            parts.append(v_sp)
        if self.optimize_alpha_g:
            parts.append(beta_g)
        return np.concatenate(parts) if parts else np.array([])

    def _unpack(self, x):
        v_sp   = self.v_sp_init.copy()
        beta_g = self.beta_g_init.copy()
        idx = 0
        if self.optimize_v_sp:
            v_sp   = x[idx: idx + self.n_pv];  idx += self.n_pv
        if self.optimize_alpha_g:
            beta_g = x[idx: idx + self.n_gen]
        return v_sp, beta_g

    def _bounds(self):
        b = []
        if self.optimize_v_sp:
            b += [self.v_sp_bounds] * self.n_pv
        if self.optimize_alpha_g:
            b += [(None, None)] * self.n_gen   # softmax handles feasibility
        return b or None

    @staticmethod
    def _softmax(beta):
        e = np.exp(beta - beta.max())
        return e / e.sum()

    @staticmethod
    def _softmax_vjp(alpha, g_alpha):
        """dL/d_beta given dL/d_alpha: alpha * (g_alpha - alpha^T g_alpha)"""
        return alpha * (g_alpha - float(np.dot(alpha, g_alpha)))

    # ------------------------------------------------------------------
    # System setup
    # ------------------------------------------------------------------

    def _scenario_slices(self, loop_idx):
        s = loop_idx * self.n_buses
        e = s + self.n_buses
        return (
            self.pd_perturbed[s:e],
            self.qd_perturbed[s:e],
            self.va_warm[loop_idx],
            self.vm_warm[loop_idx],
            self.pg_warm[loop_idx],
        )

    def _build_system(self, loop_idx: int, v_sp: np.ndarray, alpha_g: np.ndarray):
        """
        Build a system dict with perturbed loads, current v_sp, and current alpha_g.
        alpha_g is already normalized (softmax output).
        """
        pd_l, qd_l, va_l, vm_l, pg_l = self._scenario_slices(loop_idx)

        system, _ = self._eng.load_pandapower_case(
            self.network,
            enforce_q_limits=True,
            distributed_slack=True,
            slack_gens=np.array([]),
            participation_factors=alpha_g,
            numba=False,
            q_tolerance=self.q_tolerance,
        )

        # Set perturbed loads
        for i, bus_id in enumerate(system["loads"]["bus"]):
            system["loads"].loc[i, "p"] = float(pd_l[bus_id]) if bus_id < len(pd_l) else 0.0
            system["loads"].loc[i, "q"] = float(qd_l[bus_id]) if bus_id < len(qd_l) else 0.0

        # Set generator Pg setpoints from warm start; apply v_sp to PV buses
        pv_bus_set = set(self.pv_gen_buses)
        for i, row in system["generators"].iterrows():
            bus_id = int(row["bus"])
            if bus_id < len(pg_l):
                system["generators"].loc[i, "pset"] = float(pg_l[bus_id])
            if bus_id in pv_bus_set:
                pv_idx = self.pv_gen_buses.index(bus_id)
                system["generators"].loc[i, "vset"] = float(v_sp[pv_idx])

        return system, vm_l, va_l

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _run_acpf(self, system, vm_l, va_l):
        try:
            return self._eng.run_power_flow(
                system,
                enforce_q_limits=True,
                print_results=False,
                vm_init=vm_l,
                va_init=va_l,
                numba=False,
                q_tolerance=self.q_tolerance,
                smooth_switching=False,
                grouped_switching=True,
                smooth_slack=False,
                use_softmax_slack=False,
                slack_steepness=self.slack_steepness,
                smooth_q_control=True,
                q_steepness=self.q_steepness,
                use_sparse_solve=self.use_sparse_solve,
                sparse_threshold=4000,
                debug_slack_column=False,
                capped_equal_slack=True,
                smooth_capped_equal=True,
                update_participation_factors=False,
                old_slack_step_control=True,
                old_slack_damping=1.0,
                old_slack_max_dtheta=0.10,
                old_slack_max_dv=0.05,
                old_slack_max_dkg=25.0,
                track_old_slack=False,
                debug_old_slack=False,
            )
        except Exception:
            return None

    def _extract_state(self, results):
        aug = results["augmented_table"]
        pg_ac = np.nan_to_num(aug["Pg_pu"].values[:self.n_buses], nan=0.0)
        vm_ac = np.nan_to_num(aug["vmag_pu"].values[:self.n_buses], nan=1.0)
        active_mask = ~aug["vmag_pu"].isna()
        vmag_full  = aug.loc[active_mask, "vmag_pu"].values.reshape(-1, 1)
        delta_full = aug.loc[active_mask, "delta_rad"].values.reshape(-1, 1)
        return vmag_full, delta_full, pg_ac, vm_ac

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def _loss(self, pg_ac, vm_ac, pg_ref, vm_ref):
        # L1 (MAE): constant gradient regardless of residual size. L2 was tried and
        # discarded -- its gradient shrinks as errors reduce and stalls on warm-started systems.
        n_gen  = max(len(self.all_gen_buses), 1)
        loss_p = (self.w_P / n_gen)         * np.sum(np.abs(pg_ac - pg_ref))
        loss_v = (self.w_V / self.n_buses)  * np.sum(np.abs(vm_ac - vm_ref))
        return loss_p + loss_v

    def _loss_breakdown(self, pg_ac, vm_ac, pg_ref, vm_ref):
        """Return (loss_P, loss_V) for diagnostics."""
        n_gen  = max(len(self.all_gen_buses), 1)
        loss_p = (self.w_P / n_gen)         * np.sum(np.abs(pg_ac - pg_ref))
        loss_v = (self.w_V / self.n_buses)  * np.sum(np.abs(vm_ac - vm_ref))
        return loss_p, loss_v

    # ------------------------------------------------------------------
    # IFT helpers
    # ------------------------------------------------------------------

    def _build_jacobian(self, system, vmag_full, delta_full, alpha_g_scalar=0.0):
        """Compute full and reduced NR Jacobians at the converged state.

        The smooth_q_control=True path augments J with dQ/dV diagonal terms for
        PV buses. 
        """
        n_b, g_mat, b_mat = self._eng.process_admittance_mat(system)
        p, q, p_full, q_full = self._eng.calc_power_vecs(
            system, vmag_full, delta_full, g_mat, b_mat,
            use_numba=False, use_sparse_solve=False,
            smooth_q_control=True,
        )
        J_full = self._eng.calc_jacobian(
            system, vmag_full, delta_full, g_mat, b_mat, p_full, q_full,
            use_numba=False, alpha_g=alpha_g_scalar,
            smooth_q_control=True,
            q_steepness=self.q_steepness,
            vmag_full=vmag_full,
            use_softmax_slack=False,
            smooth_slack=False,
            capped_equal_slack=True,
            smooth_capped_equal=True,
            slack_steepness=self.slack_steepness,
        )
        J_red = self._eng.jacobian_calc_simplify(
            system, J_full,
            smooth_q_control=True,
            use_softmax_slack=False,
        )
        if not np.all(np.isfinite(J_red)):
            n_nan = int(np.sum(~np.isfinite(J_red)))
            logger.debug(
                f"_build_jacobian: J_red has {n_nan} non-finite entries â€” zeroing them. "
                f"vmag range=[{float(vmag_full.min()):.4f}, {float(vmag_full.max()):.4f}]"
            )
            J_red = np.nan_to_num(J_red, nan=0.0, posinf=0.0, neginf=0.0)
        return J_full, J_red, n_b

    def _adjoint(self, system, J_full, J_red, n_b, pg_ac, vm_ac, pg_ref, vm_ref,
                 alpha_g_scalar=0.0):
        """
        Solve adjoint equation J^T lambda = dL/dx.

        """
        n_gen = max(len(self.all_gen_buses), 1)
        err_pg = pg_ac - pg_ref
        err_vm = vm_ac - vm_ref

        # L1 subgradient throughout: dL/dVm = (w_V/n_buses) * sign(err_vm)
        dL_dtheta = np.zeros(n_b)
        dL_dv     = (self.w_V / self.n_buses) * np.sign(err_vm[:n_b])

        scale = self.w_P / n_gen
        for bus_i in sorted(self.all_gen_buses):
            if bus_i < n_b and abs(err_pg[bus_i]) > 1e-12:
                w = scale * np.sign(err_pg[bus_i])
                dL_dtheta += w * J_full[bus_i, :n_b]
                dL_dv     += w * J_full[bus_i, n_b: 2 * n_b]

        # dL/d(alpha_g_scalar): through smooth capped-equal allocation
        _, marginal_vec, _ = self._eng.smooth_capped_equal_slack_distribution(
            system, alpha_g_scalar, steepness=self.slack_steepness)
        dL_d_alpha_g = 0.0
        for bus_i in sorted(self.all_gen_buses):
            if bus_i < n_b and abs(err_pg[bus_i]) > 1e-12:
                dL_d_alpha_g += scale * np.sign(err_pg[bus_i]) * float(marginal_vec[bus_i, 0])

        s         = self._eng.slack_idx(system)
        non_slack = np.delete(np.arange(n_b), s)

        # Build dL_dx_red: size must match J_red rows (2*n_b-1 with distributed_slack)
        dL_dx_base = np.concatenate([dL_dtheta[non_slack], dL_dv[non_slack]])
        expected   = J_red.shape[0]
        extra      = expected - len(dL_dx_base)           # 1 for alpha_g, 0 otherwise
        if extra > 0:
            dL_dx_red = np.concatenate([dL_dx_base, np.full(extra, dL_d_alpha_g)])
        else:
            dL_dx_red = dL_dx_base

        # Sanitize J_red: replace any NaN/Inf with 0 (typically in the alpha_g column)
        if not np.all(np.isfinite(J_red)):
            n_nan = int(np.sum(~np.isfinite(J_red)))
            logger.debug(f"J_red has {n_nan} non-finite entries â€” zeroing them")
            J_red = np.nan_to_num(J_red, nan=0.0, posinf=0.0, neginf=0.0)

        try:
            lam = spsolve(csc_matrix(J_red).T, dL_dx_red)
            if np.any(np.isnan(lam)) or np.any(np.isinf(lam)):
                raise ValueError("NaN/Inf in spsolve")
        except Exception:
            try:
                lam, _, _, _ = np.linalg.lstsq(J_red.T, dL_dx_red, rcond=None)
            except Exception:
                logger.warning("lstsq also failed â€” returning zero lambda")
                lam = np.zeros(J_red.shape[0])

        return lam

    def _dF_dv_sp(self, system, vmag_full, n_b):
        """
        dF/d(v_sp): shape (2*n_b-1, n_pv).

        Row layout for distributed_slack + smooth_q_control + use_softmax_slack=False:
          J_red rows 0..n_b-1   : P equations for all n_b buses (slack P kept)
          J_red rows n_b..2*n_b-2: Q equations for n_b-1 non-slack buses
        Q row for non-slack bus with reduced index k_red = n_b + k_red.
        """
        n_red    = 2 * n_b - 1
        dg       = np.zeros((n_red, self.n_pv))
        s        = self._eng.slack_idx(system)
        inactive = self._eng.inactive_bus_idx(system)

        for i, row in system["generators"].iterrows():
            if row["type"] != "pv":
                continue
            bus_id = int(row["bus"])
            if bus_id not in self.pv_gen_buses:
                continue

            offset = int(np.sum(np.array(inactive) < bus_id)) if len(inactive) > 0 else 0
            k      = bus_id - offset
            if k >= n_b:
                continue
            k_red  = k if k < s else k - 1
            q_row  = n_b + k_red
            if q_row >= n_red:
                continue

            pv_col  = self.pv_gen_buses.index(bus_id)
            v_cur   = float(vmag_full[k])
            v_set   = float(row["vset"])
            q_min   = float(row["qmin"])
            q_max   = float(row["qmax"])
            if abs(q_max - q_min) < 1e-10:
                continue

            q_nom = row["qset"]
            if pd.isna(q_nom) or q_nom == 0:
                q_nom = 0.5 * (q_min + q_max)

            log_offset = (
                np.log((q_max - q_nom) / (q_nom - q_min))
                if abs(q_max - q_nom) > 1e-8 and abs(q_nom - q_min) > 1e-8
                else 0.0
            )
            arg   = np.clip(self.q_steepness * (v_cur - v_set) + log_offset, -500, 500)
            sigma = 1.0 / (1.0 + np.exp(arg))
            dg[q_row, pv_col] = (q_max - q_min) * self.q_steepness * sigma * (1.0 - sigma)

        return dg

    def _dF_d_alpha_g(self, system, pg_ac, n_b):
        """
        dF/d(alpha_g): shape (2*n_b-1, n_gen).

        P row for bus k in J_red = k (P rows 0..n_b-1 for all buses, slack kept).
        dF_P_k / d(alpha_g) = -delta_P_total.
        """
        gens      = system["generators"]
        inactive  = self._eng.inactive_bus_idx(system)
        n_red     = 2 * n_b - 1

        pg0_sum   = float(gens["pset"].sum())
        pg_ac_sum = float(sum(
            pg_ac[int(row["bus"])]
            for _, row in gens.iterrows()
            if int(row["bus"]) < len(pg_ac)
        ))
        delta_P = pg_ac_sum - pg0_sum

        dg = np.zeros((n_red, self.n_gen))
        for gen_col, (_, row) in enumerate(gens.iterrows()):
            bus_id = int(row["bus"])
            offset = int(np.sum(np.array(inactive) < bus_id)) if len(inactive) > 0 else 0
            k      = bus_id - offset
            if 0 <= k < n_b:
                dg[k, gen_col] = -delta_P

        return dg

    # ------------------------------------------------------------------
    # Per-scenario loss + gradient
    # ------------------------------------------------------------------

    def _scenario_loss_and_grad(self, params_flat, loop_idx):
        v_sp, beta_g = self._unpack(params_flat)
        alpha_g = self._softmax(beta_g)

        pg_ref = self.acopf_pg_ref[loop_idx]
        vm_ref = self.acopf_vm_ref[loop_idx]

        system, vm_l, va_l = self._build_system(loop_idx, v_sp, alpha_g)
        results = self._run_acpf(system, vm_l, va_l)
        if results is None:
            return None

        vmag_full, delta_full, pg_ac, vm_ac = self._extract_state(results)
        loss = self._loss(pg_ac, vm_ac, pg_ref, vm_ref)

        grad_v_sp   = np.zeros(self.n_pv)
        grad_beta_g = np.zeros(self.n_gen)

        if self.optimize_v_sp:
            # Estimate alpha_g_scalar from Pg balance (total system losses)
            gens = system["generators"]
            pg0_sum      = float(gens["pset"].sum())
            pg_ac_sum    = float(sum(
                pg_ac[int(row["bus"])]
                for _, row in gens.iterrows()
                if int(row["bus"]) < len(pg_ac)
            ))
            alpha_g_scalar = pg_ac_sum - pg0_sum

            # Build smooth Jacobian at converged state (Q-V subspace only)
            J_full, J_red, n_b = self._build_jacobian(system, vmag_full, delta_full)

            # Adjoint: J^T Î» = (dL/dx)^T  â€” corrected sign + alpha_g dimension
            lam = self._adjoint(
                system, J_full, J_red, n_b, pg_ac, vm_ac, pg_ref, vm_ref,
                alpha_g_scalar)

            # dF/d(v_sp): smooth Q-V sensitivity at each PV bus
            dF_dvsp = self._dF_dv_sp(system, vmag_full, n_b)

            # IFT gradient: dL/dv_sp = Î»^T dF_dvsp_code
            # (dF_dvsp_code = -âˆ‚F/âˆ‚v_sp, so -Î»^T âˆ‚F/âˆ‚v_sp = +Î»^T dF_dvsp_code)
            grad_v_sp = lam @ dF_dvsp

        # alpha_g / beta_g: capped-equal doesn't use participation factors,
        # so the gradient is identically zero; kept for API compatibility.
        grad_beta_g = np.zeros(self.n_gen)

        return loss, self._pack(grad_v_sp, grad_beta_g)

    # ------------------------------------------------------------------
    # Batch objective
    # ------------------------------------------------------------------

    def _batch_objective(self, params_flat, indices):
        total_loss = 0.0
        total_grad = np.zeros_like(params_flat)
        n_valid = 0

        for idx in indices:
            out = self._scenario_loss_and_grad(params_flat, int(idx))
            if out is not None:
                total_loss += out[0]
                total_grad += out[1]
                n_valid += 1

        if n_valid == 0:
            reg = self._reg_loss(params_flat)
            return reg, self._reg_grad(params_flat)

        avg_loss = total_loss / n_valid
        avg_grad = total_grad / n_valid
        return avg_loss + self._reg_loss(params_flat), avg_grad + self._reg_grad(params_flat)

    def _reg_loss(self, params_flat):
        """
        Separate regularization for v_sp and beta_g:
        """
        reg = 0.0
        idx = 0
        if self.optimize_v_sp:
            dv  = params_flat[idx: idx + self.n_pv] - self.v_sp_init
            reg += self.w_reg * float(np.dot(dv, dv))
            idx += self.n_pv
        if self.optimize_alpha_g:
            bg  = params_flat[idx: idx + self.n_gen]
            reg += self.w_reg * float(np.dot(bg, bg))
        return reg

    def _reg_grad(self, params_flat):
        g = np.zeros_like(params_flat)
        idx = 0
        if self.optimize_v_sp:
            dv = params_flat[idx: idx + self.n_pv] - self.v_sp_init
            g[idx: idx + self.n_pv] = 2.0 * self.w_reg * dv
            idx += self.n_pv
        if self.optimize_alpha_g:
            g[idx: idx + self.n_gen] = 2.0 * self.w_reg * params_flat[idx: idx + self.n_gen]
        return g

    def _scipy_objective(self, params_flat):
        batch = np.random.choice(
            self.train_indices,
            size=min(self.batch_size, len(self.train_indices)),
            replace=False,
        )
        loss, grad = self._batch_objective(params_flat, batch)
        self._obj_log.append(loss)
        g_vsp  = grad[:self.n_pv]  if self.optimize_v_sp    else np.array([])
        g_beta = grad[self.n_pv:]  if self.optimize_alpha_g else np.array([])
        logger.info(
            f"  iter {len(self._obj_log):4d}  loss={loss:.6e}"
            f"  |g_vsp|={np.linalg.norm(g_vsp):.3e}"
            f"  |g_beta|={np.linalg.norm(g_beta):.3e}"
        )
        return float(loss), grad.astype(float)

    # ------------------------------------------------------------------
    # Main optimization entry point  (Adam)
    # ------------------------------------------------------------------

    def optimize(self):
        """
        Run Adam to minimize the L1 loss on (Pg, Vm) vs ACOPF targets.
        """
        save_dir = os.path.join(
            self.script_dir,
            f"optimized_params_{self.case_name}_{self.perturb_range}",
        )
        os.makedirs(save_dir, exist_ok=True)

        cap = min(self.n_scenarios, len(self.acopf_pg_ref))

        variant_suffix = self.acpf_variant.lower()
        valid_idx_path = next(
            (p for p in [
                os.path.join(self.dcopf_folder, f"valid_sample_indices_{variant_suffix}.json"),
                os.path.join(self.dcopf_folder, "valid_sample_indices.json"),
                os.path.join(self.dcopf_folder, "valid_sample_indices_rdist.json"),
            ] if os.path.exists(p)),
            None,
        )
        valid_idx = set(range(cap))
        if valid_idx_path is not None:
            with open(valid_idx_path) as f:
                valid_idx = set(i for i in json.load(f) if i < cap)

        ac_status_path = os.path.join(
            self.root_dir, f"ACOPF_{self.case_name}_{self.perturb_range}", "ac_status.json"
        )
        julia_ok = set(range(cap))
        if os.path.exists(ac_status_path):
            with open(ac_status_path) as f:
                ac_status = json.load(f)
            julia_ok = set(i for i, s in enumerate(ac_status) if s and i < cap)

        all_idx = np.array(sorted(valid_idx & julia_ok), dtype=int)
        logger.info(f"[{self.case_name}] {len(all_idx)}/{cap} scenarios valid for training")

        n_train = max(1, int(len(all_idx) * self.train_frac))
        np.random.shuffle(all_idx)
        self.train_indices = all_idx[:n_train]
        self.test_indices  = all_idx[n_train:]

        x = self._pack(self.v_sp_init, self.beta_g_init)
        if len(x) == 0:
            logger.warning("No parameters selected for optimization.")
            return {}

        lr       = self.adam_lr
        beta1    = 0.9
        beta2    = 0.999
        eps_adam = 1e-8

        m = np.zeros_like(x)
        v = np.zeros_like(x)
        best_loss = np.inf
        best_x    = x.copy()
        self._obj_log = []

        lo, hi = self.v_sp_bounds
        bounds_lo = np.full_like(x, -np.inf)
        bounds_hi = np.full_like(x,  np.inf)
        if self.optimize_v_sp:
            bounds_lo[:self.n_pv] = lo
            bounds_hi[:self.n_pv] = hi

        t0 = time.time()

        for t in range(1, self.max_iter + 1):
            # Full deterministic batch (all training scenarios)
            batch = self.train_indices
            loss, grad = self._batch_objective(x, batch)
            self._obj_log.append(loss)

            if loss < best_loss:
                best_loss = loss
                best_x    = x.copy()

            # Adam update
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad ** 2
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            x = x - lr * m_hat / (np.sqrt(v_hat) + eps_adam)

            # Project v_sp back to bounds
            x = np.clip(x, bounds_lo, bounds_hi)

            g_vsp  = grad[:self.n_pv]  if self.optimize_v_sp    else np.array([])
            g_beta = grad[self.n_pv:]  if self.optimize_alpha_g else np.array([])
            logger.info(
                f"  iter {t:4d}  loss={loss:.6e}"
                f"  |g_vsp|={np.linalg.norm(g_vsp):.3e}"
                f"  |g_beta|={np.linalg.norm(g_beta):.3e}"
            )

        elapsed = time.time() - t0
        logger.info(
            f"[{self.case_name}] Done: {self.max_iter} iters, {elapsed:.1f}s, "
            f"best_loss={best_loss:.6e}"
        )

        v_sp_opt, beta_g_opt = self._unpack(best_x)
        alpha_g_opt = self._softmax(beta_g_opt)

        # Loss breakdown at best params (train)
        total_lp = total_lv = total_n = 0
        for idx in self.train_indices:
            v_sp_b, beta_b = self._unpack(best_x)
            alpha_b = self._softmax(beta_b)
            system_b, vm_l, va_l = self._build_system(int(idx), v_sp_b, alpha_b)
            res_b = self._run_acpf(system_b, vm_l, va_l)
            if res_b is not None:
                _, _, pg_ac, vm_ac = self._extract_state(res_b)
                lp, lv = self._loss_breakdown(pg_ac, vm_ac, self.acopf_pg_ref[idx], self.acopf_vm_ref[idx])
                total_lp += lp; total_lv += lv; total_n += 1
        if total_n:
            logger.info(
                f"[{self.case_name}] Loss breakdown (train): "
                f"P={total_lp/total_n:.4e}  V={total_lv/total_n:.4e}"
                f"  (n={total_n})"
            )

        test_loss = None
        if len(self.test_indices) > 0:
            test_loss, _ = self._batch_objective(best_x, self.test_indices)
            logger.info(f"[{self.case_name}] Test loss: {test_loss:.6e}")

        pv_arr = np.array(self.pv_gen_buses)
        acopf_vm_pv = (
            self.acopf_vm_ref[self.train_indices][:, pv_arr].mean(axis=0)
            if len(self.train_indices) > 0 else np.ones(self.n_pv)
        )
        logger.info(
            f"  v_sp   : {self.v_sp_init.mean():.4f} -> {v_sp_opt.mean():.4f} "
            f"[{v_sp_opt.min():.4f}, {v_sp_opt.max():.4f}]"
        )
        logger.info(
            f"  v_sp vs ACOPF target: {float((v_sp_opt - acopf_vm_pv).mean()):+.6f} p.u./gen"
        )
        logger.info(
            f"  alpha_g: [{alpha_g_opt.min():.4f}, {alpha_g_opt.max():.4f}], "
            f"sum={alpha_g_opt.sum():.6f}"
        )

        output = {
            "case_name":         self.case_name,
            "perturb_range":     self.perturb_range,
            "acpf_variant":      self.acpf_variant,
            "v_sp":              v_sp_opt.tolist(),
            "v_sp_init":         self.v_sp_init.tolist(),
            "pv_gen_buses":      self.pv_gen_buses,
            "alpha_g":           alpha_g_opt.tolist(),
            "beta_g":            beta_g_opt.tolist(),
            "gen_buses":         self.gen_buses,
            "acopf_vm_pv_mean":  float(acopf_vm_pv.mean()),
            "v_sp_vs_acopf":     float((v_sp_opt - acopf_vm_pv).mean()),
            "best_train_loss":   float(best_loss),
            "final_train_loss":  float(self._obj_log[-1]) if self._obj_log else None,
            "test_loss":         float(test_loss) if test_loss is not None else None,
            "n_train":           len(self.train_indices),
            "n_test":            len(self.test_indices),
            "n_evals":           len(self._obj_log),
            "elapsed_s":         round(elapsed, 2),
            "optimizer":         "Adam",
            "adam_lr":           lr,
            "loss_history":      self._obj_log,
        }

        params_path = os.path.join(
            save_dir, f"optimized_params_{self.case_name}_{self.acpf_variant.lower()}.json"
        )
        with open(params_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"[{self.case_name}] Saved -> {params_path}")
        return output

    # ------------------------------------------------------------------
    # Deployment helper
    # ------------------------------------------------------------------

    @staticmethod
    def load_params(params_path: str) -> dict:
        with open(params_path) as f:
            return json.load(f)

    @staticmethod
    def apply_params_to_system(system, params: dict, pv_gen_buses: list = None):
        """Apply optimized v_sp and alpha_g to a system dict before running ACPF."""
        v_sp      = np.array(params["v_sp"])
        buses     = pv_gen_buses or params.get("pv_gen_buses", [])
        bus_to_vsp = dict(zip(buses, v_sp))
        for i, row in system["generators"].iterrows():
            if row["bus"] in bus_to_vsp:
                system["generators"].loc[i, "vset"] = bus_to_vsp[row["bus"]]

        alpha_g   = np.array(params["alpha_g"])
        gen_buses = params.get("gen_buses", [])
        bus_to_ag = dict(zip(gen_buses, alpha_g))
        for i, row in system["generators"].iterrows():
            if row["bus"] in bus_to_ag:
                system["generators"].loc[i, "participation_factor"] = bus_to_ag[row["bus"]]
        return system


# ===========================================================================
# Batch runner
# ===========================================================================

def run_optimizer_for_cases(case_names, script_dir, perturb_range="15_percent", **kwargs):
    results = {}
    for case_name in case_names:
        logger.info(f"\n{'='*60}\n  Case: {case_name}\n{'='*60}")
        try:
            opt = ACPFParameterOptimizer(
                case_name=case_name,
                script_dir=script_dir,
                perturb_range=perturb_range,
                **kwargs,
            )
            results[case_name] = opt.optimize()
        except FileNotFoundError as e:
            logger.warning(f"[{case_name}] Skipping - data not found: {e}")
        except Exception as e:
            logger.error(f"[{case_name}] Failed: {e}", exc_info=True)
    return results


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    CASE_FILES    = ["case1354"]
    PERTURB_RANGE = "15_percent"

    OPTIMIZER_KWARGS = dict(
        perturb_range    = PERTURB_RANGE,
        vm_method        = "from_case",
        acpf_variant     = "RDIST",  # or "EQCDIST" -- both fully differentiable
        train_frac       = 0.8,
        batch_size       = 999,
        max_iter         = 100,
        w_P              = 0.5,
        w_V              = 1.0,
        w_reg            = 1e-4,
        q_steepness      = 50.0,   # PV/PQ smooth switching steepness
        q_tolerance      = 0.001,
        slack_steepness  = 200.0,  # reserve-based smooth slack steepness 
        optimize_v_sp    = True,
        optimize_alpha_g = False,  # capped-equal slack ignores participation factors
        v_sp_bounds      = (0.95, 1.05),
        use_sparse_solve = True,
        adam_lr          = 5e-4,
    )

    all_results = run_optimizer_for_cases(CASE_FILES, _SCRIPT_DIR, **OPTIMIZER_KWARGS)

    logger.info("\nSummary:")
    for case, res in all_results.items():
        if res:
            logger.info(
                f"  {case:15s}  train={res.get('final_train_loss', 'N/A'):.4e}"
                f"  test={res.get('test_loss', 'N/A')}"
                f"  evals={res.get('n_evals', '?')}"
                f"  time={res.get('elapsed_s', '?')}s"
            )
