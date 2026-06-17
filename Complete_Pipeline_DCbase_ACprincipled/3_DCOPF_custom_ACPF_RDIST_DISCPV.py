# ==============================================================================
# RDIST_DISCPV -- reserve-based distributed slack + discrete PV/PQ switching
#
#   SECTION 3 -- Driver Utilities  (helper functions)
#   SECTION 4 -- Configuration  (toggle settings here)
#   SECTION 5 -- Main Pipeline Loop
#
# Engine functions are imported from acpf_engine.py.
# ==============================================================================

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from acpf_engine import *

# SECTION 3 -- Driver Utilities
# Helper functions specific to this pipeline variant.
# ==============================================================================

def calculate_reserve_based_participation_factors(system, direction="up", eps=1e-9):
    """
    Reserve/headroom-based participation factors for old alpha_g distributed slack.

    direction="up" uses upward headroom: pmax - pset, which is the right default
    when AC losses require additional active generation.
    direction="down" uses downward headroom: pset - pmin, useful if the slack
    correction needs to reduce generation.

    Returns an array ordered exactly like system['generators'].
    """
    gens = system.get('generators').copy()
    p_factors = np.zeros(len(gens), dtype=float)

    if 'slack' not in gens.columns:
        return p_factors

    eligible = gens['in_service'].astype(bool) & gens['slack'].astype(bool)
    if not eligible.any():
        return p_factors

    pset = pd.to_numeric(gens['pset'], errors='coerce').to_numpy(dtype=float)
    pmax = pd.to_numeric(gens['pmax'], errors='coerce').to_numpy(dtype=float)
    pmin = pd.to_numeric(gens['pmin'], errors='coerce').to_numpy(dtype=float)

    finite_up = np.isfinite(pmax) & np.isfinite(pset)
    finite_down = np.isfinite(pmin) & np.isfinite(pset)

    if direction == "down":
        reserve = np.where(finite_down, pset - pmin, 0.0)
    else:
        reserve = np.where(finite_up, pmax - pset, 0.0)

    reserve = np.where(eligible.to_numpy(), reserve, 0.0)
    reserve = np.maximum(reserve, 0.0)

    total_reserve = float(np.sum(reserve))
    if total_reserve <= eps:
        p_factors[eligible.to_numpy()] = 1.0 / int(eligible.sum())
        return p_factors

    p_factors = reserve / total_reserve
    return p_factors


def print_reserve_participation_summary(system, p_factors, top_n=8):
    gens = system.get('generators')
    pset = pd.to_numeric(gens['pset'], errors='coerce').to_numpy(dtype=float)
    pmax = pd.to_numeric(gens['pmax'], errors='coerce').to_numpy(dtype=float)
    reserve = np.maximum(np.where(np.isfinite(pmax) & np.isfinite(pset), pmax - pset, 0.0), 0.0)

    active = p_factors > 0
    print(
        f"Reserve-based participation: sum={float(np.sum(p_factors)):.6f}, "
        f"active_participants={int(np.count_nonzero(active))}, "
        f"min_nonzero={float(np.min(p_factors[active])) if active.any() else 0.0:.6e}, "
        f"max={float(np.max(p_factors)) if len(p_factors) else 0.0:.6e}, "
        f"total_up_reserve={float(np.sum(reserve[active])):.6f} pu",
        flush=True
    )

    if not active.any():
        return

    order = np.argsort(-p_factors)[:top_n]
    print("Top reserve-based slack participants:", flush=True)
    for idx in order:
        if p_factors[idx] <= 0:
            continue
        bus = int(gens.iloc[idx]['bus'])
        print(
            f"    bus {bus:5d}: pi={p_factors[idx]:.6e}, "
            f"Pg={pset[idx]:.8e}, Pmax={pmax[idx]:.8e}, "
            f"up_reserve={reserve[idx]:.8e}",
            flush=True
        )


def load_gencost_data(script_dir, case_name, gen_buses, network):
    """Parse the MATPOWER .m gencost block and return {bus_id: {'type', 'coefficients'}}."""
    matpower_file_path = os.path.join(script_dir, "..", "1_MData_seq", f"{case_name}.m")
    cost_data = {}

    if os.path.exists(matpower_file_path):
        try:
            with open(matpower_file_path, 'r') as f:
                file_content = f.read()

            gencost_start = file_content.find('mpc.gencost = [')
            if gencost_start != -1:
                gencost_start = file_content.find('[', gencost_start) + 1
                gencost_end = file_content.find('];', gencost_start)
                gencost_text = file_content[gencost_start:gencost_end]

                gencost_rows = []
                for line in gencost_text.split('\n'):
                    line = line.strip()
                    if line and not line.startswith('%'):
                        line = line.split('%')[0].strip()  # Remove inline comments
                        if line.endswith(';'):
                            line = line[:-1]  # Remove semicolon
                        if line:
                            try:
                                values = [float(x) for x in line.split() if x]
                                if len(values) >= 6:  # Relaxed requirement - at least 6 values
                                    gencost_rows.append(values)
                            except ValueError:
                                pass

                expected_total_generators = len(gen_buses)
                regular_gen_buses = sorted(list(network.gen['bus']))  # Sort by bus ID
                slack_buses = []
                if hasattr(network, 'ext_grid') and len(network.ext_grid) > 0:
                    slack_buses = sorted(list(network.ext_grid['bus']))  # Sort by bus ID
                all_gen_buses_ordered = sorted(regular_gen_buses + slack_buses)

                for cost_idx, cost_row in enumerate(gencost_rows[:expected_total_generators]):
                    if cost_idx < len(all_gen_buses_ordered):
                        bus_id = all_gen_buses_ordered[cost_idx]
                        format_type = int(cost_row[0])  # Should be 2 for polynomial
                        n_coeffs = int(cost_row[3])     # Number of coefficients

                        if format_type == 2 and n_coeffs >= 3:
                            cost_data[bus_id] = {
                                'type': 'polynomial',
                                'coefficients': [cost_row[4], cost_row[5], cost_row[6]]  # [c2, c1, c0]
                            }
                        else:
                            cost_data[bus_id] = {
                                'type': 'linear',
                                'coefficients': [0.0, 1.0, 0.0]
                            }
        except Exception:
            pass

    if not cost_data:
        for _, gen_row in network.gen.iterrows():
            bus_id = gen_row['bus']
            cost_data[bus_id] = {
                'type': 'linear',
                'coefficients': [0.0, 1.0, 0.0]  # Default: cost = 1.0 * P
            }

    return cost_data


def compute_dcopf_objective(pg, gen_buses, cost_data, num_buses, num_loops):
    """Recompute the DCOPF generation-cost objective per loop from raw pg."""
    dcopf_obj_data = []

    for loop_idx in range(num_loops):
        start_idx = loop_idx * num_buses
        end_idx = start_idx + num_buses
        pg_loop = pg[start_idx:end_idx]

        total_dcopf_cost = 0.0
        for bus_id in gen_buses:
            if bus_id < len(pg_loop):
                pg_pu = pg_loop[bus_id]
                if pg_pu != 0.0:
                    pg_mw = pg_pu * 100.0  # Convert to MW
                    if bus_id in cost_data:
                        c2, c1, c0 = cost_data[bus_id]['coefficients']
                        cost = c2 * (pg_mw ** 2) + c1 * pg_mw + c0
                    else:
                        cost = 1.0 * pg_mw  # Default linear cost
                    total_dcopf_cost += cost

        dcopf_obj_data.append(round(total_dcopf_cost, 6))

    return dcopf_obj_data


def compute_acpf_objective(saved_results, gen_buses, cost_data):
    """Recompute the post-ACPF generation-cost objective from saved augmented results."""
    acpf_obj_data = []

    for loop_results in saved_results["AugmentedResults"]:
        if not loop_results:
            acpf_obj_data.append(0.0)  # Failed case
            continue

        total_cost = 0.0
        for bus_data in loop_results:
            bus_id = bus_data['bus']
            pg_pu = bus_data['Pg_pu']

            if bus_id in gen_buses and pg_pu != 0.0:
                pg_mw = pg_pu * 100.0  # Standard base MVA
                if bus_id in cost_data:
                    coeffs = cost_data[bus_id]['coefficients']
                    cost = coeffs[0] * (pg_mw ** 2) + coeffs[1] * pg_mw + coeffs[2]
                else:
                    cost = 1.0 * pg_mw
                total_cost += cost

        acpf_obj_data.append(round(total_cost, 6))

    return acpf_obj_data


def compute_acpf_losses(saved_results, acpf_status_data):
    """Total system losses (sum Pg - sum Pd) per loop from saved augmented results."""
    try:
        acpf_loss_data = []
        for loop_results in saved_results["AugmentedResults"]:
            if loop_results:  # Check if we have valid results for this loop
                total_pg = sum(bus_data['Pg_pu'] for bus_data in loop_results)
                total_pd = sum(bus_data['p'] for bus_data in loop_results)
                acpf_loss_data.append(round(total_pg - total_pd, 6))
            else:
                acpf_loss_data.append(0.0)  # Failed case
        return acpf_loss_data
    except Exception:
        return [0.0 if not status else 0.0 for status in acpf_status_data]


def write_batch_outputs(dcopf_folder, valid_indices, all_results, acpf_status_data,
                         acpf_time_data, acpf_slack_data, acpf_loss_data, acpf_obj_data,
                         acpf_iterations_data, acpf_recalcs_data, dcopf_obj_data):
    """Write all per-batch JSON result files for this case/perturbation/voltage-method combo."""
    with open(os.path.join(dcopf_folder, "valid_sample_indices_rDIST_discPV.json"), "w") as f:
        json.dump(valid_indices, f)

    with open(os.path.join(dcopf_folder, "custom_acpf_results_rDIST_discPV.json"), "w") as f:
        json.dump(all_results, f, indent=4)

    with open(os.path.join(dcopf_folder, "acpf_status_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_status_data, f)

    with open(os.path.join(dcopf_folder, "acpf_time_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_time_data, f)

    with open(os.path.join(dcopf_folder, "acpf_slack_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_slack_data, f)

    with open(os.path.join(dcopf_folder, "acpf_loss_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_loss_data, f)

    with open(os.path.join(dcopf_folder, "acpf_obj_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_obj_data, f)

    with open(os.path.join(dcopf_folder, "acpf_iterations_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_iterations_data, f)

    with open(os.path.join(dcopf_folder, "acpf_recalcs_rDIST_discPV.json"), "w") as f:
        json.dump(acpf_recalcs_data, f)

    with open(os.path.join(dcopf_folder, "dcopf_obj.json"), "w") as f:
        json.dump(dcopf_obj_data, f)


# ==============================================================================
# SECTION 4 -- Configuration
# Edit case_files, perturbation_ranges, voltage_methods, use_lossy_dc here.
# ==============================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))  # .../Complete_Pipeline_DCbase_ACprincipled/
root_dir   = os.path.join(os.path.dirname(script_dir), "Complete_Pipeline_DCbase_ACbase")
json_dataset_dir = os.path.join(script_dir, '1_MDATA_22')

case_files = ["case1354"]

perturbation_ranges = ["0_percent", "15_percent"]
voltage_methods = ["from_case", "all_ones"]

use_lossy_dc = False  # True -> reads from DCOPF_*_lossy_dc folders
dc_suffix = "_lossy_dc" if use_lossy_dc else ""

# ==============================================================================
# SECTION 5 -- Main Pipeline Loop
# ==============================================================================

if __name__ == "__main__":
    for case_name in case_files:
        for perturb_range in perturbation_ranges:
            for vm_method in voltage_methods:
                dcopf_folder = os.path.join(root_dir, f"DCOPF_{case_name}_{perturb_range}_{vm_method}{dc_suffix}")
    
                if not os.path.exists(dcopf_folder):
                    continue
    
    
                all_samples_path = os.path.join(dcopf_folder, "all_samples.json")
    
                if not os.path.exists(all_samples_path):
                    continue
    
                with open(all_samples_path, "r") as f:
                    dcopf_data = json.load(f)
    
                pd_perturbed = np.array(dcopf_data["pd_perturbed"])
                qd_perturbed = np.array(dcopf_data["qd_perturbed"])
                va = np.array(dcopf_data["va"])
                vm = np.array(dcopf_data["vm"])
                pg = np.array(dcopf_data["pg"])
    
                json_file_path = os.path.join(json_dataset_dir, f"{case_name}.json")
                network = pp.from_json(json_file_path)
    
                num_buses = len(network.bus)
                num_loops = len(pd_perturbed) // num_buses
                print(f"\n=== Processing {case_name} | {perturb_range} | {vm_method} ===", flush=True)
                print(f"  {num_buses} buses | {num_loops} samples", flush=True)
    
               
                gen_buses = set(network.gen['bus'].tolist())
                if hasattr(network, 'ext_grid') and len(network.ext_grid) > 0:
                    for idx, slack_row in network.ext_grid.iterrows():
                        slack_bus = slack_row['bus']
                        gen_buses.add(slack_bus)
               
               
                cost_data = load_gencost_data(script_dir, case_name, gen_buses, network)
                dcopf_obj_data = compute_dcopf_objective(pg, gen_buses, cost_data, num_buses, num_loops)

                slacalpha_gens = np.array([])
               
                acpf_status_data = []
                acpf_time_data = []
                acpf_slack_data = []
                acpf_loss_data = []
                acpf_iterations_data = []
                acpf_recalcs_data = []
               
                all_results = {
                    "AugmentedResults": [],
                    "Violations": [],
                    "Losses": [],
                    "LineFlows": [],
                    "TransformerFlows": [],
                    "ParticipationFactors": [],
                }
    
                failed_loops = []
    
                for loop_idx in range(num_loops):
    
                    try:
                        start_idx = loop_idx * num_buses
                        end_idx = start_idx + num_buses
    
                        pd_perturbed_loop = pd_perturbed[start_idx:end_idx]
                        qd_perturbed_loop = qd_perturbed[start_idx:end_idx]
                        va_loop = va[start_idx:end_idx]
                        vm_loop = vm[start_idx:end_idx]
                        pg_loop = pg[start_idx:end_idx]
    
    
                        (system, pandapower_results) = load_pandapower_case(
                            network, enforce_q_limits=True, distributed_slack=True, slacalpha_gens=slacalpha_gens, numba=True,
                            q_tolerance=0.0001  # Much smaller Q-limit tolerance (0.1% instead of 1%)
                        )
    
                        vmag, delta, vmag_full, delta_full = init_voltage_vecs(system, vm_init=vm_loop, va_init=va_loop)
    
                        for i, bus_id in enumerate(system['loads']['bus']):
                            system['loads'].loc[i, 'p'] = pd_perturbed_loop[bus_id]
                            system['loads'].loc[i, 'q'] = qd_perturbed_loop[bus_id]
    
                        for i, bus_id in enumerate(system['generators']['bus']):
                            system['generators'].loc[i, 'pset'] = pg_loop[bus_id]
    
                        negative_pd_buses = []
                        for bus_id in range(len(pd_perturbed_loop)):
                            if pd_perturbed_loop[bus_id] < 0:
                                negative_pd_buses.append((bus_id, -pd_perturbed_loop[bus_id]))  # Store as positive pset
                       
                        if negative_pd_buses:
                            for bus_id, positive_pset in negative_pd_buses:
                               
                                gen_mask = system['generators']['bus'] == bus_id
                                if gen_mask.any():
                                    gen_idx = system['generators'][gen_mask].index[0]
                                    system['generators'].loc[gen_idx, 'pset'] = positive_pset
                                else:
                                    pass
    
                        for i, gen in system['generators'].iterrows():
                            bus_id = gen['bus']
                            system['generators'].loc[i, 'vset'] = vmag_full[bus_id][0]
    
                        reserve_participation_factors = calculate_reserve_based_participation_factors(system, direction="up")
                        load_participation_factors(system, p_factors=reserve_participation_factors)
    
                        all_results["ParticipationFactors"].append({
                            "loop": loop_idx + 1,
                            "method": "upward_reserve_pmax_minus_pg",
                            "factors": reserve_participation_factors.tolist(),
                            "buses": system['generators']['bus'].astype(int).tolist()
                        })
    
                        slack_participants = int(system['generators'].get('slack', pd.Series(dtype=bool)).sum()) if 'slack' in system['generators'].columns else 0
    
                       
    
                        import time
                        
                        
                        print(f"  Loop {loop_idx + 1}/{num_loops}: solving ACPF...", flush=True)
                        start_time = time.time()
                        results = run_power_flow(system, enforce_q_limits=True, print_results=False,
                                                   vm_init=vm_loop, va_init=va_loop, numba=False,
                                                   q_tolerance=0.001, smooth_switching=False,
                                                   grouped_switching=True,
                                                   smooth_slack=False, use_softmax_slack=False, slack_steepness=50.0,
                                                   smooth_q_control=False,
                                                   use_sparse_solve=True, sparse_threshold=4000,
                                                   debug_slack_column=False,
                                                   update_participation_factors=False,
                                                   old_slack_step_control=True,
                                                   old_slack_damping=1.0,
                                                   old_slack_max_dtheta=0.10,
                                                   old_slack_max_dv=0.05,
                                                   old_slack_max_dkg=25.0,
                                                   track_old_slack=False, track_every=1, track_top_n=8,
                                                   debug_old_slack=False)
                        end_time = time.time()
    
                        acpf_solve_time = round(end_time - start_time, 6)
    
                        if results is None:
                            print(f"    -> {acpf_solve_time:.2f}s | FAILED", flush=True)
                            raise ValueError("Power flow did not converge; run_power_flow returned None.")
    
                        converged_iterations = results.get('converged_iterations', 0)
                        total_recalculations = results.get('total_recalculations', 0)
                        print(f"    -> {acpf_solve_time:.2f}s | converged in {converged_iterations} iters", flush=True)
    
                        acpf_status_data.append(True)
                        acpf_time_data.append(acpf_solve_time)
                        acpf_iterations_data.append(converged_iterations)
                        acpf_recalcs_data.append(total_recalculations)
                       
                        augmented_results = results['augmented_table']
                       
                        dc_slack_path = os.path.join(dcopf_folder, "dc_slack.json")
                        slack_bus_info = {"bus": 0, "pg": 0.0}
                       
                        if os.path.exists(dc_slack_path):
                            try:
                                with open(dc_slack_path, "r") as f:
                                    dc_slack_data = json.load(f)
                                if len(dc_slack_data) > loop_idx:
                                    dc_slack_bus_julia = dc_slack_data[loop_idx]["bus"]
                                    dc_slack_bus_python = dc_slack_bus_julia - 1
                                    if 0 <= dc_slack_bus_python < len(augmented_results):
                                        pg_val = float(augmented_results.iloc[dc_slack_bus_python]['Pg_pu'])
                                        slack_bus_info = {"bus": int(dc_slack_bus_python), "pg": round(pg_val, 6)}
                            except:
                                pass
                       
                        if slack_bus_info["bus"] == 0 and slack_bus_info["pg"] == 0.0:
                            max_pg = 0.0
                            for i, row in augmented_results.iterrows():
                                pg_val = float(row['Pg_pu'])
                                if abs(pg_val) > abs(max_pg):
                                    max_pg = pg_val
                                    slack_bus_info = {"bus": int(i), "pg": round(pg_val, 6)}
                       
                        acpf_slack_data.append(slack_bus_info)
                       
    
                        augmented_results = results['augmented_table']
                        augmented_results.insert(0, "bus", network.bus.index)
                        augmented_results["loop"] = loop_idx + 1
                        all_results["AugmentedResults"].append(augmented_results.to_dict(orient="records"))
    
                        line_flows = results.get("line_flows", pd.DataFrame())
                        line_flows["loop"] = loop_idx + 1
                        all_results["LineFlows"].append(line_flows.to_dict(orient="records"))
    
                        transformer_flows = results.get("transformer_flows", pd.DataFrame())
                        transformer_flows["loop"] = loop_idx + 1
                        all_results["TransformerFlows"].append(transformer_flows.to_dict(orient="records"))
    
                        violations_df = record_violations(system, results)
                        violations_df["loop"] = loop_idx + 1
                        all_results["Violations"].append(violations_df.to_dict(orient="records"))
    
                        losses_data = results.get("losses", {})
                        losses_data["loop"] = loop_idx + 1
                        all_results["Losses"].append(losses_data)
    
    
                    except Exception as e:
                        elapsed = round(time.time() - start_time, 2)
                        print(f"    -> {elapsed:.2f}s | EXCEPTION: {type(e).__name__}: {e}", flush=True)
                        failed_loops.append(loop_idx + 1)
    
                        acpf_status_data.append(False)
                        acpf_time_data.append(0.0)
                        acpf_slack_data.append({"bus": 0, "pg": 0.0})
                        acpf_iterations_data.append(0)
                        acpf_recalcs_data.append(0)
    
                        all_results["AugmentedResults"].append([])
                        all_results["LineFlows"].append([])
                        all_results["TransformerFlows"].append([])
                        all_results["Violations"].append([])
                        all_results["Losses"].append({})
    
                        continue
    
                os.makedirs(dcopf_folder, exist_ok=True)

                valid_indices = [i for i in range(num_loops) if acpf_status_data[i]]
                print(f"  Batch done: {len(valid_indices)}/{num_loops} converged, {len(failed_loops)} failed {failed_loops if failed_loops else ''}", flush=True)

                acpf_json_path = os.path.join(dcopf_folder, "custom_acpf_results_rDIST_discPV.json")
                with open(acpf_json_path, "w") as json_file:
                    json.dump(all_results, json_file, indent=4)
                with open(acpf_json_path, "r") as json_file:
                    saved_results = json.load(json_file)

                acpf_loss_data = compute_acpf_losses(saved_results, acpf_status_data)

                try:
                    acpf_obj_data = compute_acpf_objective(saved_results, gen_buses, cost_data)
                except Exception:
                    acpf_obj_data = [0.0 if not status else 0.0 for status in acpf_status_data]

                write_batch_outputs(dcopf_folder, valid_indices, all_results, acpf_status_data,
                                     acpf_time_data, acpf_slack_data, acpf_loss_data, acpf_obj_data,
                                     acpf_iterations_data, acpf_recalcs_data, dcopf_obj_data)
