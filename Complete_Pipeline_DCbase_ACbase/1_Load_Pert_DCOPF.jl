using PowerModels, Ipopt, DataFrames, MathOptInterface
using JSON, Random, LinearAlgebra, SparseArrays
using JuMP: optimizer_with_attributes
const MOI = MathOptInterface

PowerModels.silence()
BLAS.set_num_threads(1)  # prevent BLAS/Ipopt sub-threads from fighting Julia threads


function initialize_and_perturb_loads!(data, perturb_percentage, pf_range, sample)
    Random.seed!(hash((sample, perturb_percentage, pf_range)))

    perturbed_loads = deepcopy(data["load"])

    # If perturbation is zero, do not change Pd or Qd.
    # This avoids the issue where Pd stays the same but Qd changes
    # because of random power-factor sampling.
    if perturb_percentage == 0.0
        data["load"] = perturbed_loads
        return perturbed_loads
    end

    # perturb_percentage is the Gaussian standard deviation.
    # ξ ~ N(1.0, perturb_percentage^2), unbounded.
    std_dev = perturb_percentage

    for (load_id, load_data) in perturbed_loads
        pd = get(load_data, "pd", 0.0)
        qd = get(load_data, "qd", 0.0)

        if pd > 0.0
            ξ = 1.0 + randn() * std_dev
            new_pd = pd * ξ

            if qd > 0.0
                # Inductive load:
                # recompute Qd using a sampled power factor
                pf = pf_range[1] + rand() * (pf_range[2] - pf_range[1])

                new_qd = new_pd * sqrt(1.0 - pf^2) / pf
            else
                # Capacitive or resistive load:
                # preserve Qd as is
                new_qd = qd
            end

            load_data["pd"] = new_pd
            load_data["qd"] = new_qd
        end

        # If pd ≤ 0:
        # leave both pd and qd untouched
    end

    data["load"] = perturbed_loads
    return perturbed_loads
end


function collect_and_sort_load_data(load_data::Dict{String, Any})
    load_list = [(load_data["load_bus"], load_data["pd"], load_data["qd"]) for (_, load_data) in load_data]
    return sort(load_list, by = x -> x[1])
end


function initialize_vm(bus_data::Dict{String, Any}, method::String, sample::Int)
    vm_values = Dict()
    Random.seed!(hash((sample, method)))
    if method == "all_ones"
        for bus_id in keys(bus_data)
            vm_values[parse(Int, bus_id)] = 1.0
        end
    elseif method == "random_perturbed_0.98_1.02"
        for bus_id in keys(bus_data)
            vm_values[parse(Int, bus_id)] = 0.98 + rand() * 0.04
        end
    elseif method == "from_case"
        for (bus_id, bus_info) in bus_data
            vm_values[parse(Int, bus_id)] = get(bus_info, "vm", 1.0)
        end
    else
        error("Invalid method for V_m initialization. Choose 'all_ones', 'random_perturbed_0.98_1.02', or 'from_case'.")
    end
    return vm_values
end


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

main_folder = "."

case_files = [
    # raw"../1_MData_seq/case118.m",
    # raw"../1_MData_seq/case200.m",
    # raw"../1_MData_seq/case500.m",
    raw"../1_MData_seq/case1354.m",
    # raw"../1_MData_seq/case2869.m",
    # raw"../1_MData_seq/case9241.m",
]

perturb_percentages = [0.0, 0.15]
pf_range    = (0.95, 1.0)
num_samples = 20

voltage_methods = ["from_case","all_ones"]
#voltage_methods = ["all_ones"]

use_lossy_dc = false   # true → DCPLLPowerModel (linear loss approx); false → plain DCOPF


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

for case_file in case_files
    case_file_name = split(case_file, "/") |> last
    case_name      = split(case_file_name, ".")[1]

    network_data = PowerModels.parse_file(case_file)

    # Compute bus list once — same for every perturbation of this case
    all_bus_ids = sort([parse(Int, bus_id) for bus_id in keys(network_data["bus"])])
    n_buses     = length(all_bus_ids)

    for perturb_percentage in perturb_percentages
        perturb_range_str = "$(Int(perturb_percentage * 100))_percent"

        # Skip if already completed
        dc_suffix  = use_lossy_dc ? "_lossy_dc" : ""
        done_check = joinpath(main_folder, "DCOPF_$(case_name)_$(perturb_range_str)_$(last(voltage_methods))$(dc_suffix)", "all_samples.json")
        if isfile(done_check)
            println("Skipping $(case_name) $(perturb_range_str) — output already exists")
            continue
        end

        n_samples = isapprox(perturb_percentage, 0.0; atol=1e-8) ? 1 : num_samples

        # ---------------------------------------------------------------
        # Pre-allocate per-sample result storage (enables Threads.@threads)
        # ---------------------------------------------------------------
        # Row type: (Sample, load_bus, pd_orig, qd_orig, pd_pert, qd_pert,
        #            vm_placeholder, va, va_degree, pg, PowerFactor, PFType)
        RowType = Tuple{Int,Int,Float64,Float64,Float64,Float64,Float64,Float64,Float64,Float64,Float64,String}

        dc_status_data = Vector{Bool}(undef, n_samples)
        dc_time_data   = Vector{Float64}(undef, n_samples)
        dc_slack_data  = Vector{Dict{String,Any}}(undef, n_samples)
        dc_obj_data    = Vector{Float64}(undef, n_samples)
        dc_loss_data   = Vector{Float64}(undef, n_samples)
        sample_rows    = Vector{Vector{RowType}}(undef, n_samples)

        # ---------------------------------------------------------------
        # Parallel sample generation — each sample is fully independent
        # ---------------------------------------------------------------
        Threads.@threads for sample in 1:n_samples
            network_sample = deepcopy(network_data)
            original_loads = deepcopy(network_sample["load"])

            if isapprox(perturb_percentage, 0.0; atol=1e-8)
                perturbed_loads = deepcopy(network_sample["load"])
            else
                perturbed_loads = initialize_and_perturb_loads!(network_sample, perturb_percentage, pf_range, sample)
            end

            original_sorted  = collect_and_sort_load_data(original_loads)
            perturbed_sorted = collect_and_sort_load_data(perturbed_loads)

            start_time = time()
            optimizer  = optimizer_with_attributes(Ipopt.Optimizer, "print_level" => 0)
            opf_result = use_lossy_dc ?
                PowerModels.solve_opf(network_sample, PowerModels.DCPLLPowerModel, optimizer) :
                PowerModels.solve_dc_opf(network_sample, optimizer)
            end_time   = time()

            dc_status_data[sample] = (
                opf_result["termination_status"] == PowerModels.LOCALLY_SOLVED ||
                opf_result["termination_status"] == PowerModels.OPTIMAL
            )
            dc_time_data[sample] = round(end_time - start_time, digits=6)

            # Slack bus info
            slack_bus_id = 0
            slack_pg     = 0.0
            for (gen_id, gen_data) in network_sample["gen"]
                if get(gen_data, "gen_status", 1) == 1
                    bus_id   = gen_data["gen_bus"]
                    bus_type = get(network_sample["bus"][string(bus_id)], "bus_type", 1)
                    if bus_type == 3
                        slack_bus_id = bus_id
                        slack_pg     = get(opf_result["solution"]["gen"][gen_id], "pg", 0.0)
                        break
                    end
                end
            end
            dc_slack_data[sample] = Dict("bus" => slack_bus_id, "pg" => round(slack_pg, digits=6))

            dc_obj_data[sample] = round(get(opf_result, "objective", 0.0), digits=6)

            total_pg = sum(gd["pg"] for (_, gd) in opf_result["solution"]["gen"])
            total_pd = sum(ld["pd"] for (_, ld) in perturbed_loads)
            dc_loss_data[sample] = round(total_pg - total_pd, digits=6)

            # Bus angle results
            dcopf_sorted = sort(
                [(parse(Int, bid), bd["va"]) for (bid, bd) in opf_result["solution"]["bus"]],
                by = x -> x[1]
            )

            # Generator active power map (bus → pg)
            gen_to_bus = Dict(
                gid => network_sample["gen"][gid]["gen_bus"]
                for gid in keys(network_sample["gen"])
            )
            gen_pg_map = Dict(
                gen_to_bus[gid] => gd["pg"]
                for (gid, gd) in opf_result["solution"]["gen"]
            )

            # Build rows for this sample
            rows = Vector{RowType}()
            sizehint!(rows, n_buses)
            for bus_id in all_bus_ids
                orig_i = findfirst(x -> x[1] == bus_id, original_sorted)
                pert_i = findfirst(x -> x[1] == bus_id, perturbed_sorted)
                dc_i   = findfirst(x -> x[1] == bus_id, dcopf_sorted)

                pd_orig = orig_i !== nothing ? original_sorted[orig_i][2]  : 0.0
                qd_orig = orig_i !== nothing ? original_sorted[orig_i][3]  : 0.0
                pd_pert = pert_i !== nothing ? perturbed_sorted[pert_i][2] : 0.0
                qd_pert = pert_i !== nothing ? perturbed_sorted[pert_i][3] : 0.0
                va      = dc_i   !== nothing ? dcopf_sorted[dc_i][2]       : 0.0
                va_deg  = rad2deg(va)
                pg_val  = get(gen_pg_map, bus_id, 0.0)

                s      = sqrt(pd_pert^2 + qd_pert^2)
                pf_val = s > 0.0 ? pd_pert / s : 0.0
                pf_type = qd_pert >= 0.0 ? "Lagging" : "Leading"

                push!(rows, (
                    sample, bus_id,
                    round(pd_orig, digits=3), round(qd_orig, digits=3),
                    round(pd_pert, digits=3), round(qd_pert, digits=3),
                    0.0,  # vm placeholder — filled per voltage method below
                    round(va, digits=3), round(va_deg, digits=3),
                    round(pg_val, digits=3), round(pf_val, digits=3), pf_type
                ))
            end
            sample_rows[sample] = rows
        end  # Threads.@threads

        # ---------------------------------------------------------------
        # Assemble DataFrame in sample order (sequential — just ordering)
        # ---------------------------------------------------------------
        base_samples_df = DataFrame(
            Sample=Int[], load_bus=Int[], pd_original=Float64[], qd_original=Float64[],
            pd_perturbed=Float64[], qd_perturbed=Float64[],
            vm=Float64[], va=Float64[], va_degree=Float64[],
            pg=Float64[], PowerFactor=Float64[], PFType=String[]
        )
        for sample in 1:n_samples
            for row in sample_rows[sample]
                push!(base_samples_df, row)
            end
        end

        # ---------------------------------------------------------------
        # Save results for each voltage method
        # ---------------------------------------------------------------
        for vm_method in voltage_methods
            subfolder_name = joinpath(main_folder, "DCOPF_$(case_name)_$(perturb_range_str)_$(vm_method)$(dc_suffix)")
            mkpath(subfolder_name)

            samples_df = deepcopy(base_samples_df)

            for sample in 1:n_samples
                Random.seed!(hash((sample, vm_method)))
                vm_values = initialize_vm(network_data["bus"], vm_method, sample)
                for row in eachrow(samples_df)
                    if row[:Sample] == sample
                        row[:vm] = get(vm_values, row[:load_bus], 1.0)
                    end
                end
            end

            output_file = joinpath(subfolder_name, "all_samples.json")
            open(output_file, "w") do io
                JSON.print(io, samples_df)
            end

            # Save DC tracking data once (for the first vm_method)
            if vm_method == first(voltage_methods)
                open(joinpath(subfolder_name, "dc_status.json"), "w") do io; JSON.print(io, dc_status_data); end
                open(joinpath(subfolder_name, "dc_time.json"),   "w") do io; JSON.print(io, dc_time_data);   end
                open(joinpath(subfolder_name, "dc_slack.json"),  "w") do io; JSON.print(io, dc_slack_data);  end
                open(joinpath(subfolder_name, "dc_obj.json"),    "w") do io; JSON.print(io, dc_obj_data);    end
                open(joinpath(subfolder_name, "dc_loss.json"),   "w") do io; JSON.print(io, dc_loss_data);   end
            end
        end
    end
end

exit(0)
