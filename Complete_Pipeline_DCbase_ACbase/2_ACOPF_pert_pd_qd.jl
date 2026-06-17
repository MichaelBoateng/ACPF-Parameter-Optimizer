using PowerModels, Ipopt, JSON, DataFrames, CSV, LinearAlgebra

PowerModels.silence()
BLAS.set_num_threads(1)  # prevent BLAS/Ipopt sub-threads from fighting Julia threads

# === Function: Update AC case with perturbed loads ===
function update_case_with_perturbed_loads!(case_file::Dict{String, Any}, dcopf_data::Vector{Dict{String, Any}}, sample::Int)
    # Build a mapping from load_bus (true bus number) to load_id (string key in ["load"])
    load_bus_to_id = Dict(case_file["load"][id]["load_bus"] => id for id in keys(case_file["load"]))
    
    for row in filter(d -> d["Sample"] == sample, dcopf_data)
        bus_num = row["load_bus"]
        bus_key = string(bus_num)
        pd_new = row["pd_perturbed"]
        qd_new = row["qd_perturbed"]

        if haskey(load_bus_to_id, bus_num)
            # Update existing load
            load_id = load_bus_to_id[bus_num]
            case_file["load"][load_id]["pd"] = pd_new
            case_file["load"][load_id]["qd"] = qd_new
        else
            # Add a new load entry
            load_id = string(length(case_file["load"]) + 1)
            case_file["load"][load_id] = Dict(
                "load_bus" => bus_num,
                "status" => 1,
                "pd" => pd_new,
                "qd" => qd_new
            )
        end
    end

    return case_file
end

# === Function: Run ACOPF and extract results ===
function run_acopf_and_collect_results(case_file::Dict{String, Any}, sample::Int)
    open("nul", "w") do devnull
        redirect_stdout(devnull) do
            redirect_stderr(devnull) do
                optimizer = optimizer_with_attributes(Ipopt.Optimizer, "print_level" => 0)
                
                # Record timing
                start_time = time()
                result = PowerModels.solve_ac_opf(case_file, optimizer)
                end_time = time()
                
                # Extract status, timing, and objective
                ac_status = (result["termination_status"] == PowerModels.LOCALLY_SOLVED || 
                            result["termination_status"] == PowerModels.OPTIMAL)
                ac_time = round(end_time - start_time, digits=6)
                ac_obj = round(get(result, "objective", 0.0), digits=6)
                
                # Calculate total losses (Total Generation - Total Load)
                total_pg = sum(get(gen_data, "pg", 0.0) for (gen_id, gen_data) in result["solution"]["gen"])
                total_pd = sum(case_file["load"][id]["pd"] for id in keys(case_file["load"]))
                total_losses = round(total_pg - total_pd, digits=6)
                
                bus_results = Dict(parse(Int, bus_id) => (
                    get(bus_data, "vm", 1.0),
                    get(bus_data, "va", 0.0),
                    rad2deg(get(bus_data, "va", 0.0))
                ) for (bus_id, bus_data) in result["solution"]["bus"])

                gen_pg_map = Dict(
                    case_file["gen"][gen_id]["gen_bus"] => (
                        get(gen_data, "pg", 0.0),
                        get(gen_data, "qg", 0.0)
                    ) for (gen_id, gen_data) in result["solution"]["gen"]
                )

                return bus_results, gen_pg_map, ac_status, ac_time, ac_obj, total_losses
            end
        end
    end
end

# === Config ===
# Define the main folder
main_folder = "."  # Use current directory

# Array of case files
case_files = [
    # raw"../1_MData_seq/case118.m",
    # raw"../1_MData_seq/case200.m",
    # raw"../1_MData_seq/case500.m",
    raw"../1_MData_seq/case1354.m",
    # raw"../1_MData_seq/case2869.m",
    # raw"../1_MData_seq/case9241.m",
]

# Define parameters
#perturbation_ranges = ["2_percent","5_percent", "10_percent", "15_percent","20_percent"]
perturbation_ranges = ["0_percent","15_percent"]
# perturbation_ranges = ["5_percent"]

# === Main Loop ===
for case_file in case_files
    case_file_name = split(case_file, "/") |> last
    case_name = split(case_file_name, ".")[1]
    original_case_file = PowerModels.parse_file(case_file)

    for perturb_range in perturbation_ranges
        # Skip if already completed
        done_check = joinpath(main_folder, "ACOPF_$(case_name)_$(perturb_range)", "acopf_results.json")
        if isfile(done_check)
            println("Skipping $(case_name) $(perturb_range) — output already exists")
            continue
        end

        if perturb_range == "0_percent"
            acopf_folder = joinpath(main_folder, "ACOPF_$(case_name)_$(perturb_range)")
            mkpath(acopf_folder)

            # Initialize tracking arrays
            ac_status_data = []
            ac_time_data = []
            ac_obj_data = []
            ac_loss_data = []

            consolidated_results = []
            all_bus_ids = sort([parse(Int, b) for b in keys(original_case_file["bus"])])

            bus_vm_map, gen_pg_map, ac_status, ac_time, ac_obj, total_losses = run_acopf_and_collect_results(original_case_file, 1)
            
            # Store tracking data
            push!(ac_status_data, ac_status)
            push!(ac_time_data, ac_time)
            push!(ac_obj_data, ac_obj)
            push!(ac_loss_data, total_losses)

            # Fix: build load map by true bus number
            load_map = Dict(original_case_file["load"][id]["load_bus"] => (
                original_case_file["load"][id]["pd"],
                original_case_file["load"][id]["qd"]
            ) for id in keys(original_case_file["load"]))

            for bus_id in all_bus_ids
                vm, va_rad, va_deg = get(bus_vm_map, bus_id, (1.0, 0.0, 0.0))
                pg, qg = get(gen_pg_map, bus_id, (0.0, 0.0))
                pd, qd = get(load_map, bus_id, (0.0, 0.0))

                push!(consolidated_results, Dict(
                    "Sample" => 1,
                    "BusID" => bus_id,
                    "Vm" => vm,
                    "va_rad" => va_rad,
                    "va_degree" => va_deg,
                    "Pg" => pg,
                    "Qg" => qg,
                    "Pd" => pd,
                    "Qd" => qd
                ))
            end

            final_results_file = joinpath(acopf_folder, "acopf_results.json")
            open(final_results_file, "w") do io
                JSON.print(io, consolidated_results)
            end

            # Save AC tracking data
            ac_status_file = joinpath(acopf_folder, "ac_status.json")
            open(ac_status_file, "w") do io
                JSON.print(io, ac_status_data)
            end
            
            ac_time_file = joinpath(acopf_folder, "ac_time.json")
            open(ac_time_file, "w") do io
                JSON.print(io, ac_time_data)
            end
            
            ac_obj_file = joinpath(acopf_folder, "ac_obj.json")
            open(ac_obj_file, "w") do io
                JSON.print(io, ac_obj_data)
            end
            
            ac_loss_file = joinpath(acopf_folder, "ac_loss.json")
            open(ac_loss_file, "w") do io
                JSON.print(io, ac_loss_data)
            end

            continue
        end

        dcopf_folder = joinpath(main_folder, "DCOPF_$(case_name)_$(perturb_range)_from_case")
        json_file_path = joinpath(dcopf_folder, "all_samples.json")

        if !isfile(json_file_path)
            continue
        end

        raw_data = JSON.parsefile(json_file_path)
        data_keys = collect(keys(raw_data))
        num_samples = length(raw_data[data_keys[1]])
        dcopf_data = [Dict(k => raw_data[k][i] for k in data_keys) for i in 1:num_samples]

        unique_samples = unique([d["Sample"] for d in dcopf_data])
        acopf_folder = joinpath(main_folder, "ACOPF_$(case_name)_$(perturb_range)")
        mkpath(acopf_folder)

        # Pre-allocate per-sample storage (enables Threads.@threads)
        n_samples      = length(unique_samples)
        all_bus_ids    = sort([parse(Int, b) for b in keys(original_case_file["bus"])])
        n_buses        = length(all_bus_ids)
        ac_status_data = Vector{Bool}(undef, n_samples)
        ac_time_data   = Vector{Float64}(undef, n_samples)
        ac_obj_data    = Vector{Float64}(undef, n_samples)
        ac_loss_data   = Vector{Float64}(undef, n_samples)
        sample_rows    = Vector{Vector{Dict{String,Any}}}(undef, n_samples)

        Threads.@threads for idx in 1:n_samples
            sample            = unique_samples[idx]
            updated_case_file = deepcopy(original_case_file)
            update_case_with_perturbed_loads!(updated_case_file, dcopf_data, sample)

            bus_vm_map, gen_pg_map, ac_status, ac_time, ac_obj, total_losses =
                run_acopf_and_collect_results(updated_case_file, sample)

            ac_status_data[idx] = ac_status
            ac_time_data[idx]   = ac_time
            ac_obj_data[idx]    = ac_obj
            ac_loss_data[idx]   = total_losses

            load_map = Dict(updated_case_file["load"][id]["load_bus"] => (
                updated_case_file["load"][id]["pd"],
                updated_case_file["load"][id]["qd"]
            ) for id in keys(updated_case_file["load"]))

            rows = Vector{Dict{String,Any}}()
            sizehint!(rows, n_buses)
            for bus_id in all_bus_ids
                vm, va_rad, va_deg = get(bus_vm_map, bus_id, (1.0, 0.0, 0.0))
                pg, qg = get(gen_pg_map, bus_id, (0.0, 0.0))
                pd, qd = get(load_map, bus_id, (0.0, 0.0))
                push!(rows, Dict(
                    "Sample" => sample,
                    "BusID" => bus_id,
                    "Vm" => vm,
                    "va_rad" => va_rad,
                    "va_degree" => va_deg,
                    "Pg" => pg,
                    "Qg" => qg,
                    "Pd" => pd,
                    "Qd" => qd
                ))
            end
            sample_rows[idx] = rows
        end

        # Assemble in sample order (sequential — just ordering)
        consolidated_results = []
        for idx in 1:n_samples
            append!(consolidated_results, sample_rows[idx])
        end

        final_results_file = joinpath(acopf_folder, "acopf_results.json")
        open(final_results_file, "w") do io
            JSON.print(io, consolidated_results)
        end

        # Save AC tracking data
        ac_status_file = joinpath(acopf_folder, "ac_status.json")
        open(ac_status_file, "w") do io
            JSON.print(io, ac_status_data)
        end
        
        ac_time_file = joinpath(acopf_folder, "ac_time.json")
        open(ac_time_file, "w") do io
            JSON.print(io, ac_time_data)
        end
        
        ac_obj_file = joinpath(acopf_folder, "ac_obj.json")
        open(ac_obj_file, "w") do io
            JSON.print(io, ac_obj_data)
        end
        
        ac_loss_file = joinpath(acopf_folder, "ac_loss.json")
        open(ac_loss_file, "w") do io
            JSON.print(io, ac_loss_data)
        end
    end
end

exit(0)