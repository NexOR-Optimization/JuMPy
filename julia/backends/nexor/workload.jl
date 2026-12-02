# Traced in ordinary Julia before building the image; see julia/README.md.
# The solve is answered by a mock transport instead of the server.
import JuMPy
import JuMPyNexOR
import NexOR

const J = JuMPyNexOR

function attributes()
    return Dict(
        "termination_status" => "OPTIMAL",
        "primal_status" => "FEASIBLE_POINT",
        "dual_status" => "FEASIBLE_POINT",
        "result_count" => 1,
        "objective_value" => 1.0,
        "dual_objective_value" => 1.0,
        "raw_status" => "workload",
    )
end

function optimize(m)
    model = J._get(m).model
    client = J.JuMP.backend(model)
    primal = ones(J.MOI.get(client, J.MOI.NumberOfVariables()))
    function request(_, method, path; body = "")
        path == "/problems" && return Dict("problem_id" => "w", "status" => "queued")
        startswith(path, "/problems/w/wait") &&
            return Dict("problem_id" => "w", "status" => "finished")
        return Dict("solution" => Dict("attributes" => attributes(), "primal" => primal))
    end
    NexOR._optimize!(client, request)
    # The mock transport bypasses the JuMP optimize wrapper.
    model.is_model_dirty = false
    return J.jumpy_termination_status(m)
end

function load_solution(m)
    return mktempdir() do dir
        problem = joinpath(dir, "problem.mof.json")
        solution = joinpath(dir, "solution.json")
        status = GC.@preserve problem J.jumpy_write_mof(m, Cstring(pointer(problem)))
        @assert status == 0
        n = J.JuMP.num_variables(J._get(m).model)
        write(solution, NexOR.JSON.json((; attributes = attributes(), primal = ones(n))))
        status = GC.@preserve solution J.jumpy_load_solution(m, Cstring(pointer(solution)))
        @assert status == 0
        return J.jumpy_termination_status(m)
    end
end

function trace_mixed_mof()
    client = JuMPy.Client
    m = J.jumpy_new_model()
    try
        x = client.variable(J, m, J.jumpy_variables(m, Clonglong(1)), 1)
        one = client.constant(J, m, 1)
        affine = client.apply(J, m, "+", x, one)
        square = client.apply(J, m, "*", x, x)
        nested_affine = client.apply(J, m, "sin", affine)
        nested_quadratic = client.apply(J, m, "sin", square)
        for expression in (square, nested_affine, nested_quadratic)
            for name in ("LessThan", "GreaterThan", "EqualTo")
                set = "MathOptInterface." * name
                @assert client.add_constraint(J, m, expression, set, 0.0) != C_NULL
            end
        end
        @assert client.set_objective(J, m, 0, nested_quadratic)
        @assert load_solution(m) == 1
    finally
        J.jumpy_free_model(m)
    end
    return
end

JuMPy.Client.workload(
    J;
    attributes = (
        "solver" => "HiGHS",
        "mip_detect_symmetry" => true,
        "random_seed" => 1,
        "mip_rel_gap" => 1e-4,
    ),
    optimize = m -> begin
        @assert optimize(m) == 1
        return load_solution(m)
    end,
)
trace_mixed_mof()
