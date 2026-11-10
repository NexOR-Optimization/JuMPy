# Traced in ordinary Julia before building the image; see julia/README.md.
# The solve is answered by a mock transport instead of the server.
import JuMPy
import JuMPyNexOR
import NexOR

const J = JuMPyNexOR

function optimize(m)
    model = J._get(m).model
    client = J.JuMP.backend(model)
    primal = ones(J.MOI.get(client, J.MOI.NumberOfVariables()))
    function request(_, method, path; body = "")
        path == "/problems" && return Dict("problem_id" => "w", "status" => "queued")
        startswith(path, "/problems/w/wait") &&
            return Dict("problem_id" => "w", "status" => "finished")
        attributes = Dict(
            "termination_status" => "OPTIMAL",
            "primal_status" => "FEASIBLE_POINT",
            "dual_status" => "NO_SOLUTION",
            "result_count" => 1,
            "objective_value" => 1.0,
            "raw_status" => "workload",
        )
        return Dict("solution" => Dict("attributes" => attributes, "primal" => primal))
    end
    NexOR._optimize!(client, request)
    # The mock transport bypasses the JuMP optimize wrapper.
    model.is_model_dirty = false
    return J.jumpy_termination_status(m)
end

JuMPy.Client.workload(
    J;
    attributes = (
        "solver" => "HiGHS",
        "mip_detect_symmetry" => true,
        "random_seed" => 1,
        "mip_rel_gap" => 1e-4,
    ),
    optimize,
)

# A routing model on the sets of MathOptVRP: three customers on two trucks.
let m = J.jumpy_new_model(), n = 3, k = 2
    C = JuMPy.Client
    C.set_attribute(J, m, "solver", "Hexaly")
    set = C.new_set(J, "MathOptVRP.Partition", n, k)
    nodes = C.constrained_variables(J, m, (n, k), set)
    J.jumpy_free_set(set)
    empty = J.jumpy_variables(m, Clonglong(k))
    load = J.jumpy_variables(m, Clonglong(k))
    objective = C.constant(J, m, 0)
    for j = 1:k
        route = C.index(J, m, nodes, 1:n, j)
        C.add_constraint(J, m, route, "MathOptVRP.Capacity", [1.0, 2.0, 1.0], 3.0)
        C.add_constraint(J, m, route, "MathOptVRP.RouteCompatibility", [true, true, j == 1])
        C.add_constraint(
            J,
            m,
            route,
            "MathOptVRP.RouteOrder",
            [true, false, false],
            [false, true, false],
        )
        C.add_constraint(J, m, route, "MathOptVRP.RouteExtremities", [false, false, true])
        empty_j = C.variable(J, m, empty, j)
        C.add_constraint(J, m, C.concatenate(J, m, empty_j, route), "MathOptVRP.IsEmpty", n)
        load_j = C.variable(J, m, load, j)
        C.add_constraint(
            J,
            m,
            C.concatenate(J, m, load_j, route),
            "MathOptVRP.SumGetIndex",
            [1.0, 2.0, 1.0],
        )
        objective = C.apply(J, m, "+", objective, load_j)
        objective = C.apply(J, m, "+", objective, empty_j)
    end
    C.set_objective(J, m, 0, objective)
    @assert optimize(m) == 1
    for j = 1:k, i = 1:n
        J.jumpy_value(m, C.index(J, m, nodes, i, j))
    end
    J.jumpy_free_model(m)
end
