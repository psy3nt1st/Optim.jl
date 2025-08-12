# Translation from our variables to Nocedal and Wright's
# JMW's dx <=> NW's s
# JMW's dg <=> NW' y

struct SSBroyden{IL, L, H, T, TM} <: FirstOrderOptimizer
    alphaguess!::IL
    linesearch!::L
    initial_invH::H
    initial_stepnorm::T
    manifold::TM
end

Base.summary(::SSBroyden) = "SSBroyden"

"""
# SSBroyden
## Constructor
```julia
SSBroyden(; alphaguess = LineSearches.InitialStatic(),
       linesearch = LineSearches.HagerZhang(),
       initial_invH = x -> Matrix{eltype(x)}(I, length(x), length(x)),
       manifold = Flat())
```

## Description
"""
function SSBroyden(; alphaguess = LineSearches.InitialStatic(), # TODO: benchmark defaults
                linesearch = LineSearches.HagerZhang(),  # TODO: benchmark defaults
                initial_invH = nothing,
                initial_stepnorm = nothing,
                manifold::Manifold=Flat())
    SSBroyden(_alphaguess(alphaguess), linesearch, initial_invH, initial_stepnorm, manifold)
end

mutable struct SSBroydenState{Tx, Tm, T,G} <: AbstractOptimizerState
    x::Tx
    x_previous::Tx
    g_previous::G
    f_x_previous::T
    dx::Tx
    dg::Tx
    u::Tx
    invH::Tm
    s::Tx
    @add_linesearch_fields()
end

# function _init_identity_matrix(x::AbstractArray{T}, scale::T = T(1)) where {T}
#     x_ = reshape(x, :)
#     Id = x_ .* x_' .* false
#     idxs = diagind(Id)
#     @. @view(Id[idxs]) = scale * true
#     return Id
# end

function reset!(method, state::SSBroydenState, obj, x)
    n = length(x)
    T = eltype(x)
    retract!(method.manifold, x)
    value_gradient!(obj, x)
    project_tangent!(method.manifold, gradient(obj), x)

    if method.initial_invH === nothing
        if method.initial_stepnorm === nothing
            # Identity matrix of size n x n
            state.invH = _init_identity_matrix(x)
        else
            initial_scale = T(method.initial_stepnorm) * inv(norm(gradient(obj), Inf))
            state.invH = _init_identity_matrix(x, initial_scale)
        end
    else
        state.invH .= method.initial_invH(x)
    end
end

function initial_state(method::SSBroyden, options, d, initial_x::AbstractArray{T}) where T
    n = length(initial_x)
    initial_x = copy(initial_x)
    retract!(method.manifold, initial_x)

    value_gradient!!(d, initial_x)

    project_tangent!(method.manifold, gradient(d), initial_x)

    if method.initial_invH === nothing
        if method.initial_stepnorm === nothing
            # Identity matrix of size n x n
            invH0 = _init_identity_matrix(initial_x)
        else
            initial_scale = T(method.initial_stepnorm) * inv(norm(gradient(d), Inf))
            invH0 = _init_identity_matrix(initial_x, initial_scale)
        end
    else
        invH0 = method.initial_invH(initial_x)
    end
    # Maintain a cache for line search results
    # Trace the history of states visited
    SSBroydenState(initial_x, # Maintain current state in state.x
              copy(initial_x), # Maintain previous state in state.x_previous
              copy(gradient(d)), # Store previous gradient in state.g_previous
              real(T)(NaN), # Store previous f in state.f_x_previous
              similar(initial_x), # Store changes in position in state.dx
              similar(initial_x), # Store changes in gradient in state.dg
              similar(initial_x), # Buffer stored in state.u
              invH0, # Store current invH in state.invH
              similar(initial_x), # Store current search direction in state.s
              @initial_linesearch()...)
end


function update_state!(d, state::SSBroydenState, method::SSBroyden)
    n = length(state.x)
    T = eltype(state.s)
    # Set the search direction
    # Search direction is the negative gradient divided by the approximate Hessian
    mul!(vec(state.s), state.invH, vec(gradient(d)))
    rmul!(state.s, T(-1))
    project_tangent!(method.manifold, state.s, state.x)

    # Maintain a record of the previous gradient
    copyto!(state.g_previous, gradient(d))

    # Determine the distance of movement along the search line
    # This call resets invH to initial_invH is the former in not positive
    # semi-definite
    lssuccess = perform_linesearch!(state, method, ManifoldObjective(method.manifold, d))

    # Update current position
    state.dx .= state.alpha.*state.s
    state.x .= state.x .+ state.dx
    retract!(method.manifold, state.x)

    lssuccess == false # break on linesearch error
end

function update_h!(d, state, method::SSBroyden)
    n = length(state.x)
    # Measure the change in the gradient
    state.dg .= gradient(d) .- state.g_previous

    # Store value of invH * dg in u
    mul!(vec(state.u), state.invH, vec(state.dg))

    # Update the inverse Hessian approximation using Sherman-Morrison
    dx_dg = real(dot(state.dx, state.dg))
    dx_g = real(dot(state.dx, state.g_previous))
    dg_u = real(dot(state.dg, state.u))
    
    if dx_dg > 0

        b = -state.alpha * dx_g / dx_dg
        h = dg_u / dx_dg
        a = h * b - 1
        if a > 0
            c = √(a / (a + 1))
            rho = min(1, h * (1 - c))
            theta_minus = (rho - 1) / a
            theta_plus = 1 / rho
            theta = max(theta_minus, min(theta_plus, (1 - b) / b))
            sigma = 1 + a * theta
            tau1 = min(1, 1 / b)
            if theta > 0 
                tau = tau1 * min(sigma^(-1 / (n - 1)), 1 / theta)
            else
                tau = min(tau1 * sigma^(-1 / (n - 1)), sigma)
            end
            phi = (1 - theta) / (1 + a * theta)
        else
            @warn "a < 0 detected in update_h!. Setting tau = 1 and phi = 1."
            tau = 1
            phi = 1
        end

        state.invH .= state.invH ./ tau
        
        # if tau < 0.99
            # println(
            # #         # "b = $b ",
            # #         # "h = $h ",
            # #         "a = $a ",
            # #         # "c = $c ",
            #         "tau = $tau ",
            #         "phi = $phi")
        # end
        c1 = (dx_dg + phi * dg_u) / (dx_dg' * dx_dg)
        c2 = phi / (dx_dg)
        c3 = (phi - 1) / dg_u

        # invH = invH + c1 * (s * s') - c2 * (u * s' + s * u') + c3 * (u * u')
        if(state.invH isa Array) # i.e. not a CuArray
            invH = state.invH; dx = state.dx; u = state.u;
            @inbounds for j in 1:n
                c1dxj = c1 * dx[j]'
                c2dxj = c2 * dx[j]'
                c2uj  = c2 *  u[j]'
                c3uj  = c3 *  u[j]'
                for i in 1:n
                    invH[i, j] = muladd(u[i], c3uj, muladd(dx[i], c1dxj, muladd(-u[i], c2dxj, muladd(c2uj, -dx[i], invH[i, j]))))
                end
            end
        else
            mul!(state.invH,vec(state.dx),vec(state.dx)', c1,1)
            mul!(state.invH,vec(state.u ),vec(state.dx)',-c2,1)
            mul!(state.invH,vec(state.dx),vec(state.u )',-c2,1)
            mul!(state.invH,vec(state.u ),vec(state.u )', c3,1)
        end
    end
end

function trace!(tr, d, state, iteration, method::SSBroyden, options, curr_time=time())
    dt = Dict()
    dt["time"] = curr_time
    if options.extended_trace
        dt["x"] = copy(state.x)
        dt["g(x)"] = copy(gradient(d))
        dt["~inv(H)"] = copy(state.invH)
        dt["Current step size"] = state.alpha
    end
    g_norm = norm(gradient(d), Inf)
    update!(tr,
    iteration,
    value(d),
    g_norm,
    dt,
    options.store_trace,
    options.show_trace,
    options.show_every,
    options.callback)
end
