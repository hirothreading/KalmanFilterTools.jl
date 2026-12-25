# The keyword lagged_states of kalman_likelihood: the products restricted to the nonzero columns of T against the full
# ones, at state spaces with observed states that are not lagged. The sums are the same (the terms left out are zeros),
# in shorter BLAS calls: `==` holds with the kernels tried so far (Apple M4, OpenBLAS); a failure of `==` alone on another
# processor means other last bits there, not a wrong result.
using KalmanFilterTools
using LinearAlgebra
using Test

# normal draws from a small generator of its own (the same in every Julia version)
mutable struct Draws; x::UInt64; end
uniform!(g::Draws) = (g.x = g.x * 0x5851f42d4c957f2d + 0x14057b7ef767814f; ((g.x >> 12) + 0.5) / 2.0^52)
normal(g::Draws, n...) = [sqrt(-2 * log(uniform!(g))) * cos(2π * uniform!(g)) for _ in CartesianIndices(n)]

# ns states, of which `lagged` have nonzero columns in T and `observed` are observed
function lagged_model(rng, ns, lagged, observed, nobs; h = 0.0)
    ny, np = length(observed), 3
    T = zeros(ns, ns)
    T[:, lagged] .= normal(rng, ns, length(lagged))
    T ./= 1.1 * maximum(abs, eigvals(T))
    R = normal(rng, ns, max(np, ny)); Q = Matrix(1.0I, max(np, ny), max(np, ny))
    H = h * Matrix(1.0I, ny, ny)
    P = R * R' ; for _ in 1:200; P = T * P * T' + R * R'; end
    Z = zeros(ny, ns); foreach(((i, j),) -> Z[i, j] = 1.0, enumerate(observed))
    return (Y = normal(rng, ny, nobs) .* 2, z = collect(observed), Z = Z, H = H, T = T, R = R, Q = Q, a = normal(rng, ns), P = (P + P') / 2)
end

# (loglik, terms, a, P, first period of the steady-state filter), or the exception
function run_filter(m, Z, Y, pattern, start, presample; kw...)
    ny, nobs = size(Y)
    ws = KalmanLikelihoodWs(ny, size(m.T, 1), size(m.R, 2), nobs)
    foreach(x -> fill!(x, NaN), (ws.lik, ws.K, ws.oldK, ws.PTmp))       # nothing may depend on what they hold
    a, P, s = copy(m.a), copy(m.P), Ref(0)
    args = (Y, Z, m.H, m.T, m.R, m.Q, a, P, start, nobs, presample, ws)
    l = pattern === nothing ? kalman_likelihood(args...; steady_state_start = s, complex_likelihood = Ref(false), kw...) :
                              kalman_likelihood(args..., pattern; steady_state_start = s, complex_likelihood = Ref(false), kw...)
    return l, ws.lik[start:end], a, P, s[]
end

function compare(m, lagged; Y = m.Y, options, Zs = (m.Z, m.z))
    nswitch = 0
    pattern = [findall(!ismissing, Y[:, t]) for t in axes(Y, 2)]
    for Z in Zs, pat in (nothing, pattern), (start, presample) in ((1, 0), (3, 4)), kw in options
        pat === nothing && any(ismissing, Y) && continue
        full = run_filter(m, Z, Y, pat, start, presample; kw...)
        short = run_filter(m, Z, Y, pat, start, presample; lagged_states = lagged, kw...)
        # (-Inf, a badly conditioned F: the terms after it are not computed)
        full[1] == -Inf ? (@test short[1] == -Inf) : (@test isequal(short, full))
        nswitch += 1 < full[5] <= size(Y, 2)
    end
    return nswitch
end

const LAG_OPTIONS = ((;), (; kalman_tol = 1e-10), (; kalman_tol = 1e-10, riccati_tol = 1e-6), (; kalman_tol = 1e-10, riccati_tol = 1e-3), (; riccati_tol = 1e-2))

@testset "lagged_states" begin
    rng = Draws(20261225)
    nswitch = 0
    # lagged states at the end (Dynare's order), at the start, in the middle; observed variables lagged or not
    for (ns, lagged, observed) in ((27, 8:27, [4, 5, 6, 1, 3, 7, 2]), (12, 3:12, [1, 2, 7]), (12, 1:9, [10, 11, 12, 2]),
                                   (15, 4:11, [1, 2, 3, 12, 13, 14, 15]), (6, 2:5, [1, 6]), (5, 4:5, [1, 2, 3]), (4, 2:4, [1])), h in (0.0, 0.1), _ in 1:3
        m = lagged_model(rng, ns, lagged, observed, 60; h = h)
        @test KalmanFilterTools.lagged_range(lagged, m.T, m.P, m.a, m.P) == lagged
        nswitch += compare(m, lagged; options = LAG_OPTIONS)
        ny = length(observed)
        # the switch stays possible after the last missing observation; a period without observations needs kalman_tol
        Y = Matrix{Union{Missing, Float64}}(m.Y)
        Y[1, 3:9] .= missing; Y[ny, 1:4] .= missing
        nswitch += compare(m, lagged; Y = Y, options = ny > 1 ? LAG_OPTIONS : LAG_OPTIONS[2:4])
        Y[:, 12:14] .= missing; Y[1:(ny - 1), 40] .= missing; Y[1, end] = missing
        compare(m, lagged; Y = Y, options = LAG_OPTIONS[2:4])
    end
    @test nswitch > 100

    # an indefinite F (a variance of the measurement errors that isn't positive), in some periods or in all
    ncomplex = 0
    for k in 1:20
        m = lagged_model(rng, 8, 3:8, [1, 2, 5], 40)
        P = m.R * m.Q * m.R'
        m = merge(m, (H = -Matrix(Diagonal([0.0, 0.3, 1.05] .* diag(P)[[1, 2, 5]])),))
        compare(m, 3:8; options = LAG_OPTIONS[2:4])
        ncomplex += any(t -> !isposdef(Symmetric(t)), [m.Z * P * m.Z' + m.H])
    end
    @test ncomplex > 0
    # a singular F without kalman_tol: the univariate step (it takes Z as a matrix only)
    m = lagged_model(rng, 8, 3:8, [1, 2, 5], 40)
    R = copy(m.R); R[2, :] .= R[1, :]; T = copy(m.T); T[2, :] .= T[1, :]
    P = R * R'; for _ in 1:200; P = T * P * T' + R * R'; end
    compare(merge(m, (T = T, R = R, P = P)), 3:8; options = LAG_OPTIONS, Zs = (m.Z,))

    # where every column is used
    m = lagged_model(rng, 10, 4:10, [1, 2, 3], 40)
    range(; T = m.T, a = m.a, P = m.P, lag = 4:10) = KalmanFilterTools.lagged_range(lag, T, m.P, a, P)
    @test range() == 4:10
    @test range(lag = 2:10) == 2:10
    @test range(lag = Base.OneTo(10)) == 1:10
    @test range(lag = nothing) == 1:10
    @test range(lag = 4:3) == 1:10
    @test range(lag = 5:10) == 1:10                    # misses a nonzero column
    @test_throws ArgumentError range(lag = 4:11)
    compare(m, 5:10; options = LAG_OPTIONS)
    for x in (Inf, NaN, 1e200)
        P = copy(m.P); P[7, 2] = x                     # a state that is not lagged
        @test range(P = P) == 1:10
        a = copy(m.a); a[1] = x
        @test range(a = a) == 1:10
        full, short = (run_filter(merge(m, (P = P,)), m.z, m.Y, nothing, 1, 0; kalman_tol = 1e-10, kw...) for kw in ((;), (; lagged_states = 4:10)))
        @test isequal(short, full)
    end
    # 2 x 2 and 3 x 3 matrices don't go through BLAS
    m = lagged_model(rng, 3, 2:3, [1], 40)
    @test KalmanFilterTools.lagged_range(2:3, m.T, m.P, m.a, m.P) == 1:3
    compare(m, 2:3; options = LAG_OPTIONS)
end
