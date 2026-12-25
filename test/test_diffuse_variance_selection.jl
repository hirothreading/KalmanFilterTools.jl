# 1. The variances of the smoothed states in the diffuse periods where an observation has Finf = 0, univariate
# recursions: the univariate step of diffuse_kalman_smoother_coda! (Finf singular) and univariate_kalman_smoother.
# Both are ported from missing_DiffuseKalmanSmootherH3_Z.m (MATLAB Dynare 7.2), which leaves N1 unchanged at such
# an observation; N1*L_i is right (N1 is the covariance of r1 and r0, and r0 becomes Z_i'*v_i/Fstar + L_i'*r0).
# Against the variance from its definition: Gaussian conditioning with a flat prior on the diffuse states.
# 2. A selection vector for Z with missing observations: filters and smoothers against the same model with the
# selection matrix, to rounding (tolerance 1e-10; the products with Z are not made in the same order).
using KalmanFilterTools
using LinearAlgebra
using Test

module DiffuseVarianceTest
using KalmanFilterTools, LinearAlgebra

pseudo(n, m, s) = [sin(1.7 * i + 2.3 * j + s) + 0.5 * cos(3.1 * i * j + s) for i in 1:n, j in 1:m]

gap(x, y) = maximum(abs.(x .- y) ./ max.(1.0, abs.(y)); init = 0.0)

data_pattern(Y) = [findall(!ismissing, view(Y, :, t)) for t in axes(Y, 2)]

# a local linear trend (level x1, slope x2: T is not symmetric), a random walk x3, a VAR(1) (x4, x5)
const T = [1.0 1 0 0 0; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 0.6 0.2; 0 0 0 0.1 0.5]
const R = [1.0 0 0 0; 0 0.3 0 0; 0 0 1 0.5; 0.4 0 1 0; 0 0.2 0.3 1]
const Q = [0.8 0.1 0 0; 0.1 0.5 0 0; 0 0 1.0 0.3; 0 0 0.3 0.6]
const Pinf0 = Matrix(Diagonal([1.0, 1, 1, 0, 0]))
const Pstar0 = let P = zeros(5, 5), Ts = copy(T), Rs = copy(R)
    Ts[1:3, :] .= 0
    Rs[1:3, :] .= 0
    for _ in 1:500
        P = Ts * P * Ts' + Rs * Q * Rs'
    end
    P
end
# the variance of period 1 (period 0 is a step of the filter)
const Pstar1 = T * Pstar0 * T' + R * Q * R'

# the arrays of a filter or smoother run; `diffuse`: from Pinf0 and P1, otherwise from the variance P1 alone
function run(Y, Z, H; diffuse = true, smoother = true, T = T, Pinf0 = Pinf0, P1 = Pstar1, c = zeros(size(Y, 1)), kwargs...)
    ny, nobs = size(Y)
    ns, np = size(R)
    d = zeros(ns)
    pattern = data_pattern(Y)
    a, att, P, Ptt = zeros(ns, nobs + 1), zeros(ns, nobs), zeros(ns, ns, nobs + 1), zeros(ns, ns, nobs + 1)
    Pinf, Pinftt = zeros(ns, ns, nobs + 1), zeros(ns, ns, nobs + 1)
    P[:, :, 1] = P1
    diffuse && (Pinf[:, :, 1] = Pinf0)
    alphah, epsilonh, etah = zeros(ns, nobs), zeros(ny, nobs), zeros(np, nobs)
    V, Vepsilon, Veta = zeros(ns, ns, nobs), zeros(ny, ny, nobs), zeros(np, np, nobs)
    ws = diffuse ? DiffuseKalmanSmootherWs(ny, ns, np, nobs) : KalmanSmootherWs(ny, ns, np, nobs)
    # nothing read before it is written
    for f in fieldnames(typeof(ws))
        x = getfield(ws, f)
        x isa Array{Float64} && fill!(x, NaN)
    end
    lik = if diffuse && smoother
        diffuse_kalman_smoother!(Y, c, Z, H, d, T, R, Q, a, att, Pinf, Pinftt, P, Ptt, alphah, epsilonh, etah, V, Vepsilon,
                                 Veta, 1, nobs, 0, 1e-8, ws, pattern; kwargs...)
    elseif diffuse
        diffuse_kalman_filter!(Y, c, Z, H, d, T, R, Q, a, att, Pinf, Pinftt, P, Ptt, 1, nobs, 0, 1e-8, ws, pattern)
    elseif smoother
        kalman_smoother!(Y, c, Z, H, d, T, R, Q, a, att, P, Ptt, alphah, epsilonh, etah, V, Vepsilon, Veta, 1, nobs, 0,
                         ws, pattern; kwargs...)
        -0.5 * sum(ws.lik)
    else
        kalman_filter!(Y, c, Z, H, d, T, R, Q, a, att, P, Ptt, 1, nobs, 0, ws, pattern; kwargs...)
    end
    arrays = (lik = [lik], a = a, att = att, P = P, Ptt = Ptt, Pinf = Pinf, Pinftt = Pinftt, alphah = alphah,
              epsilonh = epsilonh, etah = etah, V = V, Vepsilon = Vepsilon, Veta = Veta)
    # the periods of the univariate step
    return (arrays = arrays, univariate = [!isempty(pattern[t]) && isnan(ws.cholF[1, 1, t]) for t in 1:nobs])
end

# E(α_t | y) and Var(α_t | y) from the definition: the states of all periods are A*δ + u, u ~ N(0, W), with a flat
# prior on δ, the diffuse part of the state of period 1. In high precision: with unit roots the stacked system is ill
# conditioned, and its Float64 inverse gives the smoothed states to about 1e-8 only (on x86_64 the smoothers missed that
# reference by 1.26e-8 in sample c)
function flat_prior(Y, Z, H)
    B = BigFloat
    ny, nobs = size(Y)
    ns = size(T, 1)
    Tb, RQR, Zb, Hb = B.(T), B.(R) * B.(Q) * B.(R)', B.(Z), B.(H)
    block(t) = (ns * (t - 1) + 1):(ns * t)
    diffuse = findall(!iszero, diag(Pinf0))
    A = zeros(B, ns * nobs, length(diffuse))
    W = zeros(B, ns * nobs, ns * nobs)
    At = Matrix{B}(I, ns, ns)[:, diffuse]
    P = B.(Pstar1)
    for t in 1:nobs
        A[block(t), :] = At
        C = copy(P)
        for s in t:nobs
            W[block(s), block(t)] = C
            W[block(t), block(s)] = C'
            C = Tb * C
        end
        At = Tb * At
        P = Tb * P * Tb' + RQR
    end
    rows = [(i, t) for t in 1:nobs for i in 1:ny if !ismissing(Y[i, t])]
    ZZ = zeros(B, length(rows), ns * nobs)
    for (k, (i, t)) in enumerate(rows)
        ZZ[k, block(t)] = Zb[i, :]
    end
    HH = [t == s ? Hb[i, j] : zero(B) for (i, t) in rows, (j, s) in rows]
    iS = inv(ZZ * W * ZZ' + HH)
    X = ZZ * A
    y = [B(Y[i, t]) for (i, t) in rows]
    Vd = inv(X' * iS * X)
    d = Vd * (X' * (iS * y))
    G = W * ZZ' * iS
    D = A - G * X
    V = W - G * ZZ * W + D * Vd * D'
    return (alphah = Float64.(reshape(A * d + G * (y - X * d), ns, nobs)),
            V = Float64.(cat([V[block(t), block(t)] for t in 1:nobs]...; dims = 3)))
end

# the same where the data don't identify every diffuse state: Var(α_t | y) with the variance P1 + κ*Pinf in period 1 is
# V + κ*W + O(1/κ); V, the part that the diffuse smoothers give, from two values of κ in high precision
function finite_part(Y, Z, H, T, R, Q, Pinf, P1; kappa = big(10.0)^25)
    nobs, ns = size(Y, 2), size(T, 1)
    block(t) = (ns * (t - 1) + 1):(ns * t)
    rows = [(i, t) for t in 1:nobs for i in axes(Y, 1) if !ismissing(Y[i, t])]
    Tb, RQR = big.(T), big.(R) * big.(Q) * big.(R)'
    function conditional(k)
        W = zeros(BigFloat, ns * nobs, ns * nobs)
        P = big.(P1) + k * big.(Pinf)
        for t in 1:nobs
            C = copy(P)
            for s in t:nobs
                W[block(s), block(t)] = C
                W[block(t), block(s)] = C'
                C = Tb * C
            end
            P = Tb * P * Tb' + RQR
        end
        ZZ = zeros(BigFloat, length(rows), ns * nobs)
        for (j, (i, t)) in enumerate(rows)
            ZZ[j, block(t)] = Z[i, :]
        end
        HH = [t == s ? big(H[i, j]) : big(0.0) for (i, t) in rows, (j, s) in rows]
        G = W * ZZ'
        return W - G * ((ZZ * G + HH) \ G')
    end
    V = 2 * conditional(kappa) - conditional(2 * kappa)
    return cat([Float64.(V[block(t), block(t)]) for t in 1:nobs]...; dims = 3)
end

# four samples of the series y1, y2 (stationary) and y3, y4 (nonstationary)
function samples(nobs)
    Y = Matrix{Union{Missing, Float64}}(pseudo(4, nobs, 0.4))
    Y[3, 9] = missing
    Y[2, 10] = missing
    Y[:, 14] .= missing
    # Finf = 0 in periods 1 and 2, then the nonstationary series alone or with nothing else
    a = copy(Y)
    a[3:4, 1:2] .= missing
    a[1:2, 3] .= missing
    a[3:4, 4] .= missing
    a[[1, 2, 4], 5] .= missing
    # nothing in periods 1 and 3
    b = copy(Y)
    b[:, [1, 3]] .= missing
    b[1:2, 2] .= missing
    b[3:4, 4] .= missing
    b[[1, 2, 4], 5] .= missing
    # Finf singular, not 0, in periods 1 (y1 y2 y3), 3 (y1 y2 y4) and 4 (y2 y3), and Finf = 0 between them
    c = copy(Y)
    c[4, 1] = missing
    c[3:4, 2] .= missing
    c[3, 3] = missing
    c[[1, 4], 4] .= missing
    # one nonstationary series at a time, the last row not observed
    d = copy(Y)
    d[[1, 2, 4], 1:2] .= missing
    d[1:3, 3] .= missing
    return (a = a, b = b, c = c, d = d)
end
end

@testset "diffuse periods, observations with Finf = 0: the variances of the univariate recursions" begin
    D = DiffuseVarianceTest
    Z = [0.0 0 0 1 0; 0 0 0 0.3 1; 1 0 0 0.5 0; 0 0 1 0 1]
    for (label, Y) in pairs(D.samples(25)), (i, H) in enumerate((zeros(4, 4), Matrix(Diagonal([0.2, 0.1, 0.3, 0.4]))))
        @testset "sample $label, H$(i - 1)" begin
            f = D.flat_prior(Y, Z, H)
            u = univariate_kalman_smoother(Y, Z, diag(H), D.T, D.R, D.Q, zeros(5), D.Pinf0, D.Pstar0, 1e-12, 1e-8,
                                           D.data_pattern(Y); state_uncertainty = true)
            @test u.d in 3:5
            @test D.gap(u.alphahat, f.alphah) < 1e-9
            @test D.gap(u.V, f.V) < 1e-9
            # smoother_redux: the variance of the states is the same
            v = univariate_kalman_smoother(Y, Z, diag(H), D.T, D.R, D.Q, zeros(5), D.Pinf0, D.Pstar0, 1e-12, 1e-8,
                                           D.data_pattern(Y); state_uncertainty = true, redux = true)
            @test D.gap(v.V[1:5, 1:5, :], f.V) < 1e-9
            r = D.run(Y, Z, H; kalman_tol = 1e-12)
            # sample c: the univariate step with an observation where Finf = 0
            label == :c && @test findall(r.univariate) == [1, 3, 4]
            @test D.gap(r.arrays.alphah, f.alphah) < 1e-9
            @test D.gap(r.arrays.V, f.V) < 1e-9
        end
    end
end

@testset "the same with a combination of unit roots that the data don't identify" begin
    D = DiffuseVarianceTest
    # x1 and x3 random walks, only their sum observed: Finf is singular in the only diffuse period
    T, Pinf = copy(D.T), Matrix(Diagonal([1.0, 0, 1, 0, 0]))
    T[1:2, 2] .= 0
    P1 = T * D.Pstar0 * T' + D.R * D.Q * D.R'
    Z = [0.0 0 0 1 0; 0 0 0 0.3 1; 1 0 1 0.5 0]
    Y = D.samples(25).c[1:3, 1:8]
    for H in (zeros(3, 3), Matrix(Diagonal([0.2, 0.1, 0.3])))
        V = D.finite_part(Y, Z, H, T, D.R, D.Q, Pinf, P1)
        u = univariate_kalman_smoother(Y, Z, diag(H), T, D.R, D.Q, zeros(5), Pinf, D.Pstar0, 1e-12, 1e-8, D.data_pattern(Y);
                                       state_uncertainty = true)
        @test u.d == 1
        @test D.gap(u.V, V) < 1e-9
        r = D.run(Y, Z, H; T = T, Pinf0 = Pinf, P1 = P1, kalman_tol = 1e-12)
        @test findall(r.univariate) == [1]
        @test D.gap(r.arrays.V, V) < 1e-9
    end
end

@testset "a selection vector for Z with missing observations" begin
    D = DiffuseVarianceTest
    z = [4, 5, 1, 3]
    Z = Matrix(1.0I, 5, 5)[z, :]
    nobs = 25
    H1 = Matrix(Diagonal([0.2, 0.1, 0.3, 0.4]))
    H2 = H1 + [0 0.05 0 0.03; 0.05 0 0.04 0; 0 0.04 0 0; 0.03 0 0 0]
    function compare(x, y)
        @test x.univariate == y.univariate
        for f in keys(x.arrays)
            g = D.gap(getfield(x.arrays, f), getfield(y.arrays, f))
            g < 1e-10 || println("  $f: gap $g")
            @test g < 1e-10
        end
    end
    @testset "get_vZsmall" begin
        zt = [z z[[2, 1, 4, 3]]]
        for pattern in ([1, 2, 3, 4], [2, 4], [3], Int[]), t in 1:2
            n = length(pattern)
            small(Z...) = KalmanFilterTools.get_vZsmall(zeros(4, 5), zeros(Int, 4), Z[1], pattern, n, 4, Z[2:end]...)
            @test small(z, t) == small(z) == z[pattern]
            @test small(zt, t) == zt[pattern, t]
        end
    end
    # a nonzero constant in the measurement equation
    c = [0.1, -0.2, 0.3, 0.4]
    P1 = D.Pstar1 + 3 * D.Pinf0
    @testset "sample $label, H$(i - 1)" for (label, Y) in pairs(D.samples(nobs)), (i, H) in enumerate((zeros(4, 4), H1, H2))
        for smoother in (false, true)
            compare(D.run(Y, z, H; diffuse = false, smoother = smoother, P1 = P1, c = c),
                    D.run(Y, Z, H; diffuse = false, smoother = smoother, P1 = P1, c = c))
            # the univariate step needs a diagonal H
            label == :c && H === H2 && continue
            compare(D.run(Y, z, H; smoother = smoother, c = c), D.run(Y, Z, H; smoother = smoother, c = c))
        end
        # the likelihood
        pattern = D.data_pattern(Y)
        l(Z) = kalman_likelihood(Y, Z, H, D.T, D.R, D.Q, zeros(5), copy(P1), 1, nobs, 0, KalmanLikelihoodWs(4, 5, 4, nobs), pattern;
                                 kalman_tol = 1e-12)
        @test D.gap(l(z), l(Z)) < 1e-10
    end
    @testset "time-varying selection" begin
        zt = [t < 12 ? z[i] : z[[2, 1, 4, 3]][i] for i in 1:4, t in 1:nobs]
        Zt = [zt[i, t] == j ? 1.0 : 0.0 for i in 1:4, j in 1:5, t in 1:nobs]
        for Y in D.samples(nobs), smoother in (false, true), diffuse in (false, true)
            P = diffuse ? D.Pstar1 : P1
            compare(D.run(Y, zt, H1; smoother = smoother, diffuse = diffuse, P1 = P),
                    D.run(Y, Zt, H1; smoother = smoother, diffuse = diffuse, P1 = P))
        end
    end
    @testset "a singular F, the univariate step of the filter" begin
        # x4 observed twice, without measurement error
        z2, H0 = [4, 5, 4, 3], zeros(4, 4)
        Z2 = Matrix(1.0I, 5, 5)[z2, :]
        for Y0 in D.samples(nobs)
            Y = copy(Y0)
            both = [t for t in 1:nobs if !ismissing(Y[1, t]) && !ismissing(Y[3, t])]
            Y[3, both] = Y[1, both]
            Y[2, both[2]] = missing
            x = D.run(Y, z2, H0; diffuse = false, smoother = false, P1 = P1)
            compare(x, D.run(Y, Z2, H0; diffuse = false, smoother = false, P1 = P1))
            # the same filter as univariate_kalman_smoother's
            u = univariate_kalman_smoother(Y, Z2, zeros(4), D.T, D.R, D.Q, zeros(5), zeros(5, 5), P1, 1e-12, 1e-8, D.data_pattern(Y))
            @test D.gap(x.arrays.att, u.att) < 1e-8
            @test D.gap(x.arrays.a, u.a1) < 1e-8
        end
    end
end
