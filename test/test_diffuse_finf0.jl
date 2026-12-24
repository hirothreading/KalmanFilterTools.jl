# The multivariate diffuse smoother in diffuse periods where no nonstationary variable is observed (Finf = 0) or
# nothing is observed, and where the data don't identify every diffuse state. Against the univariate smoother
# (univariate_kalman_smoother, a port of missing_DiffuseKalmanSmootherH3_Z.m of MATLAB Dynare 7.2; the same
# results in exact arithmetic), against the smoother from its definition with a flat prior on the diffuse states
# (generalized least squares) and against a smoother with a large finite initial variance. The variances are not compared
# with univariate_kalman_smoother where Finf = 0: as MATLAB's H3_Z, it leaves N1 unchanged at an observation with
# Finf = 0, where N1*L is right. The parity with MATLAB is tested in Dynare.jl
# (test/parity/covariance_checks/test_smoother_diffuse.jl).
using KalmanFilterTools
using LinearAlgebra
using Test

module DiffuseFinf0Test
using KalmanFilterTools, LinearAlgebra

pseudo(n, m, s) = [sin(1.7 * i + 2.3 * j + s) + 0.5 * cos(3.1 * i * j + s) for i in 1:n, j in 1:m]

function diffuse_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar1; variances = true, kwargs...)
    ny, nobs = size(Y)
    ns, np = size(R)
    pattern = [findall(!ismissing, view(Y, :, t)) for t in 1:nobs]
    n = variances ? nobs : 0
    r = (a = zeros(ns, nobs + 1), att = zeros(ns, nobs), P = zeros(ns, ns, nobs + 1), Ptt = zeros(ns, ns, nobs + 1),
         Pinf = zeros(ns, ns, nobs + 1), alphah = zeros(ns, nobs), epsilonh = zeros(ny, nobs), etah = zeros(np, nobs),
         V = zeros(ns, ns, n), Vepsilon = zeros(ny, ny, n), Veta = zeros(np, np, n), ws = DiffuseKalmanSmootherWs(ny, ns, np, nobs))
    r.Pinf[:, :, 1] = Pinf0
    r.P[:, :, 1] = Pstar1
    diffuse_kalman_smoother!(Y, zeros(ny), Z, H, zeros(ns), T, R, Q, r.a, r.att, r.Pinf, zeros(ns, ns, nobs + 1), r.P, r.Ptt,
                             r.alphah, r.epsilonh, r.etah, r.V, r.Vepsilon, r.Veta, 1, nobs, 0, 1e-8, r.ws, pattern; kwargs...)
    return r
end

# kalman_smoother! from the variance Pstar1 + kappa*Pinf0
function large_kappa(Y, Z, H, T, R, Q, Pinf0, Pstar1; kappa = 1e6)
    ny, nobs = size(Y)
    ns, np = size(R)
    pattern = [findall(!ismissing, view(Y, :, t)) for t in 1:nobs]
    r = (alphah = zeros(ns, nobs), epsilonh = zeros(ny, nobs), etah = zeros(np, nobs), V = zeros(ns, ns, nobs),
         Vepsilon = zeros(ny, ny, nobs), Veta = zeros(np, np, nobs))
    P = zeros(ns, ns, nobs + 1)
    P[:, :, 1] = Pstar1 + kappa * Pinf0
    kalman_smoother!(Y, zeros(ny), Z, H, zeros(ns), T, R, Q, zeros(ns, nobs + 1), zeros(ns, nobs), P, zeros(ns, ns, nobs),
                     r.alphah, r.epsilonh, r.etah, r.V, r.Vepsilon, r.Veta, 1, nobs, 0, KalmanSmootherWs(ny, ns, np, nobs), pattern)
    return r
end

# E(α_t | y) and Var(α_t | y) from the definition: the states of all periods are A*δ + u, u ~ N(0, W), with a flat
# prior on δ, the diffuse part of the state of period 1
function flat_prior(Y, Z, H, T, R, Q, Pinf0, Pstar1)
    ny, nobs = size(Y)
    ns = size(T, 1)
    block(t) = (ns * (t - 1) + 1):(ns * t)
    diffuse = findall(!iszero, diag(Pinf0))
    A = zeros(ns * nobs, length(diffuse))
    W = zeros(ns * nobs, ns * nobs)
    At = Matrix{Float64}(I, ns, ns)[:, diffuse]
    P = Matrix(Pstar1)
    for t in 1:nobs
        A[block(t), :] = At
        C = copy(P)
        for s in t:nobs
            W[block(s), block(t)] = C
            W[block(t), block(s)] = C'
            C = T * C
        end
        At = T * At
        P = T * P * T' + R * Q * R'
    end
    rows = [(i, t) for t in 1:nobs for i in 1:ny if !ismissing(Y[i, t])]
    ZZ = zeros(length(rows), ns * nobs)
    for (k, (i, t)) in enumerate(rows)
        ZZ[k, block(t)] = Z[i, :]
    end
    HH = [t == s ? H[i, j] : 0.0 for (i, t) in rows, (j, s) in rows]
    iS = inv(Symmetric(ZZ * W * ZZ' + HH))
    X = ZZ * A
    y = [Float64(Y[i, t]) for (i, t) in rows]
    Vd = inv(Symmetric(X' * iS * X))
    d = Vd * (X' * (iS * y))
    G = W * ZZ' * iS
    B = A - G * X
    V = W - G * ZZ * W + B * Vd * B'
    return (alphah = reshape(A * d + G * (y - X * d), ns, nobs), V = cat([V[block(t), block(t)] for t in 1:nobs]...; dims = 3))
end

# univariate_kalman_smoother, correlated measurement errors in the state vector (DK (2012), 6.4.3)
function univariate(Y, Z, H, T, R, Q, Pinf0, Pstar0)
    ny, nobs = size(Y)
    ns, np = size(R)
    b(A, B) = cat(A, B; dims = (1, 2))
    O = zeros(ny, ny)
    pattern = [findall(!ismissing, view(Y, :, t)) for t in 1:nobs]
    u = univariate_kalman_smoother(Y, [Z I(ny)], zeros(ny), b(T, O), b(R, Matrix(1.0I, ny, ny)), b(Q, H), zeros(ns + ny),
                                   b(Pinf0, O), b(Pstar0, H), 1e-12, 1e-8, pattern; state_uncertainty = true)
    k = 1:ns
    return (alphah = u.alphahat[k, :], att = u.att[k, :], a = u.a1[k, :], etah = u.etahat[1:np, :], epsilonh = u.etahat[(np + 1):end, :],
            V = u.V[k, k, :], d = u.d)
end
end

@testset "diffuse smoother, periods with Finf = 0" begin
    D = DiffuseFinf0Test
    # a local linear trend (level x1, slope x2: T is not symmetric), a random walk x3, a VAR(1) (x4, x5)
    T = [1.0 1 0 0 0; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 0.6 0.2; 0 0 0 0.1 0.5]
    R = [1.0 0 0 0; 0 0.3 0 0; 0 0 1 0.5; 0.4 0 1 0; 0 0.2 0.3 1]
    Q = [0.8 0.1 0 0; 0.1 0.5 0 0; 0 0 1.0 0.3; 0 0 0.3 0.6]
    Z = [0.0 0 0 1 0; 0 0 0 0.3 1; 1 0 0 0.5 0; 0 0 1 0 1]
    ns, ny, nobs = 5, 4, 25
    Pinf0 = Matrix(Diagonal([1.0, 1, 1, 0, 0]))
    Ts, Rs = T[4:5, 4:5], R[4:5, :]
    Ps = zeros(2, 2)
    for _ in 1:500
        Ps = Ts * Ps * Ts' + Rs * Q * Rs'
    end
    Pstar0 = zeros(5, 5)
    Pstar0[4:5, 4:5] = Ps
    # the variance of period 1 (period 0 is a step of the filter)
    Pstar1 = T * Pstar0 * T' + R * Q * R'
    H0 = zeros(ny, ny)
    H1 = Matrix(Diagonal([0.2, 0.1, 0.3, 0.4]))
    H2 = H1 + [0 0.05 0 0.03; 0.05 0 0.04 0; 0 0.04 0 0; 0.03 0 0 0]
    Y = Matrix{Union{Missing, Float64}}(D.pseudo(ny, nobs, 0.4))
    Y[3, 9] = missing
    Y[:, 14] .= missing
    Ya, Yb = copy(Y), copy(Y)
    # a: Finf = 0 in periods 1 and 2, then the two nonstationary series alone, y1 y2, and the third diffuse state
    Ya[3:4, 1:2] .= missing
    Ya[1:2, 3] .= missing
    Ya[3:4, 4] .= missing
    Ya[[1, 2, 4], 5] .= missing
    # b: nothing in periods 1 and 3
    Yb[:, [1, 3]] .= missing
    Yb[1:2, 2] .= missing
    Yb[3:4, 4] .= missing
    Yb[[1, 2, 4], 5] .= missing
    gap(x, y) = maximum(abs.(x .- y) ./ max.(1.0, abs.(y)); init = 0.0)
    for (label, y) in (("a", Ya), ("b", Yb)), (i, H) in enumerate((H0, H1, H2))
        @testset "sample $label, H$(i - 1)" begin
            r = D.diffuse_smooth(y, Z, H, T, R, Q, Pinf0, Pstar1; kalman_tol = 1e-12)
            # the periods with Finf = 0 took the multivariate step, not the univariate one
            finf0 = [t for t in 1:5 if all(ismissing, y[3:4, t])]
            @test length(finf0) >= 3
            @test all(all(iszero, r.ws.K0[1:count(!ismissing, y[:, t]), :, t]) for t in finf0)
            @test !any(isnan, r.ws.cholF[1, 1, [t for t in finf0 if any(!ismissing, y[:, t])]])
            u = D.univariate(y, Z, H, T, R, Q, Pinf0, Pstar0)
            @test u.d == 5
            @test gap(r.a, u.a) < 1e-9
            @test gap(r.att, u.att) < 1e-9
            @test gap(r.alphah, u.alphah) < 1e-9
            f = D.flat_prior(y, Z, H, T, R, Q, Pinf0, Pstar1)
            @test gap(r.alphah, f.alphah) < 1e-8
            @test gap(r.V, f.V) < 1e-8
            @test gap(u.V[:, :, 6:end], f.V[:, :, 6:end]) < 1e-8
            @test gap(r.etah[:, 1:(end - 1)], u.etah[:, 2:end]) < 1e-9
            observed = findall(!ismissing, y)
            @test gap(r.epsilonh[observed], u.epsilonh[observed]) < 1e-9
            # identities: the measurement and the state equations
            @test gap((Z * r.alphah + r.epsilonh)[observed], Float64.(y[observed])) < 1e-9
            @test gap(T * r.alphah[:, 1:(end - 1)] + R * r.etah[:, 1:(end - 1)], r.alphah[:, 2:end]) < 1e-9
            # the limit of a large initial variance, also for the variances of the shocks and measurement errors
            k = D.large_kappa(y, Z, H, T, R, Q, Pinf0, Pstar1)
            @test gap(r.alphah, k.alphah) < 1e-3
            @test gap(r.V, k.V) < 1e-3
            @test gap(r.Veta, k.Veta) < 1e-3
            for t in finf0
                o = findall(!ismissing, y[:, t])
                @test gap(r.Vepsilon[o, o, t], k.Vepsilon[o, o, t]) < 1e-3
            end
            # without the variances: the same bits
            r0 = D.diffuse_smooth(y, Z, H, T, R, Q, Pinf0, Pstar1; variances = false, kalman_tol = 1e-12)
            @test r0.alphah == r.alphah && r0.etah == r.etah && r0.epsilonh == r.epsilonh
        end
    end

    @testset "several diffuse periods with Finf > 0: the variances" begin
        # the trend y3 alone in periods 1 and 2, y4 from period 3 (N2 with the transpose of N1)
        y = copy(Y)
        y[[1, 2, 4], 1:2] .= missing
        y[1:3, 3] .= missing
        r = D.diffuse_smooth(y, Z, H1, T, R, Q, Pinf0, Pstar1; kalman_tol = 1e-12)
        @test !any(isnan, r.ws.cholF[1, 1, 1:3]) && all(t -> !iszero(r.ws.K0[1, :, t]), 1:3)
        u = D.univariate(y, Z, H1, T, R, Q, Pinf0, Pstar0)
        @test u.d == 3
        @test gap(r.alphah, u.alphah) < 1e-9
        @test gap(r.V, u.V) < 1e-9
        @test gap(r.V, D.flat_prior(y, Z, H1, T, R, Q, Pinf0, Pstar1).V) < 1e-8
        k = D.large_kappa(y, Z, H1, T, R, Q, Pinf0, Pstar1)
        for (t, i) in ((1, 3), (2, 3), (3, 4))
            @test gap(r.Vepsilon[i, i, t], k.Vepsilon[i, i, t]) < 1e-4
        end
    end

    @testset "a singular Fstar where Finf = 0" begin
        # two series that are the same combination of the stationary states: MATLAB runs the univariate smoother
        Zs = [0.0 0 0 1 0; 0 0 0 1 0; 1 0 0 0.5 0; 0 0 1 0 1]
        @test_throws UnivariateSmootherRequired D.diffuse_smooth(Ya, Zs, H0, T, R, Q, Pinf0, Pstar1; kalman_tol = 1e-10)
    end

    @testset "diffuse states that the data don't identify" begin
        # only the sum of the random walk x3 and of a second one, x1 without slope: rank(Pinf) stays 1
        Tu = copy(T)
        Tu[1, 2] = 0
        Pu = Matrix(Diagonal([1.0, 0, 1, 0, 0]))
        Tu[2, 2] = 0
        Zu = [0.0 0 0 1 0; 0 0 0 0.3 1; 1 0 1 0.5 0]
        P1 = Tu * Pstar0 * Tu' + R * Q * R'
        for (y, finf0) in ((Y[1:3, :], false), (Ya[1:3, :], true))
            r = D.diffuse_smooth(y, Zu, H1[1:3, 1:3], Tu, R, Q, Pu, P1; kalman_tol = 1e-12)
            u = D.univariate(y, Zu, H1[1:3, 1:3], Tu, R, Q, Pu, Pstar0)
            @test u.d < nobs
            @test gap(r.alphah, u.alphah) < 1e-9
            finf0 || @test gap(r.V, u.V) < 1e-9
            @test gap(r.etah[:, 1:(end - 1)], u.etah[:, 2:end]) < 1e-9
        end
    end

    @testset "every period diffuse" begin
        # the second nonstationary series is never observed
        y = copy(Y)
        y[4, :] .= missing
        r = D.diffuse_smooth(y, Z, H1, T, R, Q, Pinf0, Pstar1; kalman_tol = 1e-12)
        u = D.univariate(y, Z, H1, T, R, Q, Pinf0, Pstar0)
        @test u.d == nobs
        @test gap(r.alphah, u.alphah) < 1e-9
        @test gap(r.V, u.V) < 1e-9
    end
end
