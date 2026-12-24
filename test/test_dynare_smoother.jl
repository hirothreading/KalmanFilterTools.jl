# The smoother as MATLAB Dynare runs it where the forecast error variance is not positive definite
# (src/dynare_smoother.jl; the keyword kalman_tol of kalman_filter!, kalman_smoother! and
# diffuse_kalman_smoother!) and the flag of a complex likelihood of kalman_filter_d_likelihood. The parity with
# MATLAB Dynare 7.2 is tested in Dynare.jl (test/parity/covariance_checks, test/parity/initial_estimation_checks).
using KalmanFilterTools
using LinearAlgebra
using Test

module DynareSmootherTest
using KalmanFilterTools, LinearAlgebra

# kalman_smoother! on y_t = Z α_t + ε_t, α_{t+1} = T α_t + R η_t
function smooth(Y, Z, H, T, R, Q, P1; diffuse = nothing, kwargs...)
    ny, nobs = size(Y)
    ns, np = size(R)
    pattern = [findall(!ismissing, view(Y, :, t)) for t in 1:nobs]
    r = (a = zeros(ns, nobs + 1), att = zeros(ns, nobs), P = zeros(ns, ns, nobs + 1), Ptt = zeros(ns, ns, nobs + 1),
         alphah = zeros(ns, nobs), epsilonh = zeros(ny, nobs), etah = zeros(np, nobs), Valpha = zeros(ns, ns, nobs),
         Vepsilon = zeros(ny, ny, nobs), Veta = zeros(np, np, nobs))
    r.P[:, :, 1] = P1
    c, d = zeros(ny), zeros(ns)
    if diffuse === nothing
        ws = KalmanSmootherWs(ny, ns, np, nobs)
        kalman_smoother!(Y, c, Z, H, d, T, R, Q, r.a, r.att, r.P, r.Ptt, r.alphah, r.epsilonh, r.etah, r.Valpha,
                         r.Vepsilon, r.Veta, 1, nobs, 0, ws, pattern; kwargs...)
    else
        ws = DiffuseKalmanSmootherWs(ny, ns, np, nobs)
        Pinf, Pinftt = zeros(ns, ns, nobs + 1), zeros(ns, ns, nobs + 1)
        Pinf[:, :, 1] = diffuse
        diffuse_kalman_smoother!(Y, c, Z, H, d, T, R, Q, r.a, r.att, Pinf, Pinftt, r.P, r.Ptt, r.alphah, r.epsilonh,
                                 r.etah, r.Valpha, r.Vepsilon, r.Veta, 1, nobs, 0, 1e-6, ws, pattern; kwargs...)
    end
    return r
end

# the smoother from its definition: the states and the observations of all periods as one vector; E(α | y) and
# Var(α | y) with the inverse of the variance matrix of the observations, whatever its signs
function stacked(Y, Z, H, T, R, Q, P1)
    ny, nobs = size(Y)
    ns = size(T, 1)
    V = zeros(ns * nobs, ns * nobs)
    block(t) = (ns * (t - 1) + 1):(ns * t)
    P = Matrix(P1)
    for t in 1:nobs
        C = copy(P)
        for s in t:nobs
            V[block(s), block(t)] = C
            V[block(t), block(s)] = C'
            C = T * C
        end
        P = T * P * T' + R * Q * R'
    end
    rows = [(i, t) for t in 1:nobs for i in 1:ny if !ismissing(Y[i, t])]
    ZZ = zeros(length(rows), ns * nobs)
    HH = zeros(length(rows), length(rows))
    for (k, (i, t)) in enumerate(rows)
        ZZ[k, block(t)] = Z[i, :]
        for (l, (j, s)) in enumerate(rows)
            t == s && (HH[k, l] = H[i, j])
        end
    end
    G = V * ZZ' * inv(ZZ * V * ZZ' + HH)
    m = G * [Y[i, t] for (i, t) in rows]
    W = V - G * ZZ * V
    return reshape(m, ns, nobs), cat([W[block(t), block(t)] for t in 1:nobs]...; dims = 3)
end
end

@testset "smoother: forecast error variance not positive definite" begin
    S = DynareSmootherTest
    ns, np, ny, nobs = 4, 3, 3, 12
    T = [0.6 0.1 0 0; 0 0.4 0.2 0; 0.1 0 0.8 0; 0 0.1 0 0.5]
    R = [1.0 0.5 0; 0.3 1.0 1.0; 0.1 0 1.0; 0.2 0.4 0.1]
    Z = [1.0 0 0 0; 0 1 0 0; 0 0 1 0]
    H0 = zeros(ny, ny)
    H1 = 0.001 * [2.0 1 0; 1 3 0; 0 0 1]
    lyap(Q) = (P = zeros(ns, ns); for _ in 1:2000; P = T * P * T' + R * Q * R'; end; (P + P') / 2)
    Y = Matrix{Union{Missing, Float64}}([sin(1.7 * i^2 + 2.3 * t) + cos(0.9 * i * t) for i in 1:ny, t in 1:nobs])
    Ym = copy(Y)
    Ym[1, 2] = missing
    Ym[2:3, 5] .= missing
    Ym[:, 7] .= missing
    Qpd = Matrix(0.01 * I(np))
    Qindef = 0.01 * [1.0 2.0 0; 2.0 1.0 0; 0 0 1.0]          # correlation 2: one negative eigenvalue

    @testset "positive definite: the same bits with kalman_tol" begin
        for y in (Y, Ym), H in (H0, H1)
            r0 = S.smooth(y, Z, H, T, R, Qpd, lyap(Qpd))
            for univariate in (false, true)
                r1 = S.smooth(y, Z, H, T, R, Qpd, lyap(Qpd); kalman_tol = 1e-10, univariate = univariate)
                @test all(isequal(getfield(r0, f), getfield(r1, f)) for f in keys(r0) if f != :Ptt)
            end
        end
    end

    @testset "indefinite" begin
        for y in (Y, Ym), H in (H0, H1)
            r = S.smooth(y, Z, H, T, R, Qindef, lyap(Qindef); kalman_tol = 1e-10)
            # an indefinite F with positive variances in some periods
            F = [Symmetric(Z * r.P[:, :, t] * Z' + H) for t in 1:nobs]
            @test any(!isposdef, F) && all(all(diag(f) .> 0) for f in F)
            m, W = S.stacked(y, Z, H, T, R, Qindef, lyap(Qindef))
            @test r.alphah ≈ m rtol = 1e-9
            @test r.Valpha ≈ W rtol = 1e-9
            obs = .!ismissing.(y)
            @test r.epsilonh[obs] ≈ (y - Z * r.alphah)[obs] atol = 1e-9
            # the state equation: α_{t+1} = T α_t + R η_t
            @test r.alphah[:, 2:end] ≈ T * r.alphah[:, 1:(end - 1)] + R * r.etah[:, 1:(end - 1)] rtol = 1e-9
            # a selection vector for Z
            H == H0 && y === Y && @test S.smooth(y, [1, 2, 3], H, T, R, Qindef, lyap(Qindef); kalman_tol = 1e-10).alphah ≈ m rtol = 1e-9
            @test_throws UnivariateSmootherRequired S.smooth(y, Z, H, T, R, Qindef, lyap(Qindef); kalman_tol = 1e-10, univariate = true)
        end
        # without kalman_tol: as before
        @test_throws DomainError S.smooth(Y, Z, H0, T, R, Qindef, lyap(Qindef))
    end

    @testset "singular or negative variance" begin
        for Q in (Diagonal([-1.0, 0.01, 0.01]), [0.01 0.01 0; 0.01 0.01 0; 0 0 0.0])
            @test_throws SingularForecastVariance S.smooth(Y, Z, H0, T, R, Matrix(Q), lyap(Matrix(Q)); kalman_tol = 1e-10)
        end
        @test occursin("singular in period 3", sprint(showerror, SingularForecastVariance(3)))
        @test occursin("univariate", sprint(showerror, UnivariateSmootherRequired(3)))
    end

    # univariate_kalman_smoother: dated as Dynare (e_t moves the state from t - 1 to t)
    pattern(y) = [findall(!ismissing, view(y, :, t)) for t in 1:nobs]
    @testset "univariate smoother, positive definite" begin
        H = Matrix(Diagonal([0.02, 0.0, 0.01]))
        for y in (Y, Ym)
            r = S.smooth(y, Z, H, T, R, Qpd, lyap(Qpd))
            u = univariate_kalman_smoother(y, Z, diag(H), T, R, Qpd, zeros(ns), zeros(ns, ns), lyap(Qpd), 1e-10, 1e-6, pattern(y);
                                           nk = 2, state_uncertainty = true, filter_covariance = true, decomposition = true)
            @test u.d == 0
            @test u.a1 ≈ r.a rtol = 1e-10
            @test u.att ≈ r.att rtol = 1e-10
            @test u.alphahat ≈ r.alphah rtol = 1e-10
            @test u.etahat[:, 2:end] ≈ r.etah[:, 1:(end - 1)] rtol = 1e-10
            @test u.V ≈ r.Valpha rtol = 1e-10
            @test u.P1 ≈ r.P rtol = 1e-10
            @test u.aK[2, :, 3:end] ≈ T * u.a1[:, 2:end] rtol = 1e-10
            @test u.PK[1, :, :, 2:(nobs + 1)] ≈ u.P1[:, :, 2:end] rtol = 1e-10
            @test u.alphahat[:, 1] ≈ T * u.alphahat0 + R * u.etahat[:, 1] rtol = 1e-10
            # smoother_redux: the variance of the states is the same
            v = univariate_kalman_smoother(y, Z, diag(H), T, R, Qpd, zeros(ns), zeros(ns, ns), lyap(Qpd), 1e-10, 1e-6, pattern(y);
                                           state_uncertainty = true, redux = true)
            @test v.V[1:ns, 1:ns, :] ≈ u.V rtol = 1e-10
            @test v.eetahat[:, nobs] ≈ u.etahat[:, nobs] rtol = 1e-10
        end
    end

    @testset "diffuse filter" begin
        # the third state a random walk, on which the others don't depend
        Td = copy(T)
        Td[:, 3] .= 0
        Td[3, :] = [0, 0, 1.0, 0]
        Rd = copy(R)
        Rd[3, :] = [0, 0, 1.0]
        Pinf = Matrix(Diagonal([0.0, 0, 1, 0]))
        Ts, Rs = copy(Td), copy(Rd)
        Ts[:, 3] .= 0
        Ts[3, :] .= 0
        Rs[3, :] .= 0
        Pstar = zeros(ns, ns)
        for _ in 1:2000
            Pstar = Ts * Pstar * Ts' + Rs * Qpd * Rs'
        end
        r = S.smooth(Y, Z, H0, Td, Rd, Qpd, Pstar; diffuse = Pinf, kalman_tol = 1e-10)
        r0 = S.smooth(Y, Z, H0, Td, Rd, Qpd, Pstar; diffuse = Pinf)
        @test r.alphah == r0.alphah && r.etah == r0.etah && r.att == r0.att
        u = univariate_kalman_smoother(Y, Z, zeros(ny), Td, Rd, Qpd, zeros(ns), Pinf, Pstar, 1e-10, 1e-6, pattern(Y))
        @test u.d == 1
        @test Z * u.alphahat ≈ Y rtol = 1e-10
        # with one series unobserved and Finf singular in the first period, MATLAB runs the univariate smoother
        @test_throws UnivariateSmootherRequired S.smooth(Y, Z, H0, Td, Rd, Qindef, Pstar; diffuse = Pinf, kalman_tol = 1e-10)
        # correlated measurement errors
        @test_throws UnivariateSmootherRequired S.smooth(Y, Z, H1, Td, Rd, Qpd, Pstar; diffuse = Pinf, kalman_tol = 1e-10)

        # the likelihood of the diffuse periods: Finf = 0 in the periods where only the stationary series are
        # observed, Fstar with a negative determinant there
        Yd = copy(Y)
        Yd[3, 1:2] .= missing
        Yd[1:2, 3] .= missing
        pat = pattern(Yd)
        lik(Q, presample; kwargs...) = kalman_filter_d_likelihood(Yd, Z, H0, Td, Rd, Q, zeros(ns), Pinf, Pstar, 1, nobs, presample,
                                                                  1e-10, 1e-6, pat; missing_observations = true, kwargs...)
        flag = Ref(true)
        l0 = lik(Qpd, 0)
        @test lik(Qpd, 0; complex_likelihood = flag) == l0 && !flag[]
        P2 = Pstar .+ 0.0
        P2[1, 2] = P2[2, 1] = 10 * sqrt(P2[1, 1] * P2[2, 2])       # an indefinite initial variance
        lik2(presample; kwargs...) = kalman_filter_d_likelihood(Yd, Z, H0, Td, Rd, Qpd, zeros(ns), Pinf, P2, 1, nobs, presample,
                                                                1e-10, 1e-6, pat; missing_observations = true, kwargs...)
        @test isfinite(lik2(0; complex_likelihood = flag)[1]) && flag[]
        @test_throws DomainError lik2(0)
        @test isfinite(lik2(3; complex_likelihood = flag)[1]) && !flag[]
    end
end
