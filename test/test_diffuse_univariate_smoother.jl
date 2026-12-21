# The univariate step of the diffuse Kalman smoother (diffuse_kalman_smoother_coda!, taken when
# Finf is singular: more observed variables than diffuse states), against the smoothing
# identities, the variant without the N matrices and a smoother with a large finite initial
# variance. Reference: matlab/kalman/missing_DiffuseKalmanSmootherH3_Z.m (Dynare 7.2).
using KalmanFilterTools
using LinearAlgebra
using Test

# deterministic pseudo-random numbers (no Random dependency in the test environment)
pseudo(n, m, s) = [sin(1.7 * i + 2.3 * j + s) + 0.5 * cos(3.1 * i * j + s) for i in 1:n, j in 1:m]

function simulate(Z, H, T, R, Q, nobs, s)
    ns, np = size(R)
    ny = size(Z, 1)
    e = pseudo(np, nobs, s)
    u = pseudo(ny, nobs, s + 1)
    x = zeros(ns)
    Y = zeros(ny, nobs)
    cQ = cholesky(Symmetric(Q)).L
    for t in 1:nobs
        x = T * x + R * (cQ * e[:, t])
        Y[:, t] = Z * x + sqrt.(diag(H)) .* u[:, t]
    end
    return Y
end

# runs diffuse_kalman_smoother! (with or without the variances), returns alphah, etah, epsilonh
function diffuse_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, data_pattern; variances = true)
    ny, nobs = size(Y)
    ns, np = size(R)
    a = zeros(ns, nobs + 1)
    att = zeros(ns, nobs)
    Pinf = zeros(ns, ns, nobs + 1)
    Pinftt = zeros(ns, ns, nobs + 1)
    Pstar = zeros(ns, ns, nobs + 1)
    Pstartt = zeros(ns, ns, nobs + 1)
    Pinf[:, :, 1] .= Pinf0
    Pstar[:, :, 1] .= Pstar0
    alphah = zeros(ns, nobs)
    epsilonh = zeros(ny, nobs)
    etah = zeros(np, nobs)
    Valpha = variances ? zeros(ns, ns, nobs) : zeros(ns, ns, 0)
    Vepsilon = zeros(ny, ny, 0)
    Veta = variances ? zeros(np, np, nobs) : zeros(np, np, 0)
    ws = DiffuseKalmanSmootherWs(ny, ns, np, nobs)
    diffuse_kalman_smoother!(Y, zeros(ny), Z, H, zeros(ns), T, R, Q, a, att, Pinf, Pinftt, Pstar, Pstartt,
                             alphah, epsilonh, etah, Valpha, Vepsilon, Veta, 1, nobs, 0, 1e-8, ws, data_pattern)
    univariate = [isnan(ws.cholF[1, 1, t]) for t in 1:nobs]
    return (alphah = alphah, etah = etah, epsilonh = epsilonh, univariate = univariate, r0 = copy(ws.r_1))
end

# the same model with a large finite initial variance Pstar + kappa*Pinf (kalman_smoother!)
function large_kappa_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, data_pattern; kappa = 1e7)
    ny, nobs = size(Y)
    ns, np = size(R)
    a = zeros(ns, nobs + 1)
    att = zeros(ns, nobs)
    P = zeros(ns, ns, nobs + 1)
    Ptt = zeros(ns, ns, nobs)
    P[:, :, 1] .= Pstar0 .+ kappa .* Pinf0
    alphah = zeros(ns, nobs)
    epsilonh = zeros(ny, nobs)
    etah = zeros(np, nobs)
    ws = KalmanSmootherWs(ny, ns, np, nobs)
    kalman_smoother!(Y, zeros(ny), Z, H, zeros(ns), T, R, Q, a, att, P, Ptt, alphah, epsilonh, etah,
                     zeros(ns, ns, 0), zeros(ny, ny, 0), zeros(np, np, 0), 1, nobs, 0, ws, data_pattern)
    return (alphah = alphah, etah = etah)
end

relgap(a, b) = maximum(abs.(a .- b) ./ max.(1.0, abs.(b)))

@testset "univariate diffuse smoother" begin
    # model A: x1 random walk, x2 and x3 AR(1); y1 = x1 + x2, y2 = x1 + x3: one diffuse state, two
    # observed variables, so Finf = Z*Pinf*Z' = [1 1; 1 1] is singular in period 1
    T = [1.0 0 0; 0 0.7 0; 0 0 0.9]
    R = Matrix{Float64}(I, 3, 3)
    Q = Matrix(Diagonal([1.0, 0.5, 0.8]))
    Z = [1.0 1 0; 1 0 1]
    Pinf0 = Matrix(Diagonal([1.0, 0, 0]))
    Pstar0 = Matrix(Diagonal([0.0, 0.5 / (1 - 0.49), 0.8 / (1 - 0.81)]))
    nobs = 30
    for (label, H) in (("no measurement error", zeros(2, 2)), ("measurement errors", Matrix(Diagonal([0.1, 0.2]))))
        @testset "model A, $label" begin
            Y = simulate(Z, H, T, R, Q, nobs, 0.3)
            pattern = [collect(1:2) for t in 1:nobs]
            s = diffuse_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, pattern)
            @test s.univariate[1]                     # the case under test
            # smoothed states and shocks: alphah_{t+1} = T*alphah_t + R*etah_t (DK dating of etah)
            @test maximum(abs.(s.alphah[:, 2:end] .- (T * s.alphah[:, 1:end-1] .+ R * s.etah[:, 1:end-1]))) < 1e-10
            # measurement: y_t = Z*alphah_t + epsilonh_t
            @test maximum(abs.(Y .- Z * s.alphah .- s.epsilonh)) < 1e-10
            # the step without the N matrices (raised a DimensionMismatch) gives the same results
            s0 = diffuse_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, pattern; variances = false)
            @test s0.alphah ≈ s.alphah atol = 1e-12
            @test s0.etah ≈ s.etah atol = 1e-12
            @test s0.r0 ≈ s.r0 atol = 1e-12
            # the limit of a smoother with a large initial variance on the diffuse state
            k = large_kappa_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, pattern)
            @test relgap(s.alphah, k.alphah) < 1e-5
            @test relgap(s.etah, k.etah) < 1e-5
        end
    end

    # model B: two random walks and an AR(1); in period 1 only y1 is observed (multivariate
    # diffuse step), in period 2 both, with Finf = [0 0; 0 1] singular: the univariate step in a
    # period after the first, following a multivariate diffuse step
    T = [1.0 0 0; 0 1 0; 0 0 0.5]
    R = Matrix{Float64}(I, 3, 3)
    Q = Matrix(Diagonal([1.0, 0.7, 0.4]))
    Z = [1.0 0 1; 1 1 0]
    H = Matrix(Diagonal([0.05, 0.1]))
    Pinf0 = Matrix(Diagonal([1.0, 1, 0]))
    Pstar0 = Matrix(Diagonal([0.0, 0, 0.4 / (1 - 0.25)]))
    @testset "model B, univariate step in period 2" begin
        Y = Matrix{Union{Missing, Float64}}(simulate(Z, H, T, R, Q, nobs, 1.1))
        Y[2, 1] = missing
        pattern = [findall(!ismissing, Y[:, t]) for t in 1:nobs]
        s = diffuse_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, pattern)
        @test !s.univariate[1]
        @test s.univariate[2]
        @test maximum(abs.(s.alphah[:, 2:end] .- (T * s.alphah[:, 1:end-1] .+ R * s.etah[:, 1:end-1]))) < 1e-10
        for t in 1:nobs, i in pattern[t]
            @test abs(Y[i, t] - dot(Z[i, :], s.alphah[:, t]) - s.epsilonh[i, t]) < 1e-10
        end
        s0 = diffuse_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, pattern; variances = false)
        @test s0.alphah ≈ s.alphah atol = 1e-12
        @test s0.etah ≈ s.etah atol = 1e-12
        k = large_kappa_smooth(Y, Z, H, T, R, Q, Pinf0, Pstar0, pattern)
        @test relgap(s.alphah, k.alphah) < 1e-5
        @test relgap(s.etah, k.etah) < 1e-5
    end
end
