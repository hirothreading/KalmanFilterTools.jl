# The Kalman smoother against exact Gaussian conditioning: for a small model, the joint
# distribution of all states and observations is Gaussian with a covariance built directly from
# the state space, so E(alpha_t | y_1, ..., y_n) and Var(alpha_t | y_1, ..., y_n) follow by
# conditioning, without any recursion (checks alphah and Valpha, Durbin and Koopman 4.44).
using KalmanFilterTools
using LinearAlgebra
using Test

@testset "smoother against Gaussian conditioning" begin
    # deterministic numbers in [-1, 1] (no Random dependency); the identity holds for any data
    counter = Ref(0)
    function draw(dims...)
        n = prod(dims)
        v = [sin(1.3 * (counter[] + i)^1.7) for i in 1:n]
        counter[] += n
        return reshape(v, dims...)
    end
    ns, ny, np, nobs = 3, 2, 2, 6
    T = 0.5 * draw(ns, ns)
    T ./= max(1.0, 1.2 * maximum(abs.(eigvals(T))))   # stable
    R = draw(ns, np)
    X = draw(np, np)
    Q = Matrix(Symmetric(X * X' + I))
    Z = draw(ny, ns)
    for (label, H) in (("no measurement error", zeros(ny, ny)), ("measurement error", 0.3 * Matrix(1.0I, ny, ny)))
        a1 = zeros(ns)
        X1 = draw(ns, ns)
        P1 = Matrix(Symmetric(X1 * X1' + I))
        # alpha = (alpha_1, ..., alpha_n): alpha_t = T^(t-1) alpha_1 + sum_{s<t} T^(t-1-s) R eta_s
        A = zeros(ns * nobs, ns * nobs)                   # Cov(alpha)
        Tp(k) = k == 0 ? Matrix(1.0I, ns, ns) : T^k
        for t in 1:nobs, u in 1:nobs
            C = Tp(t - 1) * P1 * Tp(u - 1)'
            for s in 1:(min(t, u) - 1)
                C += Tp(t - 1 - s) * R * Q * R' * Tp(u - 1 - s)'
            end
            A[(t - 1) * ns .+ (1:ns), (u - 1) * ns .+ (1:ns)] = C
        end
        Zb = kron(Matrix(1.0I, nobs, nobs), Z)
        Syy = Zb * A * Zb' + kron(Matrix(1.0I, nobs, nobs), H)
        Say = A * Zb'
        y = vec(draw(ny * nobs))
        mean_exact = Say * (Syy \ y)
        var_exact = A - Say * (Syy \ Say')
        Y = reshape(y, ny, nobs)
        a = zeros(ns, nobs + 1); a[:, 1] = a1
        att = zeros(ns, nobs)
        P = zeros(ns, ns, nobs + 1); P[:, :, 1] = P1
        Ptt = zeros(ns, ns, nobs)
        alphah = zeros(ns, nobs)
        epsilonh = zeros(ny, nobs)
        etah = zeros(np, nobs)
        Valpha = zeros(ns, ns, nobs)
        Vepsilon = zeros(ny, ny, nobs)
        Veta = zeros(np, np, nobs)
        ws = KalmanSmootherWs{Float64, Int64}(ny, ns, np, nobs)
        kalman_smoother!(Y, zeros(ny), Z, H, zeros(ns), T, R, Q, a, att, P, Ptt, alphah, epsilonh,
                         etah, Valpha, Vepsilon, Veta, 1, nobs, 0, ws, [collect(1:ny) for t in 1:nobs])
        @testset "$label" begin
            for t in 1:nobs
                idx = (t - 1) * ns .+ (1:ns)
                @test alphah[:, t] ≈ mean_exact[idx] rtol = 1e-9
                # without measurement error the data nearly pin the state down, and both
                # computations lose digits to cancellation in absolute terms: an absolute
                # tolerance on the scale of the unconditional variance of alpha_t
                @test isapprox(Valpha[:, :, t], var_exact[idx, idx]; rtol = 1e-9,
                               atol = 1e-10 * opnorm(A[idx, idx]))
            end
        end
    end
end
