# The switch to the steady-state Kalman filter (riccati_tol) of kalman_likelihood and
# univariate_kalman_likelihood, against plain transcriptions of MATLAB Dynare 7.2's
# kalman_filter.m + kalman_filter_ss.m, missing_observations_kalman_filter.m and
# univariate_kalman_filter.m + univariate_kalman_filter_ss.m (matlab/kalman/likelihood/).
# Dynare.jl compares the filters with MATLAB itself (test/parity/likelihood_filters there).
using KalmanFilterTools
using LinearAlgebra
using Test

pseudo3(n, m, s) = [sin(1.3 * i + 2.9 * j + s) + 0.4 * cos(2.3 * i * j + s) for i in 1:n, j in 1:m]

matlab_max(x) = (y = filter(!isnan, x); isempty(y) ? NaN : maximum(y))

# kalman_filter.m / missing_observations_kalman_filter.m and kalman_filter_ss.m: minus twice the
# log density of each period (with the constant) and the first period of the steady-state filter.
# With kalman_tol, MATLAB's test of F: where rcond(F) < kalman_tol (and F rescaled by its diagonal is
# well conditioned, as in every case here) F is inverted rescaled
# (rescale_prediction_error_covariance)
function ref_multivariate(Y, pattern, Z, H, T, R, Q, a, P, riccati_tol; kalman_tol = nothing)
    ny, nobs = size(Y)
    QQ = R * Q * R'
    nmmo = 1
    for t in 1:nobs
        length(pattern[t]) < ny && (nmmo = t + 1)
    end
    lik = zeros(nobs)
    oldK = fill(Inf, size(T, 1) * ny)
    K = zeros(size(T, 1), ny)
    iF = zeros(ny, ny)
    log_dF = 0.0
    t = 1
    notsteady = true
    while notsteady && t <= nobs
        d = pattern[t]
        if isempty(d)
            a = T * a
            P = T * P * T' + QQ
        else
            z = Z[d, :]
            v = Y[d, t] - z * a
            F = z * P * z' + H[d, d]
            if kalman_tol !== nothing && KalmanFilterTools.matlab_rcond(F) < kalman_tol
                sig = sqrt.(diag(F))
                @assert all(diag(F) .>= kalman_tol) && KalmanFilterTools.matlab_rcond(F ./ (sig * sig')) >= kalman_tol
                log_dF = log(det(F ./ (sig * sig'))) + 2 * sum(log.(sig))
                iF = inv(F ./ (sig * sig')) ./ (sig * sig')
            else
                log_dF = log(det(F))
                iF = inv(F)
            end
            lik[t] = log_dF + v' * iF * v + length(d) * log(2π)
            K = P * z' * iF
            P = T * (P - K * z * P) * T' + QQ
            a = T * (a + K * v)
            if t >= nmmo
                notsteady = matlab_max(abs.(vec(K) .- oldK)) > riccati_tol
                oldK = vec(K)
            end
        end
        t += 1
    end
    start_ss = t
    while t <= nobs
        v = Y[:, t] - Z * a
        a = T * (a + K * v)
        lik[t] = v' * iF * v + log_dF + ny * log(2π)
        t += 1
    end
    return lik, start_ss
end

# univariate_kalman_filter.m and univariate_kalman_filter_ss.m: minus twice the log density of
# each observation and the first period of the steady-state filter
function ref_univariate(Y, pattern, Z, H1, T, R, Q, a, P, kalman_tol, riccati_tol)
    ny, nobs = size(Y)
    QQ = R * Q * R'
    nmmo = 1
    for t in 1:nobs
        length(pattern[t]) < ny && (nmmo = t + 1)
    end
    lik = zeros(nobs, ny)
    K = fill(NaN, size(T, 1), ny)
    oldK = fill(Inf, length(K))
    t = 1
    notsteady = true
    while notsteady && t <= nobs
        d = pattern[t]
        P = (P + P') / 2
        for (i, j) in enumerate(d)
            pe = Y[j, t] - dot(Z[j, :], a)
            PZ = P * Z[j, :]
            Fi = dot(Z[j, :], PZ) + H1[j]
            if Fi > kalman_tol
                Ki = PZ / Fi
                t >= nmmo && (K[:, i] = Ki)
                lik[t, i] = log(Fi) + pe^2 / Fi + log(2π)
                a = a + Ki * pe
                P = P - PZ * Ki'
                P = (P + P') / 2
            end
        end
        a = T * a
        P = T * P * T' + QQ
        if t >= nmmo
            notsteady = matlab_max(abs.(vec(K) .- oldK)) > riccati_tol
            oldK = copy(vec(K))   # K is updated in place: no alias
        end
        t += 1
    end
    start_ss = t
    while t <= nobs
        PP = P
        for i in 1:ny
            pe = Y[i, t] - dot(Z[i, :], a)
            PPZ = PP * Z[i, :]
            Fi = dot(Z[i, :], PPZ) + H1[i]
            if Fi > kalman_tol
                Ki = PPZ / Fi
                a = a + Ki * pe
                PP = PP - PPZ * Ki'
                lik[t, i] = log(Fi) + pe^2 / Fi + log(2π)
            end
        end
        a = T * a
        t += 1
    end
    return lik, start_ss
end

@testset "switch to the steady-state filter (riccati_tol)" begin
    T = [0.9 0.1 0 0; 0 0.5 0.2 0; 0 0 0.3 0.1; 0.05 0 0 0.7]
    R = [1.0 0; 0 1; 0.5 0; 0 0.3]
    Q = [1.0 0.2; 0.2 0.5]
    Z = [1.0 0 1 0; 0 1 0 0]
    H = Matrix(Diagonal([0.1, 0.2]))
    ns, ny, nobs = 4, 2, 120
    Y = pseudo3(ny, nobs, 0.3)
    QQ = R * Q * R'
    P0 = reshape((I - kron(T, T)) \ vec(QQ), ns, ns)
    full = [collect(1:ny) for t in 1:nobs]
    # missing observations in periods 3 (one variable), 7 (both) and 15 (one)
    gaps = [t == 3 ? [2] : t == 7 ? Int[] : t == 15 ? [1] : collect(1:ny) for t in 1:nobs]
    Ym = Matrix{Union{Missing, Float64}}(Y)
    for t in 1:nobs, i in 1:ny
        i in gaps[t] || (Ym[i, t] = missing)
    end
    rel(x, y) = maximum(abs.(x .- y) ./ max.(1.0, abs.(y)))

    @testset "multivariate, riccati_tol = $tol" for tol in (1e-4, 1e-6, 1e-8)
        ws = KalmanLikelihoodWs(ny, ns, 2, nobs)
        r = Ref(0)
        ll = kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws;
                               kalman_tol = 1e-10, riccati_tol = tol, steady_state_start = r)
        lik_ref, t_ref = ref_multivariate(Y, full, Z, H, T, R, Q, zeros(ns), copy(P0), tol)
        @test r[] == t_ref
        @test 1 < r[] <= nobs
        @test rel(ws.lik .+ ny * log(2π), lik_ref) < 1e-11
        @test ll ≈ -0.5 * sum(lik_ref) rtol = 1e-12
        # with missing observations: the test starts after the last missing observation
        wsm = KalmanLikelihoodWs(ny, ns, 2, nobs)
        rm = Ref(0)
        llm = kalman_likelihood(Ym, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, wsm, gaps;
                                kalman_tol = 1e-10, riccati_tol = tol, steady_state_start = rm)
        likm_ref, tm_ref = ref_multivariate(Ym, gaps, Z, H, T, R, Q, zeros(ns), copy(P0), tol)
        @test rm[] == tm_ref
        @test rm[] >= 18
        @test rel(wsm.lik, likm_ref) < 1e-11
        @test llm ≈ -0.5 * sum(likm_ref) rtol = 1e-12
    end

    @testset "univariate, riccati_tol = $tol" for tol in (1e-4, 1e-6, 1e-8)
        for (YY, pat, tmin) in ((Y, full, 3), (Ym, gaps, 18))
            r = Ref(0)
            ll, lik = univariate_kalman_likelihood(YY, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, pat;
                                                   riccati_tol = tol, steady_state_start = r)
            lik_ref, t_ref = ref_univariate(YY, pat, Z, diag(H), T, R, Q, zeros(ns), copy(P0), 1e-10, tol)
            @test r[] == t_ref
            @test tmin <= r[] <= nobs
            @test rel(2 .* lik, lik_ref) < 1e-11
            @test ll ≈ -0.5 * sum(lik_ref) rtol = 1e-12
        end
    end

    @testset "earliest switch, no switch, off" begin
        # any gain is converged with a huge tolerance, except at the first test (oldK = Inf): the
        # steady-state filter starts in period 3 (missing observations: 3 periods after the last
        # one with a gap, period 15)
        ws = KalmanLikelihoodWs(ny, ns, 2, nobs)
        r = Ref(0)
        kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10, riccati_tol = 1e300,
                          steady_state_start = r)
        @test r[] == 3
        kalman_likelihood(Ym, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws, gaps; kalman_tol = 1e-10,
                          riccati_tol = 1e300, steady_state_start = r)
        @test r[] == 18
        univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, full; riccati_tol = 1e300,
                                     steady_state_start = r)
        @test r[] == 3
        univariate_kalman_likelihood(Ym, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, gaps;
                                     riccati_tol = 1e300, steady_state_start = r)
        @test r[] == 18
        # a start after period 1 (after diffuse periods): the test starts there
        kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 5, nobs, 0, ws; kalman_tol = 1e-10, riccati_tol = 1e300,
                          steady_state_start = r)
        @test r[] == 7
        # riccati_tol = Inf: MATLAB's `Inf > Inf` is false, so even the first test finds the gain steady
        kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10, riccati_tol = Inf,
                          steady_state_start = r)
        @test r[] == 2
        univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, full; riccati_tol = Inf,
                                     steady_state_start = r)
        @test r[] == 2
        # riccati_tol = 0: the gain never repeats bit for bit here; last + 1 means no switch
        kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, 30, 0, ws; kalman_tol = 1e-10, riccati_tol = 0.0,
                          steady_state_start = r)
        @test r[] == 31
        # off (negative or not given): bit-identical to the full filter, and the full filter is the
        # limit of a small tolerance
        ws1 = KalmanLikelihoodWs(ny, ns, 2, nobs)
        ws2 = KalmanLikelihoodWs(ny, ns, 2, nobs)
        ll1 = kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws1; kalman_tol = 1e-10)
        ll2 = kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws2; kalman_tol = 1e-10,
                                riccati_tol = -1.0, steady_state_start = r)
        @test ll1 === ll2
        @test ws1.lik == ws2.lik
        @test r[] == nobs + 1
        ll3 = kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws2; kalman_tol = 1e-10,
                                riccati_tol = 1e-12)
        @test abs(ll3 - ll1) < 1e-8
        llu1, liku1 = univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, full)
        llu2, liku2 = univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, full;
                                                   riccati_tol = -1.0)
        @test llu1 === llu2 && liku1 == liku2
        llu3, _ = univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(ns), P0, 1, nobs, 0, 1e-10, full;
                                               riccati_tol = 1e-12)
        @test abs(llu3 - llu1) < 1e-8
    end

    @testset "MATLAB's max skips NaN" begin
        # a gain made only of NaN (no observation with a positive forecast error variance) is
        # steady; NaN entries are left out of the comparison
        oldK = fill(Inf, 2, 2)
        @test KalmanFilterTools.riccati_steady!(oldK, fill(NaN, 2, 2), 1e-6)
        oldK = [1.0 NaN; 2.0 3.0]
        @test KalmanFilterTools.riccati_steady!(oldK, [1.0 5.0; 2.0 NaN], 1e-6)
        @test !KalmanFilterTools.riccati_steady!(oldK, [1.0 5.0; 2.5 1.0], 1e-6)
        @test oldK == [1.0 5.0; 2.5 1.0]
    end

    @testset "badly scaled F, riccati_tol = $tol" for tol in (-1.0, 1e-4, 1e-6)
        # the second observable times 1e8: rcond(F) about 1e-16, F rescaled well conditioned. MATLAB's
        # kalman_filter.m inverts F rescaled and tests the gain in every period; until 0.1.12-DEV
        # kalman_likelihood took a per-period univariate step there (rcond of the Cholesky factor
        # below 1e-12): no gain, no switch
        s = 1e8
        D = Diagonal([1.0, s])
        Ys, Zs, Hs = D * Y, D * Z, D * H * D
        Yms = Matrix{Union{Missing, Float64}}(D * coalesce.(Ym, 0.0))
        for t in 1:nobs, i in 1:ny
            ismissing(Ym[i, t]) && (Yms[i, t] = missing)
        end
        F1 = Zs * P0 * Zs' + Hs
        @test KalmanFilterTools.matlab_rcond(F1) < 1e-14
        @test KalmanFilterTools.rcond(Matrix(cholesky(Symmetric(F1)).U)) < 1e-12
        for (YY, pat) in ((Ys, full), (Yms, gaps))
            ws = KalmanLikelihoodWs(ny, ns, 2, nobs)
            r = Ref(0)
            ll = YY === Ys ?
                 kalman_likelihood(YY, Zs, Hs, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws;
                                   kalman_tol = 1e-10, riccati_tol = tol, steady_state_start = r) :
                 kalman_likelihood(YY, Zs, Hs, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws, pat;
                                   kalman_tol = 1e-10, riccati_tol = tol, steady_state_start = r)
            lik_ref, t_ref = ref_multivariate(YY, pat, Zs, Hs, T, R, Q, zeros(ns), copy(P0), tol; kalman_tol = 1e-10)
            @test r[] == (tol < 0 ? nobs + 1 : t_ref)
            tol < 0 || @test r[] <= nobs
            lik = YY === Ys ? ws.lik .+ ny * log(2π) : ws.lik
            @test rel(lik, lik_ref) < 1e-11
            @test ll ≈ -0.5 * sum(lik_ref) rtol = 1e-12
        end
    end

    @testset "no allocation in the steady-state periods" begin
        ws = KalmanLikelihoodWs(ny, ns, 2, nobs)
        f(ws, tol) = kalman_likelihood(Y, Z, H, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10,
                                       riccati_tol = tol)
        f(ws, 1e-6); f(ws, -1.0)
        @test @allocated(f(ws, 1e-6)) <= @allocated(f(ws, -1.0))
        # nor with a badly scaled F (there MATLAB's exact conditioning test, badly_conditioned_F, runs in
        # every period and allocates, with or without the switch, as before 0.1.12-DEV)
        D = Diagonal([1.0, 1e8])
        Ys, Zs, Hs = D * Y, D * Z, D * H * D
        g(ws, tol) = kalman_likelihood(Ys, Zs, Hs, T, R, Q, zeros(ns), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10,
                                       riccati_tol = tol)
        g(ws, 1e-6); g(ws, -1.0)
        @test @allocated(g(ws, 1e-6)) <= @allocated(g(ws, -1.0))
    end
end
