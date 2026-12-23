# The likelihood filters as MATLAB Dynare runs them (src/dynare_likelihood.jl): the univariate filter
# against the multivariate one, the diffuse filters against a filter with a large finite initial
# variance, and the stop of kalman_likelihood at a singular forecast error variance (kalman_tol).
# Dynare.jl compares them with MATLAB Dynare 7.2 (test/parity/likelihood_filters there).
using KalmanFilterTools
using LinearAlgebra
using Test

pseudo2(n, m, s) = [sin(1.3 * i + 2.9 * j + s) + 0.4 * cos(2.3 * i * j + s) for i in 1:n, j in 1:m]

@testset "Dynare likelihood filters" begin
    # a stationary model: 3 states, 2 observed variables, uncorrelated measurement errors
    T = [0.9 0.1 0; 0 0.5 0.2; 0 0 0.3]
    R = Matrix{Float64}(I, 3, 3)
    Q = Matrix(Diagonal([1.0, 0.5, 0.8]))
    Z = [1.0 0 1; 0 1 0]
    H = Matrix(Diagonal([0.1, 0.2]))
    nobs = 40
    Y = pseudo2(2, nobs, 0.1)
    pattern = [collect(1:2) for t in 1:nobs]
    QQ = R * Q * R'
    P0 = reshape((I - kron(T, T)) \ vec(QQ), 3, 3)
    @testset "univariate = multivariate" begin
        ws = KalmanLikelihoodWs(2, 3, 3, nobs)
        llm = kalman_likelihood(Y, Z, H, T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10)
        llu, lik = univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(3), P0, 1, nobs, 0, 1e-10, pattern)
        @test llu ≈ llm rtol = 1e-12
        @test -sum(lik) ≈ llu
        # per period, the sum over the observed variables is the multivariate contribution
        @test vec(sum(lik; dims = 2)) ≈ 0.5 .* (ws.lik .+ 2 * log(2π)) rtol = 1e-10
        # presample
        llu4, _ = univariate_kalman_likelihood(Y, Z, diag(H), T, R, Q, zeros(3), P0, 1, nobs, 4, 1e-10, pattern)
        @test llu4 ≈ -sum(lik[5:end, :])
        # without kalman_tol the result is the same as before
        ws2 = KalmanLikelihoodWs(2, 3, 3, nobs)
        @test kalman_likelihood(Y, Z, H, T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws2) == llm
    end
    @testset "singular forecast error variance" begin
        # two identical observed variables, no measurement error: F singular in every period
        Z2 = [1.0 0 0; 1.0 0 0]
        Y2 = vcat(Y[1:1, :], Y[1:1, :])
        ws = KalmanLikelihoodWs(2, 3, 3, nobs)
        @test kalman_likelihood(Y2, Z2, zeros(2, 2), T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10) == -Inf
        # the univariate filter skips the second (redundant) observation: the likelihood of one
        llu, lik = univariate_kalman_likelihood(Y2, Z2, zeros(2), T, R, Q, zeros(3), P0, 1, nobs, 0, 1e-10, pattern)
        ws1 = KalmanLikelihoodWs(1, 3, 3, nobs)
        ll1 = kalman_likelihood(Y[1:1, :], Z2[1:1, :], zeros(1, 1), T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws1)
        @test llu ≈ ll1 rtol = 1e-10
        @test all(iszero, lik[:, 2])
        @test KalmanFilterTools.badly_conditioned_F([1.0 1.0; 1.0 1.0], 1e-10)
        @test !KalmanFilterTools.badly_conditioned_F([1.0 0.2; 0.2 1.0], 1e-10)
    end
    @testset "indefinite forecast error variance" begin
        # MATLAB Dynare 7.2 (kalman_filter.m) takes log(det(F)) and inv(F) whatever the signs of the
        # eigenvalues of F. Against the recursion written with complex logarithms:
        # each period's density, minus twice, without the constant
        function complex_filter(Y, Z, H, start_at)
            a = zeros(3)
            P = copy(P0)
            lik = zeros(ComplexF64, nobs)
            for t in 1:nobs
                i = findall(!ismissing, Y[:, t])
                z = Z[i, :]
                v = Vector{Float64}(Y[i, t]) - z * a
                F = z * P * z' + H[i, i]
                lik[t] = isempty(i) ? 0 : log(complex(det(F))) + dot(v, F \ v) + length(i) * log(2π)
                K = P * z' / F
                a = T * (a + K * v)
                P = T * (P - K * z * P) * T' + QQ
            end
            return -0.5 * sum(lik[start_at:end])
        end
        Ym = Matrix{Union{Missing, Float64}}(Y)
        Ym[1, 3] = missing
        Ym[:, 7] .= missing
        patternm = [findall(!ismissing, Ym[:, t]) for t in 1:nobs]
        # variances of the measurement errors: one, two negative eigenvalues of F, and positive definite
        for (h, one) in (([-20.0, 0.2], true), ([-200.0, -90.0], false), ([0.1, 0.2], false)), presample in (0, 10)
            Hn = Matrix(Diagonal(h))
            for riccati_tol in (-1.0, 1e-14)
                flag = Ref(true)
                ws = KalmanLikelihoodWs(2, 3, 3, nobs)
                ref = complex_filter(Y, Z, Hn, presample + 1)
                ll = kalman_likelihood(Y, Z, Hn, T, R, Q, zeros(3), copy(P0), 1, nobs, presample, ws; kalman_tol = 1e-10,
                                       riccati_tol = riccati_tol, complex_likelihood = flag)
                @test flag[] == (imag(ref) != 0) == one
                @test ll ≈ real(ref) rtol = 1e-10
                # with missing observations (one observed variable with a negative variance: complex)
                ref = complex_filter(Ym, Z, Hn, presample + 1)
                flag = Ref(true)
                ll = kalman_likelihood(Ym, Z, Hn, T, R, Q, zeros(3), copy(P0), 1, nobs, presample, ws, patternm; kalman_tol = 1e-10,
                                       riccati_tol = riccati_tol, complex_likelihood = flag)
                @test flag[] == (imag(ref) != 0)
                @test ll ≈ real(ref) rtol = 1e-10
            end
        end
        # a selection vector for Z
        z = [1, 2]
        Zs = [1.0 0 0; 0 1 0]
        Hn = Matrix(Diagonal([-200.0, -90.0]))
        flag = Ref(false)
        ws = KalmanLikelihoodWs(2, 3, 3, nobs)
        @test kalman_likelihood(Y, z, Hn, T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10, complex_likelihood = flag) ≈
              kalman_likelihood(Y, Zs, Hn, T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws; kalman_tol = 1e-10, complex_likelihood = flag)
        @test !flag[]
        # without the flag, a negative determinant is an error, as before
        @test_throws DomainError kalman_likelihood(Y, Z, Matrix(Diagonal([-20.0, 0.2])), T, R, Q, zeros(3), copy(P0), 1, nobs, 0, ws;
                                                   kalman_tol = 1e-10)
        # badly scaled and indefinite: the determinant of F divided by its standard deviations
        F = [1e12 0.1 0.1; 0.1 0.06 0.03; 0.1 0.03 0.01]
        ld, negative, iF = KalmanFilterTools.indefinite_F(F, 1e-10)
        @test negative
        @test ld ≈ log(abs(det(big.(F)))) rtol = 1e-10
        @test iF ≈ inv(big.(F)) rtol = 1e-8
        @test isnan(KalmanFilterTools.indefinite_F([NaN 0.0; 0.0 1.0], 1e-10)[1])
    end
    @testset "certificate of the conditioning test" begin
        # needs_conditioning_test may skip the exact test only where MATLAB's rcond(F) >= kalman_tol:
        # symmetric positive definite matrices of sizes 1 to 7 with condition numbers from 1 to 1e14
        ws = KalmanLikelihoodWs(7, 7, 3, 1)
        nskip = 0
        nall = 0
        for n in 1:7, logκ in 0:0.5:14, s in 1:3
            Qm = Matrix(qr(pseudo2(n, n, s + logκ)).Q)
            λ = n == 1 ? [1.0] : 10.0 .^ range(0, -logκ; length = n)
            F = Qm * Diagonal(λ) * Qm'
            F = 1e-3 * (F + F') / 2
            U = copy(F)
            _, info = LinearAlgebra.LAPACK.potrf!('U', U)
            skip = !KalmanFilterTools.needs_conditioning_test(F, U, info, 1e-10, ws)
            nall += 1
            if skip
                nskip += 1
                @test KalmanFilterTools.matlab_rcond(F) >= 1e-10
            end
        end
        # the certificate holds for most of the well-conditioned matrices
        @test nskip > nall / 3
        # one observed variable: no exact test
        @test !KalmanFilterTools.needs_conditioning_test(fill(2.0, 1, 1), fill(sqrt(2.0), 1, 1), 0, 1e-10, ws)
        # a failed Cholesky decomposition: the exact test
        @test KalmanFilterTools.needs_conditioning_test([1.0 1.0; 1.0 1.0], [1.0 1.0; 1.0 0.0], 2, 1e-10, ws)
    end
    @testset "diffuse filters" begin
        # a random walk and a stationary state; y1 = x1 + x2, y2 = x1 + x3 (Finf = Z Pinf Z' singular)
        Td = [1.0 0 0; 0 0.7 0; 0 0 0.9]
        Zd = [1.0 1 0; 1 0 1]
        Hd = Matrix(Diagonal([0.05, 0.1]))
        Pinf = Matrix(Diagonal([1.0, 0, 0]))
        Pstar = Matrix(Diagonal([0.0, 0.5 / (1 - 0.49), 0.8 / (1 - 0.81)]))
        Yd = cumsum(pseudo2(2, nobs, 0.7); dims = 2)
        # the multivariate diffuse filter stops (Finf singular but not zero)
        dl, _, _, _, _ = kalman_filter_d_likelihood(Yd, Zd, Hd, Td, R, Q, zeros(3), Pinf, Pstar, 1, nobs, 0, 1e-10,
                                                    1e-6, pattern)
        @test dl == -Inf
        # the univariate diffuse filter, then the univariate filter: the limit of a large initial variance
        dl, dlik, a, P, d = univariate_kalman_filter_d_likelihood(Yd, Zd, diag(Hd), Td, R, Q, zeros(3), Pinf, Pstar, 1,
                                                                  nobs, 0, 1e-10, 1e-6, pattern)
        @test d == 1
        ll, _ = univariate_kalman_likelihood(Yd, Zd, diag(Hd), Td, R, Q, a, P, d + 1, nobs, 0, 1e-10, pattern)
        κ = 1e6
        llκ, _ = univariate_kalman_likelihood(Yd, Zd, diag(Hd), Td, R, Q, zeros(3), Pstar + κ * Pinf, 1, nobs, 0, 1e-10, pattern)
        # the diffuse likelihood drops log(κ)/2 of the diffuse observation (and the term of order 1/κ)
        @test ll + dl ≈ llκ + 0.5 * log(κ) rtol = 1e-5
        # one observed variable: the multivariate diffuse filter, as the univariate one
        Z1 = Zd[1:1, :]
        p1 = [[1] for t in 1:nobs]
        dlm, dlikm, am, Pm, dm = kalman_filter_d_likelihood(Yd[1:1, :], Z1, Hd[1:1, 1:1], Td, R, Q, zeros(3), Pinf, Pstar, 1,
                                                            nobs, 0, 1e-10, 1e-6, p1)
        dlu, dliku, au, Pu, du = univariate_kalman_filter_d_likelihood(Yd[1:1, :], Z1, [Hd[1, 1]], Td, R, Q, zeros(3), Pinf,
                                                                       Pstar, 1, nobs, 0, 1e-10, 1e-6, p1)
        @test dm == du == 1
        @test dlm ≈ dlu rtol = 1e-12
        @test am ≈ au rtol = 1e-10
        @test Pm ≈ Pu rtol = 1e-10
        # missing observations: the same with the second variable missing everywhere
        Ym = Matrix{Union{Missing, Float64}}(Yd)
        Ym[2, :] .= missing
        dlmm, _, amm, _, dmm = kalman_filter_d_likelihood(Ym, Zd, Hd, Td, R, Q, zeros(3), Pinf, Pstar, 1, nobs, 0, 1e-10,
                                                          1e-6, p1; missing_observations = true)
        @test dmm == 1
        @test dlmm ≈ dlm - 0.0 rtol = 1e-12
        @test amm ≈ am rtol = 1e-10
    end
end
