# Kalman filters of the likelihood as MATLAB Dynare 7.2 runs them (matlab/kalman/likelihood/,
# Dynare Team, GPL-3+): the test of a badly conditioned forecast error variance of kalman_filter.m
# and missing_observations_kalman_filter.m (used by kalman_likelihood with the keyword kalman_tol),
# the univariate filter (univariate_kalman_filter.m), and the diffuse filters (kalman_filter_d.m,
# missing_observations_kalman_filter_d.m, univariate_kalman_filter_d.m). The steady-state filters
# (riccati_tol) are not ported: these filters run the full recursion in every period (MATLAB with
# riccati_tol = -1). Plain dense linear algebra, in the order of the MATLAB code.

# MATLAB's rcond: reciprocal condition number in the 1-norm, from the LU decomposition (LAPACK
# dgetrf and dgecon); 0 for an exactly singular matrix
function matlab_rcond(A::AbstractMatrix{T}) where {T <: AbstractFloat}
    n = size(A, 1)
    n == 0 && return T(Inf)
    B = Matrix{T}(A)
    anorm = opnorm(B, 1)
    F = lu!(B; check = false)
    for i in 1:n
        iszero(F.factors[i, i]) && return zero(T)
    end
    isfinite(anorm) || return T(NaN)
    return LAPACK.gecon!('1', F.factors, anorm)
end

# MATLAB's rank(A, tol): the number of singular values larger than tol
matlab_rank(A::AbstractMatrix, tol) = isempty(A) ? 0 : count(>(tol), svdvals(Matrix(A)))

# LAPACK dpocon: estimate of the reciprocal condition number (1-norm) of a symmetric positive
# definite matrix from its Cholesky factor U (upper triangle of `U`), without allocation
function pocon_upper(U::StridedMatrix{Float64}, anorm::Float64, work::Vector{Float64}, iwork::Vector{LinearAlgebra.BlasInt})
    n = size(U, 1)
    rcond = Ref{Float64}(0.0)
    info = Ref{LinearAlgebra.BlasInt}(0)
    ccall((LinearAlgebra.BLAS.@blasfunc(dpocon_), LinearAlgebra.libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ref{Float64}, Ref{Float64},
           Ptr{Float64}, Ptr{LinearAlgebra.BlasInt}, Ptr{LinearAlgebra.BlasInt}, Clong),
          'U', n, U, max(1, stride(U, 2)), anorm, rcond, work, iwork, info, 1)
    return rcond[]
end

"""
    needs_conditioning_test(F, cholF, info, kalman_tol, ws)

Whether `badly_conditioned_F` must be evaluated: always when the Cholesky decomposition of `F`
failed (`info != 0`); otherwise only when LAPACK's estimate of the reciprocal condition number
from the Cholesky factor is below `1e4 * kalman_tol` (both this estimate and MATLAB's, from the LU
decomposition, approximate the same number, within a small factor; the margin leaves the exact
test to `badly_conditioned_F` wherever it could fail). Uses the work arrays of `ws`, no allocation.
"""
function needs_conditioning_test(F::AbstractMatrix{Float64}, cholF::StridedMatrix{Float64}, info::Integer,
                                 kalman_tol::Real, ws)
    info != 0 && return true
    n = size(F, 1)
    n == 0 && return false
    anorm = opnorm(F, 1)
    isfinite(anorm) || return true
    return pocon_upper(cholF, anorm, ws.rcond_work, ws.rcond_iwork) < 1e4 * kalman_tol
end

"""
    badly_conditioned_F(F, kalman_tol)

The test of matlab/kalman/likelihood/kalman_filter.m (Dynare 7.2,
`rescale_prediction_error_covariance = false`): the forecast error variance `F` is badly
conditioned if `rcond(F) < kalman_tol` and, after scaling by its standard deviations, a diagonal
element is below `kalman_tol` or the reciprocal condition number of the scaled matrix is below
`kalman_tol`. (MATLAB then rescales `F` when only the first test fails; the multivariate step is
the same up to rounding.)
"""
function badly_conditioned_F(F::AbstractMatrix{T}, kalman_tol::Real) where {T <: AbstractFloat}
    n = size(F, 1)
    n == 0 && return false
    matlab_rcond(F) < kalman_tol || return false
    for i in 1:n
        F[i, i] < kalman_tol && return true
    end
    Fs = Matrix{T}(undef, n, n)
    for j in 1:n, i in 1:n
        Fs[i, j] = F[i, j] / (sqrt(F[i, i]) * sqrt(F[j, j]))
    end
    return matlab_rcond(Fs) < kalman_tol
end

"""
    univariate_kalman_likelihood(Y, Z, H1, T, R, Q, a, P, start, last, presample, kalman_tol,
                                 data_pattern) -> (loglik, lik)

The univariate Kalman filter (each observed variable in turn, Durbin and Koopman (2012) section
6.4), ported from matlab/kalman/likelihood/univariate_kalman_filter.m (Dynare 7.2, without the
steady-state filter). `Z` is the selection matrix (observed variable × state), `H1` the diagonal
of the variance of the measurement errors (a correlated one must be put in the state vector
first), `a`, `P` the mean and variance of the state in period `start` (not modified),
`data_pattern[t]` the observed rows in period t. An observation whose forecast error variance is
at most `kalman_tol` is skipped; a negative one gives `loglik = NaN`. Returns the log likelihood
of the periods after the first `presample` and `lik`, (last - start + 1) × ny: minus the log
density of each observation, `lik[s, i]` for the i-th observed variable of period start + s - 1
(MATLAB's `lik`; the columns of a period with missing observations are filled from the first).
"""
function univariate_kalman_likelihood(Y::AbstractMatrix{X}, Z::AbstractMatrix{U}, H1::AbstractVector{U},
                                      T::AbstractMatrix{U}, R::AbstractMatrix{U}, Q::AbstractMatrix{U},
                                      a0::AbstractVector{U}, P0::AbstractMatrix{U}, start::Integer,
                                      last::Integer, presample::Integer, kalman_tol::Real,
                                      data_pattern::AbstractVector{<:AbstractVector{<:Integer}}) where {U <: AbstractFloat, X <: Union{AbstractFloat, Missing}}
    ny = size(Y, 1)
    smpl = last - start + 1
    QQ = R * Q * transpose(R)
    a = Vector{U}(a0)
    P = Matrix{U}(P0)
    lik = zeros(U, smpl, ny)
    l2pi = log(2 * pi)
    for t in start:last
        s = t - start + 1
        d_index = data_pattern[t]
        P = (P + transpose(P)) / 2
        for (i, j) in enumerate(d_index)
            zi = Z[j, :]
            prediction_error = Y[j, t] - dot(zi, a)
            PZ = P * zi
            Fi = dot(zi, PZ) + H1[j]
            if Fi > kalman_tol
                Ki = PZ / Fi
                lik[s, i] = log(Fi) + (prediction_error * prediction_error) / Fi + l2pi
                a = a + Ki * prediction_error
                P = P - PZ * transpose(Ki)
                P = (P + transpose(P)) / 2
            elseif Fi < 0
                return (U(NaN), lik)
            end
        end
        a = T * a
        P = T * P * transpose(T) + QQ
    end
    lik .*= 0.5
    return (-sum(view(lik, (1 + presample):smpl, :)), lik)
end

"""
    kalman_filter_d_likelihood(Y, Z, H, T, R, Q, a, Pinf, Pstar, start, last, presample,
                               kalman_tol, diffuse_kalman_tol, data_pattern; missing_observations)
        -> (dloglik, dlik, a, Pstar, d)

The multivariate diffuse Kalman filter of the first periods (Durbin and Koopman (2012) section
5.2), ported from matlab/kalman/likelihood/kalman_filter_d.m and, with
`missing_observations = true`, missing_observations_kalman_filter_d.m (Dynare 7.2; the two differ
in the test that ends the diffuse periods, rank of `Z Pinf Z'` or of `Pinf`, and in where the
constant `log(2π)` is added). Returns the log likelihood of the diffuse periods after the first
`presample` (`-Inf` when `Finf` is singular but not zero, or `Fstar` is singular: MATLAB's
`dLIK = Inf`, the caller then runs the univariate diffuse filter; `NaN` when the filter never
leaves the diffuse periods), `dlik` (minus the log density of each diffuse period), the mean and
`Pstar` of the state in period `start + d`, and the number of diffuse periods `d`.
"""
function kalman_filter_d_likelihood(Y::AbstractMatrix{X}, Z::AbstractMatrix{U}, H::AbstractMatrix{U},
                                    T::AbstractMatrix{U}, R::AbstractMatrix{U}, Q::AbstractMatrix{U},
                                    a0::AbstractVector{U}, Pinf0::AbstractMatrix{U}, Pstar0::AbstractMatrix{U},
                                    start::Integer, last::Integer, presample::Integer, kalman_tol::Real,
                                    diffuse_kalman_tol::Real, data_pattern::AbstractVector{<:AbstractVector{<:Integer}};
                                    missing_observations::Bool = false) where {U <: AbstractFloat, X <: Union{AbstractFloat, Missing}}
    ny = size(Y, 1)
    smpl = last - start + 1
    QQ = R * Q * transpose(R)
    a = Vector{U}(a0)
    Pinf = Matrix{U}(Pinf0)
    Pstar = Matrix{U}(Pstar0)
    dlik = zeros(U, smpl)
    l2pi = log(2 * pi)
    t = start
    s = 0
    diffuse(Pinf) = missing_observations ? matlab_rank(Pinf, diffuse_kalman_tol) > 0 :
                                           matlab_rank(Z * Pinf * transpose(Z), diffuse_kalman_tol) > 0
    while diffuse(Pinf) && t <= last
        s = t - start + 1
        d_index = data_pattern[t]
        if missing_observations && isempty(d_index)
            a = T * a
            Pstar = T * Pstar * transpose(T) + QQ
            Pinf = T * Pinf * transpose(T)
        else
            ZZ = Z[d_index, :]
            v = Vector{U}(Y[d_index, t]) - ZZ * a
            Finf = ZZ * Pinf * transpose(ZZ)
            c = missing_observations ? length(d_index) * l2pi : zero(U)
            if matlab_rcond(Finf) < diffuse_kalman_tol
                if !all(abs.(Finf) .< diffuse_kalman_tol)
                    # rank-deficient but not zero
                    return (U(-Inf), dlik[1:s], a, Pstar, s)
                else
                    Fstar = ZZ * Pstar * transpose(ZZ) + H[d_index, d_index]
                    matlab_rcond(Fstar) < kalman_tol && return (U(-Inf), dlik[1:s], a, Pstar, s)
                    iFstar = inv(Fstar)
                    dFstar = det(Fstar)
                    Kstar = Pstar * transpose(ZZ) * iFstar
                    dlik[s] = log(dFstar) + dot(v, iFstar * v) + c
                    Pinf = T * Pinf * transpose(T)
                    Pstar = T * (Pstar - Pstar * transpose(ZZ) * transpose(Kstar)) * transpose(T) + QQ
                    a = T * (a + Kstar * v)
                end
            else
                dlik[s] = log(det(Finf)) + c
                iFinf = inv(Finf)
                Kinf = Pinf * transpose(ZZ) * iFinf
                Fstar = ZZ * Pstar * transpose(ZZ) + H[d_index, d_index]
                Kstar = (Pstar * transpose(ZZ) - Kinf * Fstar) * iFinf
                Pstar = T * (Pstar - Pstar * transpose(ZZ) * transpose(Kinf) - Pinf * transpose(ZZ) * transpose(Kstar)) * transpose(T) + QQ
                Pinf = T * (Pinf - Pinf * transpose(ZZ) * transpose(Kinf)) * transpose(T)
                a = T * (a + Kinf * v)
            end
        end
        t += 1
    end
    t > last && return (U(NaN), dlik[1:s], a, Pstar, s)
    dlik = dlik[1:s]
    dlik = missing_observations ? 0.5 .* dlik : 0.5 .* (dlik .+ ny * l2pi)
    return (-sum(view(dlik, (1 + presample):s)), dlik, a, Pstar, s)
end

"""
    univariate_kalman_filter_d_likelihood(Y, Z, H1, T, R, Q, a, Pinf, Pstar, start, last,
                                          presample, kalman_tol, diffuse_kalman_tol, data_pattern)
        -> (dloglik, dlik, a, Pstar, d)

The univariate diffuse Kalman filter of the first periods (Durbin and Koopman (2012) section
6.4), ported from matlab/kalman/likelihood/univariate_kalman_filter_d.m (Dynare 7.2). `H1` is the
diagonal of the variance of the measurement errors. Returns the log likelihood of the diffuse
periods after the first `presample` (`NaN` for a negative forecast error variance or when the
filter never leaves the diffuse periods), `dlik` (d × ny: minus the log density of each
observation, by observed variable), the mean and `Pstar` of the state in period `start + d` and
the number of diffuse periods `d`.
"""
function univariate_kalman_filter_d_likelihood(Y::AbstractMatrix{X}, Z::AbstractMatrix{U}, H1::AbstractVector{U},
                                               T::AbstractMatrix{U}, R::AbstractMatrix{U}, Q::AbstractMatrix{U},
                                               a0::AbstractVector{U}, Pinf0::AbstractMatrix{U}, Pstar0::AbstractMatrix{U},
                                               start::Integer, last::Integer, presample::Integer, kalman_tol::Real,
                                               diffuse_kalman_tol::Real,
                                               data_pattern::AbstractVector{<:AbstractVector{<:Integer}}) where {U <: AbstractFloat, X <: Union{AbstractFloat, Missing}}
    ny = size(Y, 1)
    smpl = last - start + 1
    QQ = R * Q * transpose(R)
    a = Vector{U}(a0)
    Pinf = Matrix{U}(Pinf0)
    Pstar = Matrix{U}(Pstar0)
    dlikk = zeros(U, smpl)
    llik = zeros(U, smpl, ny)
    newRank = matlab_rank(Pinf, diffuse_kalman_tol)
    l2pi = log(2 * pi)
    t = start
    s = 0
    while newRank > 0 && t <= last
        s = t - start + 1
        for j in data_pattern[t]
            Zi = Z[j, :]
            prediction_error = Y[j, t] - dot(Zi, a)
            Fstar = dot(Zi, Pstar * Zi) + H1[j]
            Finf = dot(Zi, Pinf * Zi)
            Kstar = Pstar * Zi
            if Finf > diffuse_kalman_tol && newRank > 0
                Kinf = Pinf * Zi
                Kinf_Finf = Kinf / Finf
                a = a + Kinf_Finf * prediction_error
                Pstar = Pstar + Kinf * (transpose(Kinf_Finf) * (Fstar / Finf)) - Kstar * transpose(Kinf_Finf) -
                        Kinf_Finf * transpose(Kstar)
                Pinf = Pinf - Kinf * transpose(Kinf_Finf)
                llik[s, j] = log(Finf) + l2pi
                dlikk[s] += llik[s, j]
            elseif Fstar > kalman_tol
                llik[s, j] = log(Fstar) + (prediction_error * prediction_error / Fstar) + l2pi
                dlikk[s] += llik[s, j]
                a = a + Kstar * (prediction_error / Fstar)
                Pstar = Pstar - Kstar * (transpose(Kstar) / Fstar)
            elseif Fstar < 0 || Finf < 0
                return (U(NaN), llik[1:s, :], a, Pstar, s)
            end
        end
        a = T * a
        Pstar = T * Pstar * transpose(T) + QQ
        Pinf = T * Pinf * transpose(T)
        newRank > 0 && (newRank = matlab_rank(Z * Pinf * transpose(Z), diffuse_kalman_tol))
        t += 1
    end
    t > last && return (U(NaN), llik[1:s, :], a, Pstar, s)
    dlikk = 0.5 .* dlikk[1:s]
    llik = 0.5 .* llik[1:s, :]
    return (-sum(view(dlikk, (1 + presample):s)), llik, a, Pstar, s)
end
