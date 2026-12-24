# The Kalman smoother as MATLAB Dynare 7.2 runs it where the forecast error variance F of a period is not
# positive definite (matlab/kalman/DsgeSmoother.m, missing_DiffuseKalmanSmootherH1_Z.m,
# missing_DiffuseKalmanSmootherH3_Z.m, Dynare Team, GPL-3+). kalman_filter!, kalman_smoother! and
# diffuse_kalman_smoother! follow it with the keyword kalman_tol; without it they are unchanged.

"""
    SingularForecastVariance(period)

With the keyword `kalman_tol`, `kalman_filter!` (and the smoothers) stop with this exception where
MATLAB's multivariate smoother does (missing_DiffuseKalmanSmootherH1_Z.m, `error_flag = 422`): in
`period` a forecast error variance is below `kalman_tol` (a negative one is) or the variance matrix `F`,
scaled by its standard deviations, is badly conditioned.
"""
struct SingularForecastVariance <: Exception
    period::Int
end

Base.showerror(io::IO, e::SingularForecastVariance) =
    print(io, "Kalman smoother: the forecast error variance F is singular in period $(e.period)")

"""
    UnivariateSmootherRequired(period)

With the keyword `kalman_tol`, the smoothers stop with this exception where MATLAB runs the univariate
smoother (missing_DiffuseKalmanSmootherH3_Z.m) over the whole sample and the multivariate recursions of
this package don't give its results: the forecast error variance of `period` is not positive definite (the
univariate filter skips an observation whose variance is not above `kalman_tol`). The caller runs
[`univariate_kalman_smoother`](@ref).
"""
struct UnivariateSmootherRequired <: Exception
    period::Int
end

Base.showerror(io::IO, e::UnivariateSmootherRequired) =
    print(io, "Kalman smoother: the univariate smoother is needed (period $(e.period))")

"""
    smoother_inverse_F(F, kalman_tol)

The test and the inverse of missing_DiffuseKalmanSmootherH1_Z.m (Dynare 7.2, non-diffuse periods):
`nothing` if a variance of `F` is below `kalman_tol` or the reciprocal condition number of `F` divided by
its standard deviations is, otherwise `inv(F)`, whatever the signs of the eigenvalues of `F`.
"""
function smoother_inverse_F(F::AbstractMatrix{T}, kalman_tol::Real) where {T <: AbstractFloat}
    n = size(F, 1)
    any(i -> F[i, i] < kalman_tol, 1:n) && return nothing
    all(isfinite, F) || return fill(T(NaN), n, n)
    sig = sqrt.(diag(F))
    S = sig * transpose(sig)
    Fs = F ./ S
    matlab_rcond(Fs) < kalman_tol && return nothing
    return inv(Fs) ./ S
end

# whether the variance Fstar = Z*Pstar*Z' + H of a diffuse period with Finf = 0 is positive definite and passes
# the test of missing_DiffuseKalmanSmootherH1_Z.m (code 421 otherwise: the univariate smoother)
function regular_Fstar(Z, Pstar, H, kalman_tol)
    ZM = selection_matrix(Z, size(Pstar, 1))
    Fstar = ZM * Pstar * transpose(ZM) + H
    return isposdef(Symmetric((Fstar + transpose(Fstar)) / 2)) && matlab_rcond(Fstar) >= kalman_tol
end

# rcond (kalman_base.jl) of a Cholesky factor below this multiple of kalman_tol: MATLAB's test is made. It
# bounds the condition number of F from below only: a badly conditioned F with a larger value is not seen.
const SMOOTHER_CONDITIONING_MARGIN = 100

# the step of kalman_filter! for a period whose F is not positive definite but passes MATLAB's test: the
# inverse goes to viF, for the backward pass, and NaN to vcholF[1], the mark that it is there
function indefinite_filter_step!(va1, va, vatt, vd, vF, vcholF, viF, viFv, vK, vP1, vP, vPtt, vT, vv, vZP, iF, ws)
    viF .= iF
    vcholF[1] = NaN
    mul!(viFv, viF, vv)
    mul!(vK, transpose(viF), vZP)
    get_updated_a!(vatt, va, vK, vv)
    get_updated_Ptt!(vPtt, vP, vK, vZP)
    update_a!(va1, vd, vT, vatt)
    update_P!(vP1, vT, vPtt, ws.QQ, ws.PTmp)
    return log(abs(det(lu(vF; check = false)))) + LinearAlgebra.dot(vv, viFv)
end

"""
    univariate_kalman_smoother(Y, Z, H1, T, R, Q, a1, Pinf, Pstar, kalman_tol, diffuse_kalman_tol,
                               data_pattern; nk = 1, state_uncertainty = false, redux = false,
                               filter_covariance = false, decomposition = false)

The univariate Kalman filter and smoother (Koopman and Durbin (2000), Durbin and Koopman (2012) section 6.4),
ported from matlab/kalman/missing_DiffuseKalmanSmootherH3_Z.m (Dynare 7.2, without OccBin and without
time-varying `Q`), with its diffuse periods if `Z*Pinf*Z'` has a positive rank. Unlike MATLAB, `N1` is updated at an
observation with `Finf = 0` too (the variances `V` of the diffuse periods; MATLAB's are wrong there). An observation whose
forecast error variance is not above `kalman_tol` (so also a negative one) is skipped. State space, dated as Dynare:
`y_t = Z α_t + ε_t`, `α_t = T α_{t-1} + R e_t`; `Y` observed variable × period, `Z` a matrix, `H1` the
diagonal of the variance of ε (a correlated one must be put in the state vector first), `a1`, `Pinf`, `Pstar`
the prediction of the state for period 1 and its diffuse and proper variances, `data_pattern[t]` the observed
rows of period t.

Returns a named tuple: `a1` (state × (nobs + 1), E(α_t | data up to t - 1)), `att` (E(α_t | data up to t)),
`alphahat`, `etahat` (e_t), `epsilonhat` (Y - Z alphahat, missing observations NaN), `aK` (step × state ×
(nobs + nk), entry (k, :, t + k) = E(α_{t+k} | data up to t)), `P1` (the variances of `a1`), `V` (Var(α_t |
all data); with `redux` of [α_t; e_t]), `alphahat0` (E(α_0 | all data)), `d` (the number of diffuse periods),
`PK` (step × state × state × (nobs + nk)) and `decomp` (step × state × shock × (nobs + nk)), `nothing` if not
asked for, and with `redux` `aalphahat` (E(α_{t-1} | data up to t), column t - 1), `eetahat` (E(e_t | data up
to t)) and `aalphahat0`.
"""
function univariate_kalman_smoother(Y::AbstractMatrix{X}, Z::AbstractMatrix{U}, H1::AbstractVector{U},
                                    T::AbstractMatrix{U}, R::AbstractMatrix{U}, Q::AbstractMatrix{U},
                                    a_initial::AbstractVector{U}, Pinf1::AbstractMatrix{U}, Pstar1::AbstractMatrix{U},
                                    kalman_tol::Real, diffuse_kalman_tol::Real,
                                    data_pattern::AbstractVector{<:AbstractVector{<:Integer}}; nk::Integer = 1,
                                    state_uncertainty::Bool = false, redux::Bool = false, filter_covariance::Bool = false,
                                    decomposition::Bool = false) where {U <: AbstractFloat, X <: Union{AbstractFloat, Missing}}
    pp, smpl = size(Y)
    mm = size(T, 1)
    rr = size(Q, 1)
    a = zeros(U, mm, smpl)
    a1 = zeros(U, mm, smpl + 1)
    a1[:, 1] = a_initial
    aK = zeros(U, nk, mm, smpl + nk)
    PK = filter_covariance ? zeros(U, nk, mm, mm, smpl + nk) : nothing
    v = zeros(U, pp, smpl)
    Fi = zeros(U, pp, smpl)
    Ki = zeros(U, mm, pp, smpl)
    Finf = zeros(U, pp, smpl)
    Fstar = zeros(U, pp, smpl)
    Kinf = zeros(U, mm, pp, smpl)
    Kstar = zeros(U, mm, pp, smpl)
    # the predicted variances (MATLAB's P1; Pstar1, Pinf1 in the diffuse periods)
    P1 = zeros(U, mm, mm, smpl + 1)
    Pinf_1 = zeros(U, mm, mm, smpl + 1)
    QQ = R * Q * transpose(R)
    QRt = Q * transpose(R)
    alphahat = zeros(U, mm, smpl)
    etahat = zeros(U, rr, smpl)
    aalphahat = zeros(U, mm, redux ? smpl : 0)
    eetahat = zeros(U, rr, redux ? smpl : 0)
    aalphahat0 = zeros(U, redux ? mm : 0)
    # smoother_redux: the variance of [α_t; e_t]
    nv = redux ? mm + rr : mm
    V = zeros(U, nv, nv, state_uncertainty ? smpl : 0)
    RQ = R * Q
    full_P(M) = redux ? [M RQ; transpose(RQ) Q] : M
    padded(M) = redux ? [M zeros(U, mm, rr); zeros(U, rr, mm + rr)] : M
    rank_Pinf(M) = matlab_rank(Z * M * transpose(Z), diffuse_kalman_tol)
    forecasts!(t) = begin
        aK[1, :, t + 1] = a1[:, t + 1]
        for j in 2:nk
            aK[j, :, t + j] = T * aK[j - 1, :, t + j - 1]
        end
    end

    P = Matrix{U}(Pstar1)
    Pinf = Matrix{U}(Pinf1)
    # the diffuse periods
    newRank = rank_Pinf(Pinf)
    if newRank > 0
        # period 0 is a filter step without observations
        P = T * P * transpose(T) + QQ
    end
    t = 0
    while newRank > 0 && t < smpl
        t += 1
        at = a1[:, t]
        P1[:, :, t] = P
        Pinf_1[:, :, t] = Pinf
        for i in data_pattern[t]
            Zi = Z[i, :]
            v[i, t] = Y[i, t] - dot(Zi, at)
            Ks = P * Zi
            Fstar[i, t] = dot(Zi, Ks) + H1[i]
            Kin = Pinf * Zi
            Finf[i, t] = dot(Zi, Kin)
            Kstar[:, i, t] = Ks
            if Finf[i, t] > diffuse_kalman_tol
                Kinf[:, i, t] = Kin
                KF = Kin / Finf[i, t]
                at = at + KF * v[i, t]
                P = P + Kin * transpose(KF) * (Fstar[i, t] / Finf[i, t]) - Ks * transpose(KF) - KF * transpose(Ks)
                Pinf = Pinf - Kin * transpose(Kin) / Finf[i, t]
            elseif Fstar[i, t] > kalman_tol
                at = at + Ks * v[i, t] / Fstar[i, t]
                P = P - Ks * transpose(Ks) / Fstar[i, t]
            end
        end
        a[:, t] = at
        a1[:, t + 1] = T * at
        forecasts!(t)
        P = T * P * transpose(T) + QQ
        Pinf = T * Pinf * transpose(T)
        newRank = rank_Pinf(Pinf)
    end
    d = t
    # the other periods
    while t < smpl
        t += 1
        at = a1[:, t]
        P1[:, :, t] = P
        for i in data_pattern[t]
            Zi = Z[i, :]
            v[i, t] = Y[i, t] - dot(Zi, at)
            K = P * Zi
            Fi[i, t] = dot(Zi, K) + H1[i]
            Ki[:, i, t] = K
            if Fi[i, t] > kalman_tol
                at = at + K * v[i, t] / Fi[i, t]
                P = P - K * transpose(K) / Fi[i, t]
                P = (P + transpose(P)) / 2
            end
        end
        a[:, t] = at
        if redux
            # the smoother recursions from t back to t - 1
            ri = zeros(U, mm)
            for st in t:-1:max(d + 1, t - 1)
                ri = univariate_r(ri, Z, v, Fi, Ki, data_pattern[st], st, kalman_tol)
                if st == t - 1
                    aalphahat[:, st] = a1[:, st] + P1[:, :, st] * ri
                else
                    eetahat[:, st] = QRt * ri
                end
                ri = transpose(T) * ri
            end
            t == 1 && (aalphahat0 = P1[:, :, 1] * ri)
        end
        a1[:, t + 1] = T * at
        P = T * P * transpose(T) + QQ
        P = (P + transpose(P)) / 2
        forecasts!(t)
        if filter_covariance
            Pf = P
            for j in 1:nk
                j > 1 && (Pf = T * Pf * transpose(T) + QQ)
                PK[j, :, :, t + j] = Pf
            end
        end
    end
    P1[:, :, smpl + 1] = P

    # backward pass
    ri = zeros(U, mm)
    Ni = zeros(U, mm, mm)
    for t in smpl:-1:(d + 1)
        for i in reverse(data_pattern[t])
            if Fi[i, t] > kalman_tol
                Zi = Z[i, :]
                Li = I - Ki[:, i, t] * transpose(Zi) / Fi[i, t]
                ri = Zi / Fi[i, t] * v[i, t] + transpose(Li) * ri
                state_uncertainty && (Ni = Zi / Fi[i, t] * transpose(Zi) + transpose(Li) * Ni * Li)
            end
        end
        alphahat[:, t] = a1[:, t] + P1[:, :, t] * ri
        etahat[:, t] = QRt * ri
        ri = transpose(T) * ri
        if state_uncertainty
            Pt = full_P(P1[:, :, t])
            V[:, :, t] = Pt - Pt * padded(Ni) * Pt
            Ni = transpose(T) * Ni * T
        end
    end
    if d == 0
        alphahat0 = a_initial + Pstar1 * ri
    else
        # Koopman and Durbin (2000), eq. (25), (26)
        r0 = ri
        r1 = zeros(U, mm)
        N0 = Ni
        N1 = zeros(U, mm, mm)
        N2 = zeros(U, mm, mm)
        for t in d:-1:1
            for i in reverse(data_pattern[t])
                Zi = Z[i, :]
                fi, fs = Finf[i, t], Fstar[i, t]
                if fi > diffuse_kalman_tol
                    Linf = I - Kinf[:, i, t] * transpose(Zi) / fi
                    L0 = (Kinf[:, i, t] * (fs / fi) - Kstar[:, i, t]) * transpose(Zi) / fi
                    r1 = Zi * v[i, t] / fi + transpose(L0) * r0 + transpose(Linf) * r1
                    r0 = transpose(Linf) * r0
                    if state_uncertainty
                        N2 = -Zi / fi^2 * transpose(Zi) * fs + transpose(Linf) * N2 * Linf + transpose(Linf) * N1 * L0 +
                             transpose(L0) * transpose(N1) * Linf + transpose(L0) * N0 * L0
                        N1 = Zi / fi * transpose(Zi) + transpose(Linf) * N1 * Linf + transpose(L0) * N0 * Linf
                        N0 = transpose(Linf) * N0 * Linf
                    end
                elseif fs > kalman_tol
                    Li = I - Kstar[:, i, t] * transpose(Zi) / fs
                    r0 = Zi / fs * v[i, t] + transpose(Li) * r0
                    if state_uncertainty
                        N0 = Zi / fs * transpose(Zi) + transpose(Li) * N0 * Li
                        # not in missing_DiffuseKalmanSmootherH3_Z.m, which leaves N_1 unchanged: N1 is the
                        # covariance of r1 and r0, and r0 has changed
                        N1 = N1 * Li
                    end
                end
            end
            alphahat[:, t] = a1[:, t] + P1[:, :, t] * r0 + Pinf_1[:, :, t] * r1
            etahat[:, t] = QRt * r0
            if state_uncertainty
                Ps = full_P(P1[:, :, t])
                Pi = padded(Pinf_1[:, :, t])
                PNP = Pi * padded(N1) * Ps
                V[:, :, t] = Ps - Ps * padded(N0) * Ps - transpose(PNP) - PNP - Pi * padded(N2) * Pi
            end
            r0 = transpose(T) * r0
            r1 = transpose(T) * r1
            if state_uncertainty
                N0 = transpose(T) * N0 * T
                N1 = transpose(T) * N1 * T
                N2 = transpose(T) * N2 * T
            end
        end
        alphahat0 = a_initial + Pstar1 * r0 + Pinf1 * r1
    end

    decomp = nothing
    if decomposition
        decomp = zeros(U, nk, mm, rr, smpl + nk)
        ZRQinv = inv(Z * QQ * transpose(Z))
        for t in max(d, 1):smpl
            eta = QRt * univariate_r(zeros(U, mm), Z, v, Fi, Ki, data_pattern[t], t, kalman_tol)
            BBB = P1[:, :, t] * transpose(Z) * ZRQinv * Z * R
            for h in 1:nk
                decomp[h, :, :, t + h] = BBB .* transpose(eta)
                BBB = T * BBB
            end
        end
    end
    epsilonhat = coalesce.(Y, U(NaN)) - Z * alphahat
    return (a1 = a1, att = a, alphahat = alphahat, etahat = etahat, epsilonhat = epsilonhat, aK = aK, P1 = P1, V = V,
            alphahat0 = alphahat0, d = d, PK = PK, decomp = decomp, aalphahat = aalphahat, eetahat = eetahat,
            aalphahat0 = aalphahat0)
end

# r_{t,0} from r_{t,p}: the observations of period t from the last to the first (DK (2012), 6.15)
function univariate_r(r, Z, v, Fi, Ki, pattern, t, kalman_tol)
    for i in reverse(pattern)
        Fi[i, t] > kalman_tol || continue
        Zi = Z[i, :]
        r = Zi / Fi[i, t] * v[i, t] + r - Zi * (dot(view(Ki, :, i, t), r) / Fi[i, t])
    end
    return r
end
