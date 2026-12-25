struct KalmanLikelihoodWs{T, U} <: KalmanWs{T, U}
    csmall::Vector{T}
    Zsmall::Matrix{T}
    # necessary for Z selecting vector with missing variables
    iZsmall::Vector{U}
    RQ::Matrix{T}
    QQ::Matrix{T}
    v::Vector{T}
    F::Matrix{T}
    cholF::Matrix{T}
    cholH::Matrix{T}
    LTcholH::Matrix{T}
    iFv::Vector{T}
    a1::Vector{T}
    K::Matrix{T}
    ZP::Matrix{T}
    iFZ::SubArray{T}
    PTmp::Matrix{T}
    oldP::Matrix{T}
    lik::Vector{T}
    cholHset::Bool
    ystar::Vector{T}
    Zstar::Matrix{T}
    Hstar::Matrix{T}
    tmp_ns::Vector{T}
    PZi::Vector{T}
    kalman_tol::T
    # work arrays of the conditioning test (needs_conditioning_test)
    rcond_work::Vector{T}
    rcond_iwork::Vector{LinearAlgebra.BlasInt}
    # the gain of the previous period, for the switch to the steady-state filter (riccati_tol)
    oldK::Matrix{T}
    # what the whole of it is computed from, when only its columns of the lagged states are (lagged_riccati_steady!)
    oldZP::Matrix{T}
    oldcholF::Matrix{T}

    function KalmanLikelihoodWs{T, U}(ny::U, ns::U, np::U, nobs::U) where {T <: AbstractFloat, U <: Integer}
        csmall = Vector{T}(undef, ny)
        Zsmall = Matrix{T}(undef, ny, ns)
        iZsmall = Vector{U}(undef, ny)
        RQ = Matrix{T}(undef, ns, np)
        QQ = Matrix{T}(undef, ns, ns)
        F = Matrix{T}(undef, ny, ny)
        cholF = Matrix{T}(undef, ny, ny)
        cholH = Matrix{T}(undef, ny, ny)
        LTcholH = Matrix{T}(undef, ny, ny)
        v = Vector{T}(undef, ny)
        iFv = Vector{T}(undef, ny)
        a1 = Vector{T}(undef, ns)
        K = Matrix{T}(undef, ny, ns)
        PTmp = Matrix{T}(undef, ns, ns)
        oldP = Matrix{T}(undef, ns, ns)
        ZP = Matrix{T}(undef, ny, ns)
        iFZ = view(PTmp,1:ny,:)
        lik = Vector{T}(undef, nobs)
        cholHset = false
        ystar = Vector{T}(undef, ny)
        Zstar = Matrix{T}(undef, ny, ns)
        Hstar = Matrix{T}(undef, ny, ny)
        tmp_ns = Vector{T}(undef, ns)
        PZi = Vector{T}(undef, ns)
        kalman_tol = 1e-12

         new(csmall, Zsmall, iZsmall, RQ, QQ, v, F, cholF, cholH, LTcholH,
            iFv, a1, K, ZP, iFZ, PTmp, oldP, lik, cholHset, ystar,
            Zstar, Hstar, tmp_ns, PZi, kalman_tol, Vector{T}(undef, 3 * ny),
            Vector{LinearAlgebra.BlasInt}(undef, ny), Matrix{T}(undef, ny, ns),
            Matrix{T}(undef, ny, ns), Matrix{T}(undef, ny, ny))
    end
end

KalmanLikelihoodWs(ny, ns, np, nobs) = KalmanLikelihoodWs{Float64, Int64}(ny, ns, np, nobs)

# Z can be either a matrix or a selection vector. With kalman_tol, `complex_likelihood[]` (a Ref{Bool}) tells
# whether MATLAB's likelihood is a complex number: some period after the presample has a forecast error
# variance with a negative determinant (indefinite_F below); the value returned is then its real part.
# Without the Ref such a period is a DomainError. Meaningless where -Inf is returned.
# `lagged_states`: a range of states that contains every nonzero column of T (Dynare's state vector holds observed
# variables that are not lagged: their columns of T are zero). The products of the update then leave these columns out:
# the same sums, but shorter BLAS calls, whose last bits may differ on some processors. Without it nothing changes.
# With it the work array ws.K holds only these columns of the gain on return, unless the filter became steady.
function kalman_likelihood(Y::AbstractMatrix{X},
                           Z::AbstractVecOrMat{W},
                           H::AbstractMatrix{U},
                           T::AbstractMatrix{U},
                           R::AbstractMatrix{U},
                           Q::AbstractMatrix{U},
                           a::AbstractVector{U},
                           P::AbstractMatrix{U},
                           start::V,
                           last::V,
                           presample::V,
                           ws::KalmanWs;
                           kalman_tol::Union{Nothing, Real} = nothing,
                           riccati_tol::Real = -1.0,
                           steady_state_start::Union{Nothing, Base.RefValue{Int}} = nothing,
                           complex_likelihood::Union{Nothing, Base.RefValue{Bool}} = nothing,
                           lagged_states::Union{Nothing, AbstractUnitRange{<:Integer}} = nothing) where {U <: AbstractFloat, W <: Real, V <: Integer, X <: Union{AbstractFloat, Missing}}
    ny = size(Y,1)
    nobs = last - start + 1
    # QQ = R*Q*R'
    @inbounds get_QQ!(ws.QQ, R, Q, ws.RQ)
    cholHset = false
    # riccati_tol >= 0: MATLAB Dynare's switch to the steady-state filter (kalman_filter.m)
    riccati = riccati_tol >= 0
    riccati && fill!(riccati_oldK(ws), Inf)
    steady_state_start === nothing || (steady_state_start[] = last + 1)
    complex_likelihood === nothing || (complex_likelihood[] = false)
    lag = lagged_range(lagged_states, T, ws.QQ, a, P)
    # the gain is computed in the columns lag; the others (any finite number will do) only enter products with the zero
    # columns of T, and the test of the switch, which computes them when it needs them (oldK_complete: ws.oldK has them)
    length(lag) == size(T, 2) || fill!(ws.K, 0)
    oldK_complete = true
    steady = false
    t = start
    iy = (start - 1)*ny + 1
    @inbounds while t <= last
        # v  = Y[:,t] - Z*a
        get_v!(ws.v, Y, Z, a, iy, ny)
        iy += ny
        # F  = Z*P*Z' + H
        get_F!(ws.F, ws.ZP, Z, P, H)
        info = get_cholF!(ws.cholF, ws.F)
        # with kalman_tol: MATLAB Dynare's test (kalman_filter.m); a badly conditioned F stops the
        # filter, -Inf is returned (MATLAB's LIK = Inf) and the caller decides what to do
        kalman_tol !== nothing && needs_conditioning_test(ws.F, ws.cholF, info, kalman_tol, ws) &&
            badly_conditioned_F(ws.F, kalman_tol) && return U(-Inf)
        # Past MATLAB's test, kalman_filter.m makes the multivariate step whatever the scaling of F
        # (with rcond(F) < kalman_tol it inverts F rescaled by its diagonal), computes the gain and
        # makes the switch test: with kalman_tol, the multivariate step from the Cholesky factor
        # (which is invariant to that rescaling), or, where the factorization failed, from the LU
        # factors of the indefinite F
        if info != 0 && kalman_tol !== nothing
            log_dF, negative, iF = indefinite_F(ws.F, kalman_tol)
            negative && t >= start + presample && negative_determinant!(complex_likelihood)
            ws.lik[t] = log_dF + indefinite_step!(a, P, Z, T, iF, ws.v, ws.ZP, ws.K, ws)
            oldK_complete || get_K!(ws.oldK, ws.oldZP, ws.oldcholF)
            oldK_complete = true
            lag = all_states(T)
            if riccati && riccati_steady!(riccati_oldK(ws), ws.K, riccati_tol)
                steady_state_start === nothing || (steady_state_start[] = t + 1)
                negative && last >= max(t + 1, start + presample) && negative_determinant!(complex_likelihood)
                indefinite_likelihood_ss!(Y, Z, T, a, t + 1, last, ws, log_dF, iF)
                break
            end
        elseif info != 0 || (kalman_tol === nothing && rcond(ws.cholF) < 1e-12)
            # F is near singular
            if !cholHset
                get_cholF!(ws.cholH, H)
                cholHset = true
            end
            ws.lik[t] = univariate_step!(Y, t, Z, H, T, ws.QQ, a, P, ws.kalman_tol, ws)
            lag = all_states(T)
            # no gain computed in this period: the next one can't be the last of the full filter
            riccati && fill!(riccati_oldK(ws), Inf)
            oldK_complete = true
        else
            # iFv = inv(F)*v
            get_iFv!(ws.iFv, ws.cholF, ws.v)
            ws.lik[t] = log(det_from_cholesky(ws.cholF)) + LinearAlgebra.dot(ws.v, ws.iFv)
            # K = iF*Z*P
            get_K!(ws.K, ws.ZP, ws.cholF, lag)
            # a = T(a + K'*v)
            update_a!(a, ws.K, ws.v, ws.a1, T)
            # P = T*(P - K'*Z*P)*T'+ QQ
            update_P!(P, T, ws.QQ, ws.K, ws.ZP, ws.PTmp, lag)
            riccati && ((steady, oldK_complete) = lagged_riccati_steady!(ws, lag, riccati_tol, oldK_complete))
            if riccati && steady
                # kalman_filter_ss.m from the next period: K, F of this period
                steady_state_start === nothing || (steady_state_start[] = t + 1)
                kalman_likelihood_ss!(Y, Z, T, a, t + 1, last, ws)
                break
            end
        end
        t += 1
    end
    lik_cst = (nobs - presample)*ny*log(2*pi)
    @inbounds vlik = view(ws.lik, start + presample:last)
    return @inbounds -0.5*(lik_cst + sum(vlik))
end

function kalman_likelihood(Y::AbstractMatrix{X},
                           Z::AbstractVecOrMat{W},
                           H::AbstractMatrix{U},
                           T::AbstractMatrix{U},
                           R::AbstractMatrix{U},
                           Q::AbstractMatrix{U},
                           a::AbstractVector{U},
                           P::AbstractMatrix{U},
                           start::V,
                           last::V,
                           presample::V,
                           ws::KalmanWs,
                           data_pattern::Vector{Vector{V}};
                           kalman_tol::Union{Nothing, Real} = nothing,
                           riccati_tol::Real = -1.0,
                           steady_state_start::Union{Nothing, Base.RefValue{Int}} = nothing,
                           complex_likelihood::Union{Nothing, Base.RefValue{Bool}} = nothing,
                           lagged_states::Union{Nothing, AbstractUnitRange{<:Integer}} = nothing) where {U <: AbstractFloat, W <: Real, V <: Integer, X <: Union{AbstractFloat, Missing}}
    ny = size(Y,1)
    nobs = last - start + 1
    # QQ = R*Q*R'
    @inbounds get_QQ!(ws.QQ, R, Q, ws.RQ)
    l2pi = log(2*pi)
    # riccati_tol >= 0: MATLAB Dynare's switch to the steady-state filter
    # (missing_observations_kalman_filter.m), tested from the first period without a missing
    # observation that no missing observation follows
    riccati = riccati_tol >= 0
    no_more_missing = riccati ? no_more_missing_observations(data_pattern, ny, last) : 0
    riccati && fill!(riccati_oldK(ws), Inf)
    steady_state_start === nothing || (steady_state_start[] = last + 1)
    complex_likelihood === nothing || (complex_likelihood[] = false)
    lag = lagged_range(lagged_states, T, ws.QQ, a, P)
    # the gain is computed in the columns lag; the others (any finite number will do) only enter products with the zero
    # columns of T, and the test of the switch, which computes them when it needs them (oldK_complete: ws.oldK has them)
    length(lag) == size(T, 2) || fill!(ws.K, 0)
    oldK_complete = true
    steady = false
    t = start
    iy = (start - 1)*ny + 1
    ncolZ = size(Z, 2)
    cholHset = false
    @inbounds while t <= last
        pattern = data_pattern[t]
        ndata = length(pattern)
        if kalman_tol !== nothing && ndata == 0
            # no observation (missing_observations_kalman_filter.m): a = T*a, P = T*P*T' + QQ
            ws.lik[t] = 0.0
            mul!(ws.a1, T, a)
            copy!(a, ws.a1)
            predict_P!(P, T, ws.QQ, ws.PTmp, lag)
            t += 1
            continue
        end
        vH = view(H, pattern, pattern)
        vv = view(ws.v, 1:ndata)
        vF = view(ws.F, 1:ndata, 1:ndata)
        vZP = view(ws.ZP, 1:ndata, :)
        vcholF = view(ws.cholF, 1:ndata, 1:ndata)
        vcholH = view(ws.cholF, 1:ndata, 1:ndata)
        viFv = view(ws.iFv, 1:ndata)
        vK = view(ws.K, 1:ndata, :)
        vZsmall = get_vZsmall(ws.Zsmall, ws.iZsmall, Z, pattern, ndata, ny)

        # v  = Y[:,t] - Z*a
        get_v!(vv, Y, vZsmall, a, t, pattern)
        iy += ny
        # F  = Z*P*Z' + H
        get_F!(vF, vZP, vZsmall, P, vH)
        info = get_cholF!(vcholF, vF)
        # with kalman_tol: MATLAB Dynare's test (missing_observations_kalman_filter.m)
        kalman_tol !== nothing && needs_conditioning_test(vF, vcholF, info, kalman_tol, ws) &&
            badly_conditioned_F(vF, kalman_tol) && return U(-Inf)
        # as above: past MATLAB's test, the multivariate step (missing_observations_kalman_filter.m)
        if info != 0 && kalman_tol !== nothing
            log_dF, negative, iF = indefinite_F(vF, kalman_tol)
            negative && t >= start + presample && negative_determinant!(complex_likelihood)
            ws.lik[t] = ndata*l2pi + log_dF + indefinite_step!(a, P, vZsmall, T, iF, vv, vZP, vK, ws)
            oldK_complete || get_K!(ws.oldK, ws.oldZP, ws.oldcholF)
            oldK_complete = true
            lag = all_states(T)
            if riccati && t >= no_more_missing && riccati_steady!(riccati_oldK(ws), ws.K, riccati_tol)
                steady_state_start === nothing || (steady_state_start[] = t + 1)
                negative && last >= max(t + 1, start + presample) && negative_determinant!(complex_likelihood)
                indefinite_likelihood_ss!(Y, Z, T, a, t + 1, last, ws, ny*l2pi + log_dF, iF)
                break
            end
        elseif info != 0 || (kalman_tol === nothing && rcond(vcholF) < 1e-10)
            # F is near singular
            if !cholHset
                get_cholF!(vcholH, vH)
                cholHset = true
            end
            ws.lik[t] = ndata*l2pi + univariate_step!(Y, t, Z, H, T, ws.QQ, a, P, ws.kalman_tol, ws, pattern)
            lag = all_states(T)
            riccati && t >= no_more_missing && fill!(riccati_oldK(ws), Inf)
            oldK_complete = true
        else
            # iFv = inv(F)*v
            get_iFv!(viFv, vcholF, vv)
            ws.lik[t] = ndata*l2pi + log(det_from_cholesky(vcholF)) + LinearAlgebra.dot(vv, viFv)
            # K = iF*Z*P
            get_K!(vK, vZP, vcholF, lag)
            # a = T(a + K'*v)
            update_a!(a, vK, vv, ws.a1, T)
            # P = T*(P - K'*Z*P)*T'+ QQ
            update_P!(P, T, ws.QQ, vK, vZP, ws.PTmp, lag)
            # from no_more_missing on, every variable is observed: vK is the whole of ws.K
            tested = riccati && t >= no_more_missing
            tested && ((steady, oldK_complete) = lagged_riccati_steady!(ws, lag, riccati_tol, oldK_complete))
            if tested && steady
                steady_state_start === nothing || (steady_state_start[] = t + 1)
                kalman_likelihood_ss!(Y, Z, T, a, t + 1, last, ws, data_pattern)
                break
            end
        end
        t += 1
    end
    @inbounds vlik = view(ws.lik, start + presample:last)
    return @inbounds -0.5*sum(vlik)
end

# every state
all_states(T::AbstractMatrix) = 1:size(T, 2)

"""
    lagged_range(lagged_states, T, QQ, a, P) -> UnitRange{Int}

The columns of `T` that the products of `kalman_likelihood` use: `lagged_states`, or every column (`nothing` or an empty
range, and the cases below). With finite numbers a product with a zero column adds nothing, so leaving it out changes no
sum. Every column is used
- if a column of `T` outside `lagged_states` isn't zero;
- if an element of `T`, `QQ` or of the initial state `a`, `P` is not finite or is larger than 1e100: `0 * Inf` is `NaN`,
  which the shorter products would miss. From smaller elements a `T` that isn't explosive doesn't take the recursion near
  the largest Float64 as long as every F is positive definite (an update doesn't increase the variances of the states);
  `kalman_likelihood` goes back to every column after a period where F isn't;
- with fewer than 4 states or 2 lagged states: `mul!` doesn't call BLAS for 2 x 2 and 3 x 3 matrices, and BLAS and
  LAPACK treat a single column as a vector: other last bits, and nothing to gain.
"""
function lagged_range(lagged_states, T::AbstractMatrix, QQ::AbstractMatrix, a::AbstractVector, P::AbstractMatrix)
    ns = size(T, 2)
    (lagged_states === nothing || isempty(lagged_states)) && return 1:ns
    lag = Int(first(lagged_states)):Int(last(lagged_states))
    first(lag) >= 1 && last(lag) <= ns || throw(ArgumentError("lagged_states = $lag is not a range of the $ns states"))
    ns >= 4 && length(lag) >= 2 || return 1:ns
    @inbounds for j in 1:ns
        j in lag && continue
        for i in axes(T, 1)
            iszero(T[i, j]) || return 1:ns
        end
    end
    small(x) = all(e -> abs(e) <= 1e100, x)
    return small(T) && small(QQ) && small(a) && small(P) ? lag : 1:ns
end

# A forecast error variance F that is not positive definite (its Cholesky decomposition fails) but
# passes the test of its conditioning. MATLAB Dynare 7.2 (matlab/kalman/likelihood/kalman_filter.m,
# missing_observations_kalman_filter.m, kalman_filter_ss.m, Dynare Team, GPL-3+) has no test of
# definiteness: the period's density is log(det(F)) + v'*inv(F)*v, and the state is updated with
# inv(F), whatever the signs of the eigenvalues. With an even number of negative eigenvalues det(F) is
# positive and the density is a real number; with an odd number log(det(F)) = log|det(F)| + iπ:
# the likelihood is complex if such a period is after the presample (each adds iπ/2 to MATLAB's LIK),
# the state remaining real. Only the periods with a failed decomposition come here.

"""
    indefinite_F(F, kalman_tol) -> (log|det(F)|, det(F) < 0, inv(F))

The determinant (from the LU decomposition, as MATLAB's `det`) and the inverse of a forecast error
variance that is not positive definite, computed on `F` divided by its standard deviations where
`rcond(F) < kalman_tol`, as kalman_filter.m does (`badly_conditioned_F` has then checked that the
variances are positive). NaN for an `F` that is not finite.
"""
function indefinite_F(F::AbstractMatrix{T}, kalman_tol::Real) where {T <: AbstractFloat}
    n = size(F, 1)
    all(isfinite, F) || return T(NaN), false, fill(T(NaN), n, n)
    if matlab_rcond(F) < kalman_tol
        sig = sqrt.(diag(F))
        S = sig * transpose(sig)
        LU = lu(F ./ S; check = false)
        d = det(LU)
        return log(abs(d)) + 2 * sum(log, sig), d < 0, inv(LU) ./ S
    end
    LU = lu(Matrix{T}(F); check = false)
    d = det(LU)
    return log(abs(d)), d < 0, inv(LU)
end

# the caller asked for the flag: set it; otherwise the logarithm of a negative number is an error
negative_determinant!(flag::Base.RefValue{Bool}) = (flag[] = true)
negative_determinant!(::Nothing) =
    throw(DomainError(-1.0, "the forecast error variance has a negative determinant: the likelihood is complex"))

# K = P*Z'*inv(F) (its transpose in ws.K), a = T*(a + K*v), P = T*(P - K*Z*P)*T' + QQ; returns v'*inv(F)*v
function indefinite_step!(a, P, Z, T, iF, v, ZP, K, ws)
    PZ = Z isa AbstractVector ? P[:, Z] : P * transpose(Z)
    K .= transpose(PZ * iF)
    q = LinearAlgebra.dot(v, iF * v)
    update_a!(a, K, v, ws.a1, T)
    update_P!(P, T, ws.QQ, K, ZP, ws.PTmp)
    return q
end

# kalman_filter_ss.m with the inverse of an indefinite F: periods start to last (every variable
# observed); `constant`: log|det(F)|, plus ny*log(2π) with a data pattern
function indefinite_likelihood_ss!(Y, Z, T, a, start::Integer, last::Integer, ws::KalmanWs, constant, iF)
    ny = size(Y, 1)
    iy = (start - 1)*ny + 1
    for t in start:last
        get_v!(ws.v, Y, Z, a, iy, ny)
        iy += ny
        ws.lik[t] = constant + LinearAlgebra.dot(ws.v, iF * ws.v)
        update_a!(a, ws.K, ws.v, ws.a1, T)
    end
    return nothing
end

# The switch to the steady-state Kalman filter of MATLAB Dynare 7.2 (matlab/kalman/likelihood/,
# Dynare Team, GPL-3+). In kalman_filter.m, missing_observations_kalman_filter.m and
# univariate_kalman_filter.m the full filter stops after the first period t (from
# no_more_missing_observations on, with missing observations) where
# `max(abs(K(:) - oldK)) <= riccati_tol`, oldK being the gain of the previous test (Inf before
# the first one), and kalman_filter_ss.m or univariate_kalman_filter_ss.m runs periods t + 1 to
# last with the last gain and forecast error variance. MATLAB's max skips NaN: a gain made only
# of NaN compares as NaN, and `NaN > riccati_tol` is false (steady).

# the work array of the previous gain
riccati_oldK(ws::KalmanLikelihoodWs) = ws.oldK

"""
    riccati_steady!(oldK, K, riccati_tol) -> Bool

MATLAB's `notsteady = max(abs(K(:) - oldK)) > riccati_tol` negated, with MATLAB's `max` (NaN
skipped; NaN when every difference is NaN); then `oldK = K(:)` (copied into `oldK`).
"""
function riccati_steady!(oldK::AbstractArray{T}, K::AbstractArray{T}, riccati_tol::Real) where {T <: AbstractFloat}
    steady = !gain_moves(oldK, K, riccati_tol)
    copyto!(oldK, K)
    return steady
end

# whether one difference is larger than riccati_tol: `max(abs(K(:) - oldK)) > riccati_tol` with MATLAB's max (a NaN
# difference isn't larger; if every difference is NaN, MATLAB's NaN isn't either). It stops at the first one, from the
# end, where the lagged states are in Dynare's state vector
function gain_moves(oldK::AbstractArray{T}, K::AbstractArray{T}, riccati_tol::Real) where {T <: AbstractFloat}
    @inbounds for i in reverse(eachindex(oldK, K))
        abs(K[i] - oldK[i]) > riccati_tol && return true
    end
    return false
end

"""
    lagged_riccati_steady!(ws, lag, riccati_tol, oldK_complete) -> (steady, oldK_complete)

`riccati_steady!(ws.oldK, ws.K, riccati_tol)` where only the columns `lag` of the gain `ws.K` have been computed from
`ws.ZP` and `ws.cholF` (every variable observed). A difference larger than `riccati_tol` in these columns settles that
the gain isn't steady. Otherwise the whole gain is computed, of this period and, unless `oldK_complete`, of the previous
one, and tested: the decision is that of the whole gain.
"""
function lagged_riccati_steady!(ws::KalmanLikelihoodWs, lag::UnitRange{Int}, riccati_tol::Real, oldK_complete::Bool)
    K, oldK = ws.K, ws.oldK
    if length(lag) < size(K, 2)
        if gain_moves(view(oldK, :, lag), view(K, :, lag), riccati_tol)
            copy_columns!(oldK, K, lag)
            copyto!(ws.oldZP, ws.ZP)
            copyto!(ws.oldcholF, ws.cholF)
            return false, false
        end
        oldK_complete || get_K!(oldK, ws.oldZP, ws.oldcholF)
        get_K!(K, ws.ZP, ws.cholF)
    end
    return riccati_steady!(oldK, K, riccati_tol), true
end

# MATLAB's no_more_missing_observations (describe_missing_data.m): the period after the last one
# with a missing observation (1 without missing observations)
function no_more_missing_observations(data_pattern::AbstractVector, ny::Integer, last::Integer)
    s = 1
    for t in 1:min(last, length(data_pattern))
        length(data_pattern[t]) < ny && (s = t + 1)
    end
    return s
end

# kalman_filter_ss.m: periods start to last with the gain ws.K and the Cholesky factor ws.cholF of
# the forecast error variance of the last period of the full filter (every variable observed);
# fills ws.lik (log det F + v'inv(F)v, plus ny*log(2π) with a data pattern, as the full filter
# stores it) and updates a
function kalman_likelihood_ss!(Y::AbstractMatrix{X}, Z::AbstractVecOrMat{W}, T::AbstractMatrix{U},
                               a::AbstractVector{U}, start::Integer, last::Integer,
                               ws::KalmanWs) where {U <: AbstractFloat, W <: Real, X <: Union{AbstractFloat, Missing}}
    ny = size(Y, 1)
    log_dF = log(det_from_cholesky(ws.cholF))
    iy = (start - 1)*ny + 1
    @inbounds for t in start:last
        get_v!(ws.v, Y, Z, a, iy, ny)
        iy += ny
        get_iFv!(ws.iFv, ws.cholF, ws.v)
        ws.lik[t] = log_dF + LinearAlgebra.dot(ws.v, ws.iFv)
        update_a!(a, ws.K, ws.v, ws.a1, T)
    end
    return nothing
end

function kalman_likelihood_ss!(Y::AbstractMatrix{X}, Z::AbstractVecOrMat{W}, T::AbstractMatrix{U},
                               a::AbstractVector{U}, start::Integer, last::Integer, ws::KalmanWs,
                               data_pattern::AbstractVector) where {U <: AbstractFloat, W <: Real, X <: Union{AbstractFloat, Missing}}
    ny = size(Y, 1)
    l2pi = log(2*pi)
    log_dF = log(det_from_cholesky(ws.cholF))
    @inbounds for t in start:last
        pattern = data_pattern[t]
        vZsmall = get_vZsmall(ws.Zsmall, ws.iZsmall, Z, pattern, ny, ny)
        get_v!(ws.v, Y, vZsmall, a, t, pattern)
        get_iFv!(ws.iFv, ws.cholF, ws.v)
        ws.lik[t] = ny*l2pi + log_dF + LinearAlgebra.dot(ws.v, ws.iFv)
        update_a!(a, ws.K, ws.v, ws.a1, T)
    end
    return nothing
end

function kalman_likelihood_monitored(Y::AbstractMatrix{X},
                                     Z::AbstractVecOrMat{W},
                                     H::AbstractMatrix{U},
                                     T::AbstractMatrix{U},
                                     R::AbstractMatrix{U},
                                     Q::AbstractMatrix{U},
                                     a::Vector{U},
                                     P::AbstractMatrix{U},
                                     start::V,
                                     last::V,
                                     presample::V,
                                     ws::KalmanWs) where {U <: AbstractFloat, V <: Integer, W <: Real, X <: Union{AbstractFloat, Missing}}
    ny = size(Y,1)
    nobs = last - start + 1
    ns = size(T,1)
    # QQ = R*Q*R'
    @inbounds get_QQ!(ws.QQ, R, Q, ws.RQ)
    t = start
    iy = (start - 1)*ny + 1
    steady = false
    @inbounds copy!(ws.oldP, P)
    cholHset = false
    @inbounds while t <= last
        # v  = Y[:,t] - Z*a
        get_v!(ws.v, Y, Z, a, iy, ny)
        iy += ny
        if !steady
            # F  = Z*P*Z' + H
            get_F!(ws.F, ws.ZP, Z, P, H)
        end
        info = get_cholF!(ws.cholF, ws.F)
        if info != 0 || rcond(ws.cholF) < 1e-12
            # F is near singular
            if !cholHset
                get_cholF!(ws.cholH, H)
                cholHset = true
            end
            ws.lik[t] = univariate_step!(Y, t, Z, H, T, ws.QQ, a, P, ws.kalman_tol, ws)
            t += 1
            continue
        else
            # iFv = inv(F)*v
            if !steady
                get_iFv!(ws.iFv, ws.cholF, ws.v)
            end
            ws.lik[t] = log(det_from_cholesky(ws.cholF)) + LinearAlgebra.dot(ws.v, ws.iFv)
            if !steady
            # K = iF*Z*P
                get_K!(ws.K, ws.ZP, ws.cholF)
            end
            # a = T(a + K'*v)
            update_a!(a, ws.K, ws.v, ws.a1, T)
            if !steady
                # P = T*(P - K'*Z*P)*T'+ QQ
                update_P!(P, T, ws.QQ, ws.K, ws.ZP, ws.PTmp)
                ws.oldP .-= P
                if norm(ws.oldP) < 0*ns*eps()
                    steady = true
                else
                    copy!(ws.oldP, P)
                end
            end
        end
        t += 1
    end
    lik_cst = (nobs - presample)*ny*log(2*pi)
    @inbounds vlik = view(ws.lik, start + presample:last)
    return @inbounds -0.5*(lik_cst + sum(vlik))
end

function kalman_likelihood_monitored(Y::AbstractMatrix{X},
                                     Z::AbstractVecOrMat{W},
                                     H::AbstractMatrix{U},
                                     T::AbstractMatrix{U},
                                     R::AbstractMatrix{U},
                                     Q::AbstractMatrix{U},
                                     a::AbstractVector{U},
                                     P::AbstractMatrix{U},
                                     start::V,
                                     last::V,
                                     presample::V,
                                     ws::KalmanWs,
                                     data_pattern::Vector{Vector{V}}) where {U <: AbstractFloat, W <: Real, V <: Integer, X <: Union{AbstractFloat, Missing}}
    ny = size(Y,1)
    nobs = last - start + 1
    ns = size(T,1)
    # QQ = R*Q*R'
    @inbounds get_QQ!(ws.QQ, R, Q, ws.RQ)
    l2pi = log(2*pi)
    t = start
    iy = (start - 1)*ny + 1
    steady = false
    @inbounds copy!(ws.oldP, P)
    cholHset = false
    @inbounds while t <= last
        pattern = data_pattern[t]
        ndata = length(pattern)
        vH = view(H, pattern, pattern)
        vv = view(ws.v, 1:ndata)
        vF = view(ws.F, 1:ndata, 1:ndata)
        vZP = view(ws.ZP, 1:ndata, :)
        vcholF = view(ws.cholF, 1:ndata, 1:ndata)
        viFv = view(ws.iFv, 1:ndata)
        vK = view(ws.K, 1:ndata, :)

        # v  = Y[:,t] - Z*a
        get_v!(vv, Y, Z, a, t, pattern)
        iy += ny
        if !steady
            # F  = Z*P*Z' + H
            get_F!(vF, vZP, Z, P, vH)
            info = get_cholF!(vcholF, vF)
        end
        if info != 0 || rcond(vcholF) < 1e-12
            # F is near singular
            if !cholHset
                get_cholF!(ws.cholH, H)
                cholHset = true
            end
            ws.lik[t] = ndata*l2pi + univariate_step!(Y, t, Z, H, T, ws.QQ, a, P, ws.kalman_tol, ws, pattern)
            t += 1
            continue
        else
            if !steady
                get_iFv!(ws.iFv, ws.cholF, ws.v)
            end
            ws.lik[t] = ndata*l2pi + log(det_from_cholesky(vcholF)) + LinearAlgebra.dot(vv, viFv)
            if !steady
                # K = iF*Z*P
                get_K!(vK, vZP, vcholF)
            end
            # a = T(a + K'*v)
            update_a!(a, vK, vv, ws.a1, T)
            if !steady
                # P = T*(P - K'*Z*P)*T'+ QQ
                update_P!(P, T, ws.QQ, vK, vZP, ws.PTmp)
                ws.oldP .-= P
                if norm(ws.oldP) < 0*ns*eps()
                    steady = true
                else
                    copy!(ws.oldP, P)
                end
            end
            t += 1
        end
    end
    @inbounds vlik = view(ws.lik, start + presample:last)
    return @inbounds -0.5*sum(vlik)
end

struct FastKalmanLikelihoodWs{T, U} <: KalmanWs{T, U}
    csmall::Vector{T}
    Zsmall::Matrix{T}
    iZsmall::Vector{U}
    QQ::Matrix{T}
    v::Vector{T}
    F::Matrix{T}
    cholF::Matrix{T}
    iFv::Vector{T}
    a1::Vector{T}
    K::Matrix{T}
    RQ::Matrix{T}
    ZP::Matrix{T}
    M::Matrix{T}
    W::Matrix{T}
    ZW::Matrix{T}
    ZWM::Matrix{T}
    iFZWM::Matrix{T}
    TW::Matrix{T}
    iFZW::Matrix{T}
    KtiFZW::Matrix{T}
    ystar::Vector{T}
    Zstar::Matrix{T}
    Hstar::Matrix{T}
    PZi::Vector{T}
    lik::Vector{T}
    kalman_tol::T

    function FastKalmanLikelihoodWs{T, U}(ny::U, ns::U, np::U, nobs::U) where {T <: AbstractFloat, U <: Integer}
        csmall = Vector{T}(undef, ny)
        Zsmall = Matrix{T}(undef, ny, ns)
        iZsmall = Vector{U}(undef, ny)
        QQ = Matrix{T}(undef, ns, ns)
        RQ = Matrix{T}(undef, ns, np)
        F = Matrix{T}(undef, ny, ny)
        cholF = Matrix{T}(undef, ny, ny)
        v = Vector{T}(undef, ny)

        iFv = Vector{T}(undef, ny)
        a1 = Vector{T}(undef, ns)
        K = Matrix{T}(undef, ny, ns)
        M = Matrix{T}(undef, ny, ny)
        W = Matrix{T}(undef, ns, ny)
        ZP = Matrix{T}(undef, ny, ns)
        ZW = Matrix{T}(undef, ny, ny)
        ZWM = Matrix{T}(undef, ny, ny)
        iFZWM = Matrix{T}(undef, ny, ny)
        TW = Matrix{T}(undef, ns, ny)
        iFZW = Matrix{T}(undef, ny, ny)
        KtiFZW = Matrix{T}(undef, ns, ny)
        ystar = Vector{T}(undef, ny)
        Zstar = Matrix{T}(undef, ny, ns)
        Hstar = Matrix{T}(undef, ny, ny)
        PZi = Vector{T}(undef, ns)
        lik = Vector{T}(undef, nobs)
        kalman_tol = 1e-12
        new(csmall, Zsmall, iZsmall, QQ, v, F, cholF, iFv, a1, K, RQ, ZP, M, W,
            ZW, ZWM, iFZWM, TW, iFZW, KtiFZW, ystar, Zstar, Hstar, PZi, lik, kalman_tol)
    end
end

FastKalmanLikelihoodWs(ny, ns, np, nobs) = FastKalmanLikelihoodWs{Float64, Int64}(ny, ns, np, nobs)

"""
K doesn't represent the same matrix as above
"""
function fast_kalman_likelihood(Y::Matrix{U},
                                Z::AbstractVecOrMat{W},
                                H::Matrix{U},
                                T::Matrix{U},
                                R::Matrix{U},
                                Q::Matrix{U},
                                a::Vector{U},
                                P::Matrix{U},
                                start::V,
                                last::V,
                                presample::V,
                                ws::KalmanWs) where {U <: AbstractFloat, V <: Integer, W <: Real}
    ny = size(Y,1)
    nobs = last - start + 1
    get_QQ!(ws.QQ, R, Q, ws.RQ)
    # F  = Z*P*Z' + H
    get_F!(ws.F, ws.ZP, Z, P, H)
    get_cholF!(ws.cholF, ws.F)
    # K = Z*P
    copy!(ws.K, ws.ZP)
    # W = T*K'
    mul!(ws.W, T, transpose(ws.K))
    # M = -iF
    get_M!(ws.M, ws.cholF, ws.ZW)
    t = start
    iy = (start - 1)*ny + 1
    @inbounds while t <= last
        # v  = Y[:,t] - Z*a
        get_v!(ws.v, Y, Z, a, iy, ny)
        iy += ny
        # iFv = inv(F)*v
        get_iFv!(ws.iFv, ws.cholF, ws.v)
        ws.lik[t] = log(det_from_cholesky(ws.cholF)) + LinearAlgebra.dot(ws.v, ws.iFv)
        # a = T(a + K'*iFv)
        update_a!(a, ws.K, ws.iFv, ws.a1, T)
        # M = M + M*W'*Z'iF*Z*W*M
        update_M!(ws.M, Z, ws.W, ws.cholF, ws.ZW, ws.ZWM, ws.iFZWM)
        # F =  F + Z*W*M*W'Z'
        gemm!('N', 'T', 1.0, ws.ZWM, ws.ZW, 1.0, ws.F)
        # cholF
        get_cholF!(ws.cholF, ws.F)
        # K = K + W*M*W'*Z'
        update_K!(ws.K, ws.ZWM, ws.W)
        # W = T(W - K'*iF*Z*W)
        update_W!(ws.W, ws.ZW, ws.cholF, T, ws.K, ws.iFZW, ws.KtiFZW)
        t += 1
    end
    lik_cst = (nobs - presample)*ny*log(2*pi)
    vlik = view(ws.lik, start + presample:last)
    return -0.5*(lik_cst + sum(vlik))
end

function fast_kalman_likelihood(Y::Matrix{U},
                                Z::AbstractVecOrMat{W},
                                H::Matrix{U},
                                T::Matrix{U},
                                R::Matrix{U},
                                Q::Matrix{U},
                                a::Vector{U},
                                P::Matrix{U},
                                start::V,
                                last::V,
                                presample::V,
                                ws::KalmanWs,
                                data_pattern::Vector{Vector{V}}) where {U <: AbstractFloat, V <: Integer, W <: Real}
    ny = size(Y,1)
    nobs = last - start + 1
    get_QQ!(ws.QQ, R, Q, ws.RQ)
    l2pi = log(2*pi)
    # F  = Z*P*Z' + H
    get_F!(ws.F, ws.ZP, Z, P, H)
    get_cholF!(ws.cholF, ws.F)
    # K = Z*P
    copy!(ws.K, ws.ZP)
    # W = T*K'
    mul!(ws.W, T, transpose(ws.K))
    # M = -iF
    get_M!(ws.M, ws.cholF, ws.ZW)
    t = start
    iy = (start - 1)*ny + 1
    @inbounds while t <= last
        pattern = data_pattern[t]
        ndata = length(pattern)
        vv = view(ws.v, 1:ndata)
        vF = view(ws.F, 1:ndata, 1:ndata)
        vcholF = view(ws.cholF, 1:ndata, 1:ndata)
        viFv = view(ws.iFv, 1:ndata)
        vK = view(ws.K, 1:ndata, :)
        vW = view(ws.W, :, 1:ndata)
        vZW = view(ws.ZW, 1:ndata, 1:ndata)
        viFZW = view(ws.iFZW, 1:ndata, 1:ndata)
        vZWM = view(ws.ZWM, 1:ndata, 1:ndata)
        viFZWM = view(ws.iFZWM, 1:ndata, 1:ndata)
        vKtiFZW = view(ws.KtiFZW, :, 1:ndata)
        vZsmall = get_vZsmall(ws.Zsmall, ws.iZsmall, Z, pattern, ndata, ny)

        # v  = Y[:,t] - Z*a
        get_v!(vv, Y, vZsmall, a, t, pattern)
        iy += ny
        # iFv = inv(F)*v
        get_iFv!(viFv, vcholF, vv)
        ws.lik[t] = ndata*l2pi + log(det_from_cholesky(vcholF)) + LinearAlgebra.dot(vv, viFv)
        # a = T(a + K'*iFv)
        update_a!(a, vK, viFv, ws.a1, T)
        # M = M + M*W'*Z'iF*Z*W*M
        update_M!(ws.M, Z, vW, vcholF, vZW, vZWM, viFZWM)
        # F =  F + Z*W*M*W'Z'
        gemm!('N', 'T', 1.0, vZWM, vZW, 1.0, vF)
        # cholF
        get_cholF!(vcholF, vF)
        # K = K + W*M*W'*Z'
        update_K!(vK, vZWM, vW)
        # W = T(W - K'*iF*Z*W)
        update_W!(vW, vZW, vcholF, T, vK, viFZW, vKtiFZW)
        t += 1
    end
    vlik = view(ws.lik, start + presample:last)
    return -0.5*sum(vlik)
end

struct DiffuseKalmanLikelihoodWs{T, U} <: KalmanWs{T, U}
    csmall::Vector{T}
    Zsmall::Matrix{T}
    iZsmall::Vector{U}
    QQ::Matrix{T}
    RQ::Matrix{T}
    v::Vector{T}
    F::Matrix{T}
    iF::Matrix{T}
    iFv::Vector{T}
    a1::Vector{T}
    cholF::Matrix{T}
    ZP::Matrix{T}
    Fstar::Matrix{T}
    ZPstar::Matrix{T}
    K::Matrix{T}
    iFZ::Matrix{T}
    K1::Matrix{T}
    PTmp::Matrix{T}
    uK0::Vector{T}
    uK1::Vector{T}
    K0_F1::Vector{T}
    ystar::Vector{T}
    Zstar::Matrix{T}
    Hstar::Matrix{T}
    PZi::Vector{T}
    lik::Vector{T}
    kalman_tol::T
    function DiffuseKalmanLikelihoodWs{T, U}(ny::U, ns::U, np::U, nobs::U) where {T <: AbstractFloat, U <: Integer}
        csmall = Vector{T}(undef, ny)
        Zsmall = Matrix{T}(undef, ny, ns)
        iZsmall = Vector{U}(undef, ny)
        QQ = Matrix{T}(undef, ns, ns)
        RQ = Matrix{T}(undef, ns, np)
        v = Vector{T}(undef, ny)
        F = Matrix{T}(undef, ny, ny)
        iF = Matrix{T}(undef, ny,ny )
        iFv = Vector{T}(undef, ny)
        a1 = Vector{T}(undef, ns)
        cholF = Matrix{T}(undef, ny, ny)
        ZP = Matrix{T}(undef, ny, ns)
        Fstar = Matrix{T}(undef, ny, ny)
        ZPstar = Matrix{T}(undef, ny, ns)
        K = Matrix{T}(undef, ny, ns)
        iFZ = Matrix{T}(undef, ny, ns)
        K1 = Matrix{T}(undef, ny, ns)
        PTmp = Matrix{T}(undef, ns, ns)
        uK0 = Vector{T}(undef, ns)
        uK1 = Vector{T}(undef, ns)
        K0_F1 = Vector{T}(undef, ns)
        ystar = Vector{T}(undef, ny)
        Zstar = Matrix{T}(undef, ny, ns)
        Hstar = Matrix{T}(undef, ny, ny)
        PZi = Vector{T}(undef, ns)
        lik = zeros(T, nobs)
        kalman_tol = 1e-12
        new(csmall, Zsmall, iZsmall, QQ, RQ, v, F, iF, iFv, a1, cholF, ZP, Fstar,
            ZPstar, K, iFZ, K1, PTmp, uK0, uK1, K0_F1, ystar, Zstar, Hstar,
            PZi, lik, kalman_tol)
    end
end

DiffuseKalmanLikelihoodWs(ny, ns, np, nobs) = DiffuseKalmanLikelihoodWs{Float64, Int64}(ny, ns, np, nobs)

function diffuse_kalman_likelihood_init!(Y::Matrix{U},
                                         Z::AbstractVecOrMat{W},
                                         H::Matrix{U},
                                         T::Matrix{U},
                                         QQ::Matrix{U},
                                         a::Vector{U},
                                         Pinf::Matrix{U},
                                         Pstar::Matrix{U},
                                         start::V,
                                         last::V,
                                         tol::U,
                                         ws::KalmanWs) where {U <: AbstractFloat,
                                                              V <: Integer,
                                                              W <: Real}

    ny = size(Y, 1)
    t = start
    iy = (start - 1)*ny + 1
    diffuse_kalman_tol = 1e-8
    kalman_tol = 1e-8
    while t <= last
        # v  = Y[:,t] - Z*a
        get_v!(ws.v, Y, Z, a, iy, ny)
        iy += ny
        # F1 = Z*Pinf*Z'
        get_F!(ws.F, ws.ZP, Z, Pinf)
        info = get_cholF!(ws.cholF, ws.F)
        if info > 0
            if norm(ws.F) < tol 
                get_updated_Finfnull1!(a, Pinf, Pstar, ws.ZPstar, ws.cholF, ws.Fstar, Z, H, T, ws.K, QQ, ws.a1, ws.v, ws.PTmp, kalman_tol)
                # iFv = inv(F)*v
                get_iFv!(ws.iFv, ws.cholF, ws.v)
                ws.lik[t] = ny*log(2*pi) + log(det_from_cholesky(ws.cholF)) + LinearAlgebra.dot(ws.v, ws.iFv)
            else
                ws.lik[t] += univariate_step!(Y, t, Z, H, T, QQ, a, Pinf, Pstar, diffuse_kalman_tol, kalman_tol, ws)
            end
        else
            ws.lik[t] = log(det_from_cholesky(ws.cholF))
            # K0   = iF1*Z*Pinf                                   %define K0'=T^{-1}*K_0 with M_{\infty}=Pinf*Z'
            copy!(ws.K, ws.ZP)
            LAPACK.potrs!('U', ws.cholF, ws.K)
            # Fstar  = Z*Pstar*Z' + H;                                        %(5.7) DK(2012)
            get_F!(ws.Fstar, ws.ZPstar, Z, Pstar, H)
            # K1  = iF1*(Z*Pstar - Fstar*K0)                           %(5.12) DK(2012); note that there is a typo in DK (2003) with "+ K0" instead of "- K0", but it is correct in their appendix
            get_K1!(ws.K1, Z, Pstar, ws.Fstar, ws.K, ws.cholF)
            # Pstar  = T*(Pstar-Pstar*Z'*K0-Pinf*Z'*K1)*T'+QQ;         %(5.14) DK(2012)
            copy!(ws.PTmp, Pstar)
            gemm!('T','N',-1.0,ws.ZPstar, ws.K, 1.0, ws.PTmp)
            gemm!('T','N',-1.0,ws.ZP, ws.K1, 1.0, ws.PTmp)
            copy!(Pstar, ws.PTmp)
            mul!(ws.PTmp,T,Pstar)
            copy!(Pstar, QQ)
            gemm!('N','T',1.0,ws.PTmp,T,1.0,Pstar)
            # Pinf   = T*(Pinf-Pinf*Z'*K0)*T';                             %(5.14) DK(2012)
            gemm!('T','N', -1.0,ws.ZP, ws.K,1.0,Pinf)
            mul!(ws.PTmp,T,Pinf)
            mul!(Pinf,ws.PTmp,transpose(T))
            # a      = T*(a+K0*v);                                          %(5.13) DK(2012)
            update_a!(a, ws.K, ws.v, ws.a1, T)
        end
        if norm(Pinf) < tol
            return t
        end
        t += 1
    end
    t
end

function diffuse_kalman_likelihood_init!(Y::Matrix{U},
                                         Z::AbstractVecOrMat{W},
                                         H::Matrix{U},
                                         T::Matrix{U},
                                         QQ::Matrix{U},
                                         a::Vector{U},
                                         Pinf::Matrix{U},
                                         Pstar::Matrix{U},
                                         start::V,
                                         last::V,
                                         tol::U,
                                         ws::KalmanWs,
                                         data_pattern::Vector{Vector{V}}) where {U <: AbstractFloat,
                                                                                 V <: Integer,
                                                                                 W <: Real}

    ny = size(Y, 1)
    t = start
    iy = (start - 1)*ny + 1
    diffuse_kalman_tol = 1e-8
    l2pi = log(2*pi)
    kalman_tol = 1e-8
    while t <= last
        pattern = data_pattern[t]
        ndata = length(pattern)
        vH = view(H, pattern, pattern)
        vv = view(ws.v, 1:ndata)
        vF = view(ws.F, 1:ndata, 1:ndata)
        vFstar = view(ws.Fstar, 1:ndata, 1:ndata)
        vZP = view(ws.ZP, 1:ndata, :)
        vZPstar = view(ws.ZPstar, 1:ndata, :)
        vcholF = view(ws.cholF, 1:ndata, 1:ndata)
        viFv = view(ws.iFv, 1:ndata)
        vK = view(ws.K, 1:ndata, :)
        vK1 = view(ws.K1, 1:ndata, :)
        vZsmall = get_vZsmall(ws.Zsmall, ws.iZsmall, Z, pattern, ndata, ny)

        # v  = Y[:,t] - Z*a
        get_v!(vv, Y, vZsmall, a, t, pattern)
        iy += ny
        # F1 = Z*Pinf*Z'
        get_F!(vF, vZP, vZsmall, Pinf)
        info = get_cholF!(vcholF, vF)
        if info > 0
            if norm(vF) < tol
                get_updated_Finfnull!(a, Pinf, Pstar, vZPstar, vcholF, vFstar, vZsmall, vH, T, vK, QQ, ws.a1, vv, kalman_tol)
                # iFv = inv(F)*v
                get_iFv!(viFv, vcholF, vv)
                ws.lik[t] = ndata*l2pi + log(det_from_cholesky(vcholF)) + LinearAlgebra.dot(vv, viFv)
                continue
            else
                ws.lik[t] += ndata*l2pi + univariate_step!(Y, t, vZsmall, H, T, QQ, a, Pinf, Pstar, diffuse_kalman_tol, kalman_tol, pattern, ws, pattern)
            end
        else
            ws.lik[t] = ndata*l2pi + log(det_from_cholesky(vcholF))
            # K0   = iF1*Z*Pinf                                   %define K0'=T^{-1}*K_0 with M_{\infty}=Pinf*Z'
            copy!(vK, vZP)
            LAPACK.potrs!('U', vcholF, vK)
            # Fstar  = Z*Pstar*Z' + H;                                        %(5.7) DK(2012)
            get_F!(vFstar, vZPstar, vZsmall, Pstar, vH)
            # K1  = iF1*(Z*Pstar - Fstar*K0)                           %(5.12) DK(2012); note that there is a typo in DK (2003) with "+ K0" instead of "- K0", but it is correct in their appendix
            get_K1!(vK1, Z, Pstar, vFstar, vK, vcholF)
            # Pstar  = T*(Pstar-Pstar*Z'*K0-Pinf*Z'*K1)*T'+QQ;         %(5.14) DK(2012)
            copy!(ws.PTmp, Pstar)
            gemm!('T','N',-1.0, vZPstar, vK, 1.0, ws.PTmp)
            gemm!('T','N',-1.0, vZP, vK1, 1.0, ws.PTmp)
            copy!(Pstar, ws.PTmp)
            mul!(ws.PTmp,T,Pstar)
            copy!(Pstar, QQ)
            gemm!('N','T',1.0,ws.PTmp,T,1.0,Pstar)
            # Pinf   = T*(Pinf-Pinf*Z'*K0)*T';                             %(5.14) DK(2012)
            gemm!('T','N', -1.0, vZP, ws.K,1.0,Pinf)
            mul!(ws.PTmp,T,Pinf)
            mul!(Pinf,ws.PTmp,transpose(T))
            # a      = T*(a+K0*v);                                          %(5.13) DK(2012)
            update_a!(a, vK, vv, ws.a1, T)
        end
        if norm(Pinf) < tol
            return t
        end
        t += 1
    end
    t
end

function diffuse_kalman_likelihood(Y::Matrix{U},
                                   Z::AbstractVecOrMat{W},
                                   H::Matrix{U},
                                   T::Matrix{U},
                                   R::Matrix{U},
                                   Q::Matrix{U},
                                   a::Vector{U},
                                   Pinf::Matrix{U},
                                   Pstar::Matrix{U},
                                   start::V,
                                   last::V,
                                   presample::V,
                                   tol::U,
                                   ws::DiffuseKalmanLikelihoodWs) where {U <: AbstractFloat,
                                                                         V <: Integer,
                                                                         W <: Real}
    ny = size(Y,1)
    nobs = last - start + 1
    get_QQ!(ws.QQ, R, Q, ws.RQ)
    t = diffuse_kalman_likelihood_init!(Y, Z, H, T, ws.QQ, a, Pinf, Pstar, start, last, tol, ws)
    kalman_likelihood(Y, Z, H, T, R, Q, a, Pstar, t + 1, last, presample, ws)
    lik_cst = (nobs - presample)*ny*log(2*pi)
    vlik = view(ws.lik, start + presample:last)
    return -0.5*(lik_cst + sum(vlik))
end

function diffuse_kalman_likelihood(Y::Matrix{U},
                                   Z::AbstractVecOrMat{W},
                                   H::Matrix{U},
                                   T::Matrix{U},
                                   R::Matrix{U},
                                   Q::Matrix{U},
                                   a::Vector{U},
                                   Pinf::Matrix{U},
                                   Pstar::Matrix{U},
                                   start::V,
                                   last::V,
                                   presample::V,
                                   tol::U,
                                   ws::DiffuseKalmanLikelihoodWs,
                                   data_pattern::Vector{Vector{V}}) where {U <: AbstractFloat,
                                                                         V <: Integer,
                                                                         W <: Real}
    ny = size(Y,1)
    nobs = last - start + 1
    get_QQ!(ws.QQ, R, Q, ws.RQ)
    t = diffuse_kalman_likelihood_init!(Y, Z, H, T, ws.QQ, a, Pinf, Pstar, start, last, tol, ws, data_pattern)
    kalman_likelihood(Y, Z, H, T, R, Q, a, Pstar, t + 1, last, presample, ws, data_pattern)
    vlik = view(ws.lik, start + presample:last)
    return -0.5*sum(vlik)
end

