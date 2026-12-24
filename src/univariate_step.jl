#=
function univariate_step!(t, Y, Z, H, T, QQ, a, P, kalman_tol, ws)
    ws.vH = changeH ? view(H, :, :, t) : view(H, :, :)
    if isdiag(vH)
        univariate_step_0(y, Z, vH, T, QQ, a, P, kalman_tol, ws)
    else
        copy!(ws.ystar, y)
        transformed_measurement!(ws.ystar, ws.Zstar, ws.Hstar, y, Z, ws.vH, changeH)
        univariate_step_0(ws.ystar, ws.Zstar, ws.Hstar, T, QQ, a, P, kalman_tol, ws)
    end
end
=#

#=
function transformed_measurement!(ystar, Zstar, y, Z, cholH)
    UTcholH = UpperTriangular(cholH)
    ystar .= transpose(UTcholH)\y
    Zstar .= transpose(UTcholH)\Z
    #=`
    copy!(ystar, y)
    ldiv!(UTcholH, ystar)
    copy!(Zstar, Z)
    ldiv!(UTcholH, Zstar)
    =#
end
=#

function logproddiag(A)
    @assert isdiag(A)
    y = 0
    for i in 1:size(A, 1)
        y += log(A[i, i])
    end
    return y
end

function univariate_step!(Y, t, Z, H, T, RQR, a, P, kalman_tol, ws)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    for i=1:ny
        Zi = view(ws.Zstar, i, :)
        v = get_v!(ws.ystar, ws.Zstar, a, i)
        F = get_F(Zi, P, H[i,i], ws.PZi)
        if abs(F) > kalman_tol
            a .+= (v/F) .* ws.PZi
            # P = P - PZi*PZi'/F
            ger!(-1.0/F, ws.PZi, ws.PZi, P)
            llik += log(F) + v*v/F
        end
    end
    mul!(ws.a1, T, a)
    a .= ws.a1
    mul!(ws.PTmp, T, P)
    copy!(P, RQR)
    mul!(P, ws.PTmp, T', 1.0, 1.0)
    return llik
end

function univariate_step!(Y, t, Z, H, T, RQR, a, P, kalman_tol, ws, pattern)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    ndata = length(pattern)
    for i in 1:ndata
        Zi = view(ws.Zstar, pattern[i], :)
        v = get_v!(ws.ystar, ws.Zstar, a, pattern[i])
        F = get_F(Zi, P, H[i,i], ws.PZi)
        if abs(F) > kalman_tol
            a .+= (v/F) .* ws.PZi
            # P = P - PZi*PZi'/F
            ger!(-1.0/F, ws.PZi, ws.PZi, P)
            llik += log(F) + v*v/F
        end
    end
    mul!(ws.a1, T, a)
    a .= ws.a1
    mul!(ws.PTmp, T, P)
    copy!(P, RQR)
    mul!(P, ws.PTmp, T', 1.0, 1.0)
    return llik
end

function univariate_step!(Y, t, c, Z, H, d, T, RQR, a, P, kalman_tol, ws)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    for i=1:ny
        Zi = view(ws.Zstar, i, :)
        v = get_v!(ws.ystar, c, ws.Zstar, a, i)
        F = get_F(Zi, P, H[i,i], ws.PZi)
        if abs(F) > kalman_tol
            a .+= d + (v/F) .* ws.PZi
            # P = P - PZi*PZi'/F
            ger!(-1.0/F, ws.PZi, ws.PZi, P)
            llik += log(F) + v*v/F
        end
    end
    copy!(ws.a1, d)
    mul!(ws.a1, T, a, 1.0, 1.0)
    a .= ws.a1
    mul!(ws.PTmp, T, P)
    copy!(P, RQR)
    mul!(P, ws.PTmp, T', 1.0, 1.0)
    return llik
end

function univariate_step!(Y, t, c, Z, H, d, T, RQR, a, P, kalman_tol, ws, pattern)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    ndata = length(pattern)
    for i=1:ndata
        Zi = view(ws.Zstar, pattern[i], :)
        v = get_v!(ws.ystar, c, ws.Zstar, a, pattern[i])
        F = get_F(Zi, P, H[i,i], ws.PZi)
        if abs(F) > kalman_tol
            a .+= d + (v/F) .* ws.PZi
            # P = P - PZi*PZi'/F
            ger!(-1.0/F, ws.PZi, ws.PZi, P)
            llik += log(F) + v*v/F
        end
    end
    copy!(ws.a1, d)
    mul!(ws.a1, T, a, 1.0, 1.0)
    a .= ws.a1
    mul!(ws.PTmp, T, P)
    copy!(P, RQR)
    mul!(P, ws.PTmp, T', 1.0, 1.0)
    return llik
end

function extended_univariate_step!(att, a1, Ptt, P1, Y, t, c, Z, H, d, T, RQR, a, P, kalman_tol, ws, pattern)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    ndata = length(pattern)
    copy!(att, a)
    copy!(Ptt, P)
    for i=1:ndata
        Zi = view(ws.Zstar, pattern[i], :)
        v = get_v!(ws.ystar, c, ws.Zstar, att, pattern[i])
        F = get_F(Zi, Ptt, H[i,i], ws.PZi)
        if abs(F) > kalman_tol
            att .+= (v/F) .* ws.PZi
            # P = P - PZi*PZi'/F
            ger!(-1.0/F, ws.PZi, ws.PZi, Ptt)
            llik += log(F) + v*v/F
        end
    end
    copy!(a1, d)
    mul!(a1, T, att, 1.0, 1.0)
    mul!(ws.PTmp, T, Ptt)
    copy!(P1, RQR)
    mul!(P1, ws.PTmp, T', 1.0, 1.0)
    return llik
end

function diffuse_univariate_step!(Y, t, Z, H, T, RQR, a, Pinf, Pstar, diffuse_kalman_tol, kalman_tol, ws)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    for i in axes(Y,1)
        Zi = view(Z, i, :)
        v = get_v!(ws.ystar, ws.Zstar, a, i)
        ws.v[i] = v
        ZPinf = view(ws.ZP, i, :)
        ZPstar = view(ws.ZPstar, i, :)
        K0 = view(ws.K0, i, :, t)
        K1 = view(ws.K, i, :, t)
        Fstar = get_Fstar!(Zi, Pstar, H[i, i], ZPstar)
        Finf = get_Finf!(Zi, Pinf, ZPinf)
        ws.F[i, i] = Finf
        ws.Fstar[i, i] = Fstar
        # Conduct check of rank
        # Pinf and Finf are always scaled such that their norm=1: Fstar/Pstar, instead,
        # depends on the actual values of std errors in the model and can be badly scaled.
        # experience is that diffuse_kalman_tol has to be bigger than kalman_tol, to ensure
        # exiting the diffuse filter properly, avoiding tests that provide false non-zero rank for Pinf.
        # Also the test for singularity is better set coarser for Finf than for Fstar for the same reason
        if Finf > diffuse_kalman_tol                 # F_{\infty,t,i} = 0, use upper part of bracket on p. 175 DK (2012) for w_{t,i}
            copy!(K0, ZPinf)
            rmul!(K0, 1/Finf)
            a .+= v.*K0
            # Pstar     = Pstar + K0*(K0_Finf'*(Fstar/Finf)) - K1*K0_Finf' - K0_Finf*K1'
            ger!( Fstar/Finf, ZPinf, K0, Pstar)
            ger!( -1.0, ZPstar, K0, Pstar)
            ger!( -1.0, K0, ZPstar, Pstar)
            # Pinf      = Pinf - K0*K0_Finf'
            ger!(-1.0, ZPinf, K0, Pinf)
            llik += log(Finf) + log(Fstar) + v^2/Fstar
        elseif Fstar > kalman_tol
            llik += log(Fstar) + v*v/Fstar
            copy!(K1, ZPstar)
            rmul!(K1, 1/Fstar)
            a .+= K1.*v
            ger!(-1/Fstar, ZPstar, ZPstar, Pstar)
        else
            # do nothing as a_{t,i+1}=a_{t,i} and P_{t,i+1}=P_{t,i}, see
            # p. 157, DK (2012)
        end
    end
    mul!(ws.a1, T, a)
    a .= ws.a1
    mul!(ws.PTmp, T, Pinf)
    mul!(Pinf, ws.PTmp, transpose(T))
    mul!(ws.PTmp, T, Pstar)
    copy!(Pstar, RQR)
    mul!(Pstar, ws.PTmp, transpose(T), 1.0, 1.0)
    return llik
end

function diffuse_univariate_step!(Y, t, Z, H, T, RQR, a, Pinf, Pstar, diffuse_kalman_tol, kalman_tol, ws, pattern)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, ws.Zstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
    else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    ndata = length(pattern)
    for i=1:ndata
        Zi = view(ws.Zstar, pattern[i], :)
        v = get_v!(ws.ystar, ws.Zstar, a, pattern[i])
        ws.v[i] = v
        ZPinf = view(ws.ZP, i, :)
        ZPstar = view(ws.ZPstar, i, :)
        K0 = view(ws.K0, i, :)
        K1 = view(ws.K, i, :)
        Fstar = get_Fstar!(Zi, Pstar, H[i, i], ZPstar)
        Finf = get_Finf!(Zi, Pinf, ZPinf)
        ws.F[i, i] = Finf
        ws.Fstar[i, i] = Fstar
           # Conduct check of rank
        # Pinf and Finf are always scaled such that their norm=1: Fstar/Pstar, instead,
        # depends on the actual values of std errors in the model and can be badly scaled.
        # experience is that diffuse_kalman_tol has to be bigger than kalman_tol, to ensure
        # exiting the diffuse filter properly, avoiding tests that provide false non-zero rank for Pinf.
        # Also the test for singularity is better set coarser for Finf than for Fstar for the same reason
        if Finf > diffuse_kalman_tol                 # F_{\infty,t,i} = 0, use upper part of bracket on p. 175 DK (2012) for w_{t,i}
            copy!(K0, ZPinf)
            rmul!(K0, 1/Finf)
            a .+= v .* K0
            # Pstar     = Pstar + K0*(K0_Finf'*(Fstar/Finf)) - K1*K0_Finf' - K0_Finf*K1'
            ger!( Fstar/Finf, ZPinf, K0, Pstar)
            ger!( -1.0, ZPstar, K0, Pstar)
            ger!( -1.0, K0, ZPstar, Pstar)
            # Pinf      = Pinf - K0*K0_Finf'
            ger!(-1.0, ZPinf, K0, Pinf)
            llik += log(Finf) + log(Fstar) + v*v/Fstar
        elseif Fstar > kalman_tol
            llik += log(Fstar) + v*v/Fstar
            a .+= K1.*(v/Fstar)
            ger!(-1/Fstar, K1, K1, Pstar)
        else
            # do nothing as a_{t,i+1}=a_{t,i} and P_{t,i+1}=P_{t,i}, see
            # p. 157, DK (2012)
        end
    end
    mul!(ws.PTmp, T, Pinf)
    mul!(Pinf, ws.PTmp, transpose(T))
    mul!(ws.PTmp, T, Pstar)
    copy!(Pstar, RQR)
    mul!(Pstar, ws.PTmp, transpose(T), 1.0, 1.0)
    mul!(ws.a1, T, a)
    a .= ws.a1
    return llik
end

function extended_diffuse_univariate_step!(att, a1, Pinftt, Pinf1, Pstartt, Pstar1, Y, t, c, Z, H, d, T, RQR, a, Pinf, Pstar, diffuse_kalman_tol, kalman_tol, ws, pattern)
    ny = size(Y,1)
    if !isdiag(H)
        error("singular F with non-diagonal H matrix not yet supported")
        transformed_measurement!(ws.ystar, vZstar, view(Y, :, t), Z, ws.cholH)
        H = I(ny)
	else
        copy!(ws.ystar, view(Y, :, t))
        copy!(ws.Zstar, Z)
    end
    llik = 0.0
    ndata = length(pattern)
    copy!(att, a)
    copy!(Pinftt, Pinf)
    copy!(Pstartt, Pstar)
    for i=1:ndata
        Zi = view(ws.Zstar, pattern[i], :)
        K0 = view(ws.K0, i, :, t)
        K1 = view(ws.K, i, :, t)
        v = get_v!(ws.ystar, c, ws.Zstar, att, pattern[i])    
        vZPinf = view(ws.ZP, pattern[i], :)
        vZPstar = view(ws.ZPstar, pattern[i], :)
        Fstar = get_Fstar!(Zi, Pstartt, H[i, i], vZPstar)
        Finf = get_Finf!(Zi, Pinftt, vZPinf)
    
        # Conduct check of rank
        # Pinf and Finf are always scaled such that their norm=1: Fstar/Pstar, instead,
        # depends on the actual values of std errors in the model and can be badly scaled.
        # experience is that diffuse_kalman_tol has to be bigger than kalman_tol, to ensure
        # exiting the diffuse filter properly, avoiding tests that provide false non-zero rank for Pinf.
        # Also the test for singularity is better set coarser for Finf than for Fstar for the same reason
        if Finf > diffuse_kalman_tol                 # F_{\infty,t,i} = 0, 
                                                     #use upper part of bracket #on p. 175 DK (2012) for 
                                                     #w_{t,i}
            K0 .= vZPinf ./ Finf
            K1 .= (vZPstar .- (Fstar/Finf) .* vZPinf) ./ Finf
            att .+=  v .* K0 
            # Pstar     = Pstar - K0*ZPstar´ - K1*ZPinf'_
            ger!( -1.0, K0, vZPstar, Pstartt)
            ger!( -1.0, K1, vZPinf, Pstartt)
            # Pinf      = Pinf - K0*ZPinf´
            ger!(-1.0, K0, vZPinf, Pinftt)
            # (a negative Fstar: the logarithm below would be a DomainError)
            Fstar < 0 && throw(UnivariateSmootherRequired(t))
            llik += log(Finf) + log(Fstar) + v*v/Fstar
        elseif Fstar > kalman_tol
            K1 .= vZPstar ./ Fstar
            K0 .= K1
            att .+= v .* K1
            ger!(-1.0, K1, vZPstar, Pstartt)
            llik += log(Fstar) + v*v/Fstar
        else
            # do nothing as a_{t,i+1}=a_{t,i} and P_{t,i+1}=P_{t,i}, see
            # p. 157, DK (2012)
        end
        # column t (ws.v[i] wrote in column 1 whatever the period): the smoother reads ws.v[:, t]
        ws.v[i, t] = v
        ws.F[i, i, t] = Finf
        ws.Fstar[i, i, t] = Fstar
    end
    copy!(a1, d)
    mul!(a1, T, att, 1.0, 1.0)
    mul!(ws.PTmp, T, Pinftt)
    mul!(Pinf1, ws.PTmp, transpose(T))
    mul!(ws.PTmp, T, Pstartt)
    copy!(Pstar1, RQR)
    mul!(Pstar1, ws.PTmp, transpose(T), 1.0, 1.0)
    return llik
end

# Smoother step of the univariate diffuse Kalman smoother for one period (observations processed
# from the last to the first), ported from the diffuse part of the backward pass of
# matlab/kalman/missing_DiffuseKalmanSmootherH3_Z.m (Dynare 7.2); KD (2000), eq. (25), DK (2012),
# eq. 5.29. On entry r0_1, r1_1 hold r_{t,p_t} = T'*r_t and r1_{t,p_t} (and N0, N1, N2 hold
# N_{t,p_t} = T'*N_t*T, ...); on exit r0, r1 (r0_1, r1_1) and N0, N1, N2 hold the values for
# r_{t,0}. The filter (extended_diffuse_univariate_step!) stores K0 = Kinf/Finf (row i) and
# K1 = (Kstar - Kinf*Fstar/Finf)/Finf when Finf > 0, K1 = Kstar/Fstar otherwise, so that
# Linf = I - K0*Z_i and MATLAB's L0 = -K1*Z_i (Finf > 0), L_i = I - K1*Z_i (Finf = 0).
function univariate_diffuse_smoother_step!(T::AbstractMatrix{W},
                                           Finf::AbstractMatrix{W},
                                           Fstar::AbstractMatrix{W},
                                           K0::AbstractMatrix{W},
                                           K1::AbstractMatrix{W},
                                           L0::AbstractMatrix{W},
                                           L1::AbstractMatrix{W},
                                           N0::AbstractMatrix{W},
                                           N1::AbstractMatrix{W},
                                           N2::AbstractMatrix{W},
                                           r0::AbstractVector{W},
                                           r1::AbstractVector{W},
                                           r0_1::AbstractVector{W},
                                           r1_1::AbstractVector{W},
                                           v::AbstractVector{W},
                                           Z::AbstractArray{U},
                                           Pinf::AbstractArray{U},
                                           Pstar::AbstractArray{U},
                                           tol::W,
                                           ws::DiffuseKalmanSmootherWs) where {W <: AbstractFloat,  U <: Real}
    ny = size(Finf, 1)
    ns = size(L0, 1)
    for i = ny: -1: 1
        vZ = view(Z, i, :)
        vK0 = view(K0, i, :)
        vK1 = view(K1, i, :)
        if Finf[i, i] > tol
            iFinf = 1/Finf[i, i]
            # Linf = I - K0*Z_i (MATLAB's Linf), stored in L0
            copy!(L0, I(ns))
            ger!(-1.0, vK0, vZ, L0)
            # MATLAB's L0 = (Kinf*Fstar/Finf - Kstar)*Z_i/Finf = -K1*Z_i, stored in L1
            fill!(L1, 0.0)
            ger!(-1.0, vK1, vZ, L1)
            # r1_{t,i-1} = Z_i'*v_i/Finf + L0'*r0_{t,i} + Linf'*r1_{t,i}   (KD (2000), eq. (25))
            copy!(ws.tmp_ns, vZ)
            rmul!(ws.tmp_ns, v[i]*iFinf)
            mul!(ws.tmp_ns, transpose(L1), r0_1, 1.0, 1.0)
            mul!(ws.tmp_ns, transpose(L0), r1_1, 1.0, 1.0)
            copy!(r1, ws.tmp_ns)
            # r0_{t,i-1} = Linf'*r0_{t,i}   (KD (2000), eq. (25))
            mul!(r0, transpose(L0), r0_1)
            # N2 = -Z_i'*Z_i*Fstar/Finf^2 + Linf'*N2*Linf + Linf'*N1*L0 + L0'*N1'*Linf + L0'*N0*L0
            # (DK (2012), eq. 5.29), with the old N0, N1
            mul!(ws.PTmp, transpose(L0), N2)
            mul!(ws.PTmp, transpose(L1), transpose(N1), 1.0, 1.0)
            mul!(N2, ws.PTmp, L0)
            mul!(ws.PTmp, transpose(L0), N1)
            mul!(ws.PTmp, transpose(L1), N0, 1.0, 1.0)
            mul!(N2, ws.PTmp, L1, 1.0, 1.0)
            ger!(-Fstar[i, i]*iFinf*iFinf, vZ, vZ, N2)
            # N1 = Z_i'*Z_i/Finf + Linf'*N1*Linf + L0'*N0*Linf   (DK (2012), eq. 5.29)
            mul!(ws.PTmp, transpose(L0), N1)
            mul!(ws.PTmp, transpose(L1), N0, 1.0, 1.0)
            mul!(N1, ws.PTmp, L0)
            ger!(iFinf, vZ, vZ, N1)
            # N0 = Linf'*N0*Linf
            mul!(ws.PTmp, transpose(L0), N0)
            mul!(N0, ws.PTmp, L0)
        elseif Fstar[i, i] > tol
            iFstar = 1/Fstar[i, i]
            # L_i = I - Kstar*Z_i/Fstar = I - K1*Z_i, stored in L1
            copy!(L1, I(ns))
            ger!(-1.0, vK1, vZ, L1)
            # r0_{t,i-1} = Z_i'*v_i/Fstar + L_i'*r0_{t,i}; r1 unchanged
            copy!(ws.tmp_ns, vZ)
            rmul!(ws.tmp_ns, v[i]*iFstar)
            mul!(ws.tmp_ns, transpose(L1), r0_1, 1.0, 1.0)
            copy!(r0, ws.tmp_ns)
            copy!(r1, r1_1)
            # N1 = N1*L_i (the covariance of r1 and r0, and r0 has changed;
            # missing_DiffuseKalmanSmootherH3_Z.m leaves N_1 unchanged, a bug); N2 unchanged
            mul!(ws.PTmp, N1, L1)
            copy!(N1, ws.PTmp)
            # N0 = Z_i'*Z_i/Fstar + L_i'*N0*L_i
            mul!(ws.PTmp, transpose(L1), N0)
            mul!(N0, ws.PTmp, L1)
            ger!(iFstar, vZ, vZ, N0)
        else
            copy!(r0, r0_1)
            copy!(r1, r1_1)
        end
        copy!(r0_1, r0)
        copy!(r1_1, r1)
    end 
end

# The same without the N matrices (no variances of the smoothed variables or shocks)
function univariate_diffuse_smoother_step!(T::AbstractMatrix{W},
                                           Finf::AbstractMatrix{W},
                                           Fstar::AbstractMatrix{W},
                                           K0::AbstractMatrix{W},
                                           K1::AbstractMatrix{W},
                                           L0::AbstractMatrix{W},
                                           L1::AbstractMatrix{W},
                                           r0::AbstractVector{W},
                                           r1::AbstractVector{W},
                                           r0_1::AbstractVector{W},
                                           r1_1::AbstractVector{W},
                                           v::AbstractVector{W},
                                           Z::AbstractArray{U},
                                           tol::W,
                                           ws::DiffuseKalmanSmootherWs) where {W <: AbstractFloat,
                                                                               U <: Real}
    ny = size(Finf, 1)
    for i = ny: -1: 1
        vZ = view(Z, i, :)
        vK0 = view(K0, i, :)
        vK1 = view(K1, i, :)
        if Finf[i, i] > tol
            # r1_{t,i-1} = Z_i'*v_i/Finf + L0'*r0_{t,i} + Linf'*r1_{t,i}, with Linf = I - K0*Z_i,
            # L0 = -K1*Z_i;  r0_{t,i-1} = Linf'*r0_{t,i}   (KD (2000), eq. (25))
            k1r0 = dot(vK1, r0_1)
            k0r1 = dot(vK0, r1_1)
            k0r0 = dot(vK0, r0_1)
            @inbounds for j in eachindex(r1)
                r1[j] = vZ[j]*(v[i]/Finf[i, i] - k1r0 - k0r1) + r1_1[j]
                r0[j] = r0_1[j] - vZ[j]*k0r0
            end
        elseif Fstar[i, i] > tol
            # r0_{t,i-1} = Z_i'*v_i/Fstar + L_i'*r0_{t,i}, L_i = I - K1*Z_i; r1 unchanged
            k1r0 = dot(vK1, r0_1)
            @inbounds for j in eachindex(r0)
                r0[j] = r0_1[j] + vZ[j]*(v[i]/Fstar[i, i] - k1r0)
            end
            copy!(r1, r1_1)
        else
            copy!(r0, r0_1)
            copy!(r1, r1_1)
        end
        copy!(r0_1, r0)
        copy!(r1_1, r1)
    end
end
