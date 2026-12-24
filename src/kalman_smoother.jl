struct KalmanSmootherWs{T, U} <: KalmanWs{T, U}
    csmall::Vector{T}
    Zsmall::Matrix{T}
    # necessary for Z selecting vector with missing variables
    iZsmall::Vector{U}
    RQ::Matrix{T}
    QQ::Matrix{T}
    v::Matrix{T}
    F::Matrix{T}
    cholF::Array{T}
    cholH::Matrix{T}
    iF::Array{T}
    iFv::Array{T}
    a1::Vector{T}
    r::Vector{T}
    r_1::Vector{T}
    at_t::Matrix{T}
    K::Array{T}
    KDK::Array{T}
    L::Matrix{T}
    L1::Matrix{T}
    N::Matrix{T}
    N_1::Matrix{T}
    ZP::Matrix{T}
    Kv::Matrix{T}
    iFZ::Matrix{T}
    PTmp::Matrix{T}
    oldP::Matrix{T}
    lik::Vector{T}
    KT::Matrix{T}
    D::Matrix{T}
    ystar::Vector{Union{AbstractFloat, Missing}}
    Zstar::Matrix{T}
    Hstar::Matrix{T}
    PZi::Vector{T}
    tmp_np::Vector{T}
    tmp_ns::Vector{T}
    tmp_ny::Vector{T}
    tmp_ns_np::AbstractArray{T}
    tmp_ny_ny::AbstractArray{T}
    tmp_ny_ns::AbstractArray{T}
    kalman_tol::T
    
    function KalmanSmootherWs{T, U}(ny::U, ns::U, np::U, nobs::U) where {T <: AbstractFloat, U <: Integer}
        csmall = Vector{T}(undef, ny)
        Zsmall = Matrix{T}(undef, ny, ns)
        iZsmall = Vector{U}(undef, ny)
        RQ = Matrix{T}(undef, ns, np)
        QQ = Matrix{T}(undef, ns, ns)
        F = Matrix{T}(undef, ny, ny)
        cholF = Array{T}(undef, ny, ny, nobs)
        cholH = Matrix{T}(undef, ny, ny)
        iF = Array{T}(undef, ny, ny, nobs)
        a1 = Vector{T}(undef, ns)
        v = Matrix{T}(undef, ny, nobs)
        iFv = Array{T}(undef, ny, nobs)
        r = zeros(T, ns)
        r_1 = zeros(T, ns)
        at_t = zeros(T, ns, nobs)
        K = Array{T}(undef, ny, ns, nobs)
        KDK = Array{T}(undef, ns, ny, nobs)
        L = Matrix{T}(undef, ns, ns)
        L1 = Matrix{T}(undef, ns, ns)
        N = zeros(T, ns, ns)
        N_1 = zeros(T, ns, ns)
        Kv = Matrix{T}(undef, ns, nobs)
        PTmp = Matrix{T}(undef, ns, ns)
        oldP = Matrix{T}(undef, ns, ns)
        ZP = Matrix{T}(undef, ny, ns)
        iFZ = Matrix{T}(undef, ny, ns)
        lik = Vector{T}(undef, nobs)
        KT = Matrix{T}(undef, ny, ns)
        D = Matrix{T}(undef, ny, ny)
        ystar = Vector{T}(undef, ny)
        Zstar = Matrix{T}(undef, ny, ns)
        Hstar = Matrix{T}(undef, ny, ny)
        PZi = Vector{T}(undef, ns)
        tmp_np = Vector{T}(undef, np)
        tmp_ns = Vector{T}(undef, ns)
        tmp_ny = Vector{T}(undef, ny)
        tmp_ns_np = Matrix{T}(undef, ns, np)
        tmp_ny_ny = Matrix{T}(undef, ny, ny)
        tmp_ny_ns = Matrix{T}(undef, ny, ns)
        kalman_tol = 1e-12

        new(csmall, Zsmall, iZsmall, RQ, QQ, v, F, cholF, cholH, iF,
            iFv, a1, r, r_1, at_t, K, KDK, L, L1, N, N_1, ZP, Kv,
            iFZ, PTmp, oldP, lik, KT, D, ystar, Zstar, Hstar, PZi,
            tmp_np, tmp_ns, tmp_ny, tmp_ns_np, tmp_ny_ny, tmp_ny_ns,
            kalman_tol)
    end
end

KalmanSmootherWs(ny, ns, np, nobs) = KalmanSmootherWs{Float64, Int64}(ny, ns, np, nobs)

# Z as a matrix (a selection vector gives the columns of the ones)
selection_matrix(Z::AbstractMatrix, ns) = Z
function selection_matrix(z::AbstractVector{<:Integer}, ns)
    Z = zeros(length(z), ns)
    for (i, j) in enumerate(z)
        Z[i, j] = 1.0
    end
    return Z
end

# Z of period t, all the observed variables, as a matrix (the univariate steps)
observation_matrix(Z::AbstractVecOrMat{<:AbstractFloat}, ns, t) = Z
observation_matrix(Z::AbstractArray{<:AbstractFloat, 3}, ns, t) = view(Z, :, :, t)
observation_matrix(z::AbstractVector{<:Integer}, ns, t) = selection_matrix(z, ns)
observation_matrix(z::AbstractMatrix{<:Integer}, ns, t) = selection_matrix(view(z, :, t), ns)

# kalman_tol, univariate: see kalman_filter!
function kalman_smoother!(Y::AbstractArray{V},
                          c::AbstractArray{U},
                          Z::AbstractArray{W},
                          H::AbstractArray{U},
                          d::AbstractArray{U},
                          T::AbstractArray{U},
                          R::AbstractArray{U},
                          Q::AbstractArray{U},
                          a::AbstractArray{U},
                          att::AbstractArray{U},
                          P::AbstractArray{U},
                          Ptt::AbstractArray{U},
                          alphah::AbstractArray{U},
                          epsilonh::AbstractArray{U},
                          etah::AbstractArray{U},
                          Valpha::AbstractArray{U},
                          Vepsilon::AbstractArray{U},
                          Veta::AbstractArray{U},
                          start::X,
                          last::X,
                          presample::X,
                          ws::KalmanWs,
                          data_pattern::Vector{Vector{X}};
                          kalman_tol::Union{Nothing, Real} = nothing,
                          univariate::Bool = false) where {U <: AbstractFloat, V <: Union{AbstractFloat, Missing}, W <: Real, X <: Integer}

    changeC = ndims(c) > 1
    changeH = ndims(H) > 2
    changeD = ndims(d) > 1
    changeT = ndims(T) > 2
    changeR = ndims(R) > 2
    changeQ = ndims(Q) > 2
    changeA = ndims(a) > 1
    changeAtt = ndims(att) > 1
    changeP = ndims(P) > 2
    changePtt = ndims(Ptt) > 2

    kalman_filter!(Y,c, Z, H, d, T, R, Q, a, att,
                   P, Ptt, start, last, presample, ws,
                   data_pattern; kalman_tol = kalman_tol, univariate = univariate)
    fill!(ws.r_1,0.0)
    fill!(ws.N_1,0.0)

    ny = size(Y, 1)
    for t = last: -1: start
        #inputs
        pattern = data_pattern[t]
        ndata = length(pattern)
        vc = changeC ? view(c, :, t) : view(c, :)
        #        ws.csmall .= view(vc, pattern)
        vZsmall = get_vZsmall(ws.Zsmall, ws.iZsmall, Z, pattern, ndata, ny, t)
        vH = changeH ? view(H, pattern, pattern, t) : view(H, pattern, pattern)
        hasmeasurementerror = !all(vH .== 0)
        vT = changeT ? view(T, :, :, t) : view(T, :, :)
        va = changeA ? view(a, :, t) : view(a, :)
        vatt = changeAtt ? view(att, :, t) : view(att, :)
        vP = changeP ? view(P, :, :, t) : view(P, :, :)
        vPtt = changePtt ? view(Ptt, :, :, t) : view(Ptt, :, :)
        vQ = changeQ ? view(Q, :, :, t) : view(Q, :, :)
        vR = changeR ? view(R, :, :, t) : view(R, :, :)
        vK = view(ws.K, 1:ndata, :, t)
        vKDK = view(ws.KDK, :, 1:ndata, 1) # amounts to K_t (4.22): here KDK = T*K'
        vcholF = view(ws.cholF, 1:ndata, 1:ndata, t)
        viF = view(ws.iF, 1:ndata, 1:ndata, t)
        viFv = view(ws.iFv, 1:ndata, t)
        viFZ = view(ws.iFZ, 1:ndata, :)
        # the filter stored inv(F) for this period (kalman_tol: indefinite_filter_step!)
        indefinite = kalman_tol !== nothing && ndata > 0 && isnan(vcholF[1])
        mul!(vKDK, vT, transpose(vK))

        # L_t = T - KDK_t*Z (DK 4.29)
        get_L!(ws.L, vT, vKDK, vZsmall)
        # r_{t-1} = Z_t'*iF_t*v_t + L_t'r_t (DK 4.44)
        update_r!(ws.r, vZsmall, viFv, ws.L, ws.r_1)
        if (length(alphah) > 0 ||
            hasmeasurementerror ||
            length(etah) > 0 ||
            length(Valpha) > 0)
            # N_{t-1} = Z_t'iF_t*Z_t + L_t'N_t*L_t (DK 4.44)
            indefinite ? mul!(viFZ, viF, selection_matrix(vZsmall, size(viFZ, 2))) : get_iFZ!(viFZ, vcholF, vZsmall)
            update_N!(ws.N, vZsmall, viFZ, ws.L, ws.N_1, ws.PTmp)
        end
        if hasmeasurementerror
            vepsilonh = view(epsilonh, pattern, t)
            # epsilon_t = H*(iF_t*v_t - KDK_t'*r_t) (DK 4.69)
            vtmp1 = view(ws.tmp_ny, 1:ndata)
            get_epsilonh!(vepsilonh, vH, viFv, vKDK, ws.r_1, vtmp1, ws.tmp_ns)
            if length(Vepsilon) > 0
                vVepsilon = view(Vepsilon, pattern, pattern, t)
                indefinite || get_iF!(viF, vcholF)
                # D_t = inv(F_t) + KDK_t'*N_t*KDK_t (DK 4.69)
                vD = view(ws.D, 1:ndata, 1:ndata)
                vtmp1 = view(ws.tmp_ny_ns, 1:ndata, :)
                get_D!(vD, viF, vKDK,  ws.N_1, vtmp1)
                # Vepsilon_t = H - H*D_t*H (DK 4.69)
                vtmp1 = view(ws.tmp_ny_ny, 1:ndata, 1:ndata)
                get_Vepsilon!(vVepsilon, vH, vD, vtmp1)
            end
        end
        if length(etah) > 0
            vetah = view(etah, :, t)
            # eta_t = Q*R'*r_t (DK 4.69)
            get_etah!(vetah, vQ, vR, ws.r_1, ws.tmp_np)
            if length(Veta) > 0
                vVeta = view(Veta, :, :, t)
                # Veta_t = Q - Q*R'*N_t*R*Q (DK 4.69)
                get_Veta!(vVeta, vQ, vR, ws.N_1, ws.RQ, ws.tmp_ns_np)
            end
        end

        if length(alphah) > 0
            valphah = view(alphah, :, t)
            # alphah_t = a_t + P_t*r_{t-1} (DK 4.44)
            get_alphah!(valphah, va, vP, ws.r)
        end

        if length(Valpha) > 0
            vValpha = view(Valpha, :, :, t)
            # Valpha_t = P_t - P_t*N_{t-1}*P_t (DK 4.44); ws.N holds N_{t-1} here, ws.N_1 holds
            # N_t (N_last = 0, so N_{last-1} = Z'iF*Z and Valpha_last is not P_last)
            get_Valpha!(vValpha, vP, ws.N, ws.PTmp)
        end

        copy!(ws.r_1, ws.r)
        copy!(ws.N_1, ws.N)
    end
end

struct DiffuseKalmanSmootherWs{T, U} <: KalmanWs{T, U}
    csmall::Vector{T}
    Zsmall::Matrix{T}
    # necessary for Z selecting vector with missing variables
    iZsmall::Vector{U}
    RQ::Matrix{T}
    QQ::Matrix{T}
    v::Matrix{T}
    F::Array{T}
    cholF::Array{T}
    Fstar::Array{T}
    cholH::Matrix{T}
    iF::Array{T}
    iFv::Array{T}
    a1::Vector{T}
    r::Vector{T}
    r_1::Vector{T}
    r1::Vector{T}
    r1_1::Vector{T}
    at_t::Matrix{T}
    K::Array{T}
    K0::Array{T}
    KDK::Array{T}
    KDK0::Array{T}
    L::Matrix{T}
    L1::Matrix{T}
    N::Matrix{T}
    N_1::Matrix{T}
    N1::Matrix{T}
    N1_1::Matrix{T}
    N2::Matrix{T}
    N2_1::Matrix{T}
    ZP::Matrix{T}
    ZPstar::Matrix{T}
    Kv::Matrix{T}
    iFZ::Matrix{T}
    PTmp::Matrix{T}
    oldP::Matrix{T}
    lik::Vector{T}
    KT::Matrix{T}
    D::Matrix{T}
    uK0::Vector{T}
    uK1::Vector{T}
    ystar::Vector{Union{AbstractFloat, Missing}}
    K0_Finf::Vector{T}
    Zstar::Matrix{T}
    Hstar::Matrix{T}
    PZi::Vector{T}
    tmp_np::Vector{T}
    tmp_ns::Vector{T}
    tmp_ny::Vector{T}
    tmp_ns_np::AbstractArray{T}
    tmp_ns_ns::AbstractArray{T}
    tmp_ny_ny::AbstractArray{T}
    tmp_ny_ns::AbstractArray{T}
    kalman_tol::T
    
    function DiffuseKalmanSmootherWs{T, U}(ny::U, ns::U, np::U, nobs::U) where {T <: AbstractFloat, U <: Integer}
        csmall = Vector{T}(undef, ny)
        Zsmall = Matrix{T}(undef, ny, ns)
        iZsmall = Vector{U}(undef, ny)
        RQ = Matrix{T}(undef, ns, np)
        QQ = Matrix{T}(undef, ns, ns)
        F = Array{T}(undef, ny, ny, nobs)
        cholF = Array{T}(undef, ny, ny, nobs)
        Fstar = Array{T}(undef, ny, ny, nobs)
        cholH = Matrix{T}(undef, ny, ny)
        iF = Array{T}(undef, ny, ny, nobs)
        a1 = Vector{T}(undef, ns)
        v = Matrix{T}(undef, ny, nobs)
        iFv = Array{T}(undef, ny, nobs)
        r = zeros(T, ns)
        r_1 = zeros(T, ns)
        r1 = zeros(T, ns)
        r1_1 = zeros(T, ns)
        at_t = zeros(T, ns, nobs)
        K = Array{T}(undef, ny, ns, nobs)
        K0 = Array{T}(undef, ny, ns, nobs)
        KDK = Array{T}(undef, ns, ny)
        KDK0 = Array{T}(undef, ns, ny)
        L = Matrix{T}(undef, ns, ns)
        L1 = Matrix{T}(undef, ns, ns)
        N = zeros(T, ns, ns)
        N_1 = zeros(T, ns, ns)
        N1 = zeros(T, ns, ns)
        N1_1 = zeros(T, ns, ns)
        N2 = zeros(T, ns, ns)
        N2_1 = zeros(T, ns, ns)
        Kv = Matrix{T}(undef, ns, nobs)
        PTmp = Matrix{T}(undef, ns, ns)
        oldP = Matrix{T}(undef, ns, ns)
        ZP = Matrix{T}(undef, ny, ns)
        ZPstar = Matrix{T}(undef, ny, ns)
        iFZ = Matrix{T}(undef, ny, ns)
        lik = Vector{T}(undef, nobs)
        KT = Matrix{T}(undef, ny, ns)
        D = Matrix{T}(undef, ny, ny)
        uK0 = Vector{T}(undef, ns)
        uK1 = Vector{T}(undef, ns)
        ystar = Vector{T}(undef, ny)
        K0_Finf = Vector{T}(undef, ns)
        Zstar = Matrix{T}(undef, ny, ns)
        Hstar = Matrix{T}(undef, ny, ny)
        PZi = Vector{T}(undef, ns)
        tmp_np = Vector{T}(undef, np)
        tmp_ns = Vector{T}(undef, ns)
        tmp_ny = Vector{T}(undef, ny)
        tmp_ns_np = Matrix{T}(undef, ns, np)
        tmp_ns_ns = Matrix{T}(undef, ns, ns)
        tmp_ny_ny = Matrix{T}(undef, ny, ny)
        tmp_ny_ns = Matrix{T}(undef, ny, ns)
        kalman_tol = 1e-12

        new(csmall, Zsmall, iZsmall, RQ, QQ, v, F, cholF, Fstar,
            cholH, iF, iFv, a1, r, r_1, r1, r1_1, at_t, K, K0,
            KDK, KDK0, L, L1, N, N_1, N1, N1_1, N2, N2_1, ZP,
            ZPstar, Kv, iFZ, PTmp, oldP, lik, KT, D, uK0, uK1,
            ystar, K0_Finf, Zstar, Hstar, PZi, tmp_np, tmp_ns,
            tmp_ny, tmp_ns_np, tmp_ns_ns, tmp_ny_ny, tmp_ny_ns, kalman_tol)
    end
end

DiffuseKalmanSmootherWs(ny, ns, np, nobs) = DiffuseKalmanSmootherWs{Float64, Int64}(ny, ns, np, nobs)

function diffuse_kalman_smoother_coda!(Y::AbstractArray{V},
                                       c::AbstractArray{U},
                                       Z::AbstractArray{W},
                                       H::AbstractArray{U},
                                       d::AbstractArray{U},
                                       T::AbstractArray{U},
                                       R::AbstractArray{U},
                                       Q::AbstractArray{U},
                                       a::AbstractArray{U},
                                       att::AbstractArray{U},
                                       Pinf::AbstractArray{U},
                                       Pinftt::AbstractArray{U},
                                       Pstar::AbstractArray{U},
                                       Pstartt::AbstractArray{U},
                                       alphah::AbstractArray{U},
                                       epsilonh::AbstractArray{U},
                                       etah::AbstractArray{U},
                                       Valpha::AbstractArray{U},
                                       Vepsilon::AbstractArray{U},
                                       Veta::AbstractArray{U},
                                       start::X,
                                       last::X,
                                       presample::X,
                                       ws::DiffuseKalmanSmootherWs,
                                       data_pattern::Vector{Vector{X}}) where {U <: AbstractFloat, V <: Union{AbstractFloat, Missing}, W <: Real, X <: Integer}
    changeC = ndims(c) > 1
    changeH = ndims(H) > 2
    changeD = ndims(d) > 1
    changeT = ndims(T) > 2
    changeR = ndims(R) > 2
    changeQ = ndims(Q) > 2
    changeA = ndims(a) > 1
    changeAtt = ndims(att) > 1
    changePinf = ndims(Pinf) > 2
    changePinftt = ndims(Pinftt) > 2
    changePstar = ndims(Pstar) > 2
    changePstartt = ndims(Pstartt) > 2

    # change in names to follow DK notation
    r0 = ws.r
    r0_1 = ws.r_1
    r1 = ws.r1
    r1_1 = ws.r1_1
    fill!(r1_1, 0.0)
    L0 = ws.L
    L1 = ws.L1
    N0 = ws.N
    N0_1 = ws.N_1
    N1 = ws.N1
    N1_1 = ws.N1_1
    N2 = ws.N2
    N2_1 = ws.N2_1
    fill!(N1_1, 0.0)
    fill!(N2_1, 0.0)

    ny = size(Y, 1)
    for t = last: -1: start
        #inputs
        pattern = data_pattern[t]
        ndata = length(pattern)
        vc = changeC ? view(c, :, t) : view(c, :)
        #        ws.csmall .= view(vc, pattern)
        vZsmall = get_vZsmall(ws.Zsmall, ws.iZsmall, Z, pattern, ndata, ny, t)
        vH = changeH ? view(H, pattern, pattern, t) : view(H, pattern, pattern)
        vT = changeT ? view(T, :, :, t) : view(T, :, :)
        va = changeA ? view(a, :, t) : view(a, :)
        vatt = changeAtt ? view(att, :, t) : view(att, :)
        vPinf = changePinf ? view(Pinf, :, :, t) : view(Pinf, :, :)
        vPinftt = changePinftt ? view(Pinftt, :, :, t) : view(Pinftt, :, :)
        vPstar = changePinf ? view(Pstar, :, :, t) : view(Pstar, :, :)
        vPstartt = changePstartt ? view(Pstartt, :, :, t) : view(Pstartt, :, :)
        vQ = changeQ ? view(Q, :, :, t) : view(Q, :, :)
        vR = changeR ? view(R, :, :, t) : view(R, :, :)
        vv = view(ws.v, 1:ndata ,t)
        vK = view(ws.K, 1:ndata, :, t)
        vK0 = view(ws.K0, 1:ndata, :, t)
        vKDK0 = view(ws.KDK0, :, 1:ndata) # amounts to K_t (5.12): here KDK0 = T*K0'
        vKDK = view(ws.KDK, :, 1:ndata) # amounts to K_t (5.12): here KDK = T*K'
        viF = view(ws.iF, 1:ndata, 1:ndata, t)
        vcholF = view(ws.cholF, 1:ndata, 1:ndata, t)
        viFv = view(ws.iFv, 1:ndata, t)

        if ndata > 0 && isnan(vcholF[1])
            # univariate step (Finf singular), ported from the diffuse part of the backward pass of
            # matlab/kalman/missing_DiffuseKalmanSmootherH3_Z.m (Dynare 7.2). On entry r0_1, r1_1,
            # N0_1, N1_1, N2_1 hold r_t, r1_t, N_t, ... in the notation of DK (2012), section 5.3
            # (the values after the observations of period t + 1 have been processed: r_{t+1,0} of
            # the univariate recursion, MATLAB's r0(:,t+1)), as the multivariate branch below and
            # kalman_smoother! leave them.
            vFinf =view(ws.F, 1:ndata, 1:ndata, t)
            vFstar =view(ws.Fstar, 1:ndata, 1:ndata, t)
            # the step uses the rows of Z (a selection vector: the matrix)
            vZsmall = selection_matrix(vZsmall, size(vT, 1))
            needN = (length(Valpha) > 0 || length(Vepsilon) > 0 || length(Veta) > 0)
            if length(etah) > 0
                vetah = view(etah, :, t)
                # eta_t = Q*R'*r_t, before the T' premultiplication (DK p. 135; MATLAB:
                # etahat(:,t+1) = QRt*r0(:,t+1))
                get_etah!(vetah, vQ, vR, r0_1, ws.tmp_np)
                if length(Veta) > 0
                    vVeta = view(Veta, :, :, t)
                    # Veta_t = Q - Q*R'*N0_t*R*Q        (DK p. 135)
                    get_Veta!(vVeta, vQ, vR, N0_1, ws.RQ, ws.tmp_ns_np)
                end
            end
            # r_{t,p_t} = T'*r_t, N_{t,p_t} = T'*N_t*T (KD (2000), below eq. (25))
            copy!(ws.tmp_ns, r0_1)
            mul!(r0_1, transpose(vT), ws.tmp_ns)
            copy!(ws.tmp_ns, r1_1)
            mul!(r1_1, transpose(vT), ws.tmp_ns)
            # an observation with Finf = Fstar = 0 leaves r unchanged
            copy!(r0, r0_1)
            copy!(r1, r1_1)
            if needN
                mul!(ws.PTmp, transpose(vT), N0_1)
                mul!(N0, ws.PTmp, vT)
                mul!(ws.PTmp, transpose(vT), N1_1)
                mul!(N1, ws.PTmp, vT)
                mul!(ws.PTmp, transpose(vT), N2_1)
                mul!(N2, ws.PTmp, vT)
                univariate_diffuse_smoother_step!(vT, vFinf, vFstar,
                                                  vK0, vK,
                                                  L0, L1, N0, N1, N2,
                                                  r0, r1, r0_1, r1_1, vv, vZsmall, vPinf, vPstar,
                                                  UNIVARIATE_DIFFUSE_TOL, ws)
            else
                univariate_diffuse_smoother_step!(vT, vFinf, vFstar,
                                                  vK0, vK,
                                                  L0, L1, r0, r1, r0_1, r1_1, vv,
                                                  vZsmall, UNIVARIATE_DIFFUSE_TOL,
                                                  ws)
            end
            # r0, r1, N0, N1, N2 now hold r_{t,0} = r_{t-1}, ... 
            if length(alphah) > 0
                valphah = view(alphah, :, t)
                # alphah_t = a_t + Pstar_t*r0_{t-1} + Pinf_t*r1_{t-1}     (DK 5.24)
                get_alphah!(valphah, va, vPstar, vPinf, r0, r1)
                if length(epsilonh) > 0
                    # MATLAB (missing_DiffuseKalmanSmootherH3_Z.m): epsilonhat = Y - Z*alphahat
                    vepsilonh = view(epsilonh, pattern, t)
                    for (k, j) in enumerate(pattern)
                        vepsilonh[k] = Y[j, t] - vc[j] - dot(view(vZsmall, k, :), valphah)
                    end
                end
            end

            if length(Valpha) > 0
                vValpha = view(Valpha, :, :, t)
                # Valpha_t = Pstar_t - Pstar_t*N0_{t-1}*Pstar_t
                #            -(Pinf_t*N1_{t-1}*Pstar_t)'
                #            -Pinf_t*N1_{t-1}*Pstar_t
                #            -Pinf_t*N2_{t-1}*Pinf_t                       (DK 5.30)
                get_Valpha!(vValpha, vPstar, vPinf,
                            N0, N1, N2, ws.PTmp)
            end
            copy!(r0_1, r0)
            copy!(r1_1, r1)
            if needN
                copy!(N0_1, N0)
                copy!(N1_1, N1)
                copy!(N2_1, N2)
            end
        elseif all(iszero, vK0)
            # Finf = 0: no observed variable of the period depends on the diffuse states (or nothing is
            # observed). The filter (get_updated_Finfnull2!) stored the Cholesky factor of Fstar,
            # K = inv(Fstar)*Z*Pstar and inv(Fstar)*v. DK (2003), eq. (14):
            #   r0_{t-1} = Z'*inv(Fstar)*v + L'*r0_t,  r1_{t-1} = T'*r1_t,  L = T - T*K'*Z
            #   N0_{t-1} = Z'*inv(Fstar)*Z + L'*N0_t*L,  N1_{t-1} = T'*N1_t*L,  N2_{t-1} = T'*N2_t*T
            # (missing_DiffuseKalmanSmootherH1_Z.m of Dynare 7.2 has -L'*r0_t and T'*N2_t*T')
            mul!(vKDK, vT, transpose(vK))
            get_L!(L0, vT, vKDK, vZsmall)
            update_r!(r0, vZsmall, viFv, L0, r0_1)
            mul!(r1, transpose(vT), r1_1)
            if (length(Valpha) > 0 ||
                length(Vepsilon) > 0 ||
                length(Veta) > 0)
                viFZ = view(ws.iFZ, 1:ndata, :)
                get_iFZ!(viFZ, vcholF, vZsmall)
                update_N!(N0, vZsmall, viFZ, L0, N0_1, ws.PTmp)
                mul!(ws.PTmp, transpose(vT), N1_1)
                mul!(N1, ws.PTmp, L0)
                mul!(ws.PTmp, transpose(vT), N2_1)
                mul!(N2, ws.PTmp, vT)
            end
            if length(epsilonh) > 0 && ndata > 0
                vepsilonh = view(epsilonh, pattern, t)
                # epsilon_t = H*(inv(Fstar)*v - KDK'*r0_t)
                get_epsilonh!(vepsilonh, vH, viFv, vKDK, r0_1, view(ws.tmp_ny, 1:ndata), ws.tmp_ns)
                if length(Vepsilon) > 0
                    vVepsilon = view(Vepsilon, pattern, pattern, t)
                    # D_t = inv(Fstar) + KDK'*N0_t*KDK
                    get_iF!(viF, vcholF)
                    vD = view(ws.D, 1:ndata, 1:ndata)
                    get_D!(vD, viF, vKDK, N0_1, view(ws.tmp_ny_ns, 1:ndata, :))
                    # Vepsilon_t = H - H*D_t*H
                    get_Vepsilon!(vVepsilon, vH, vD, view(ws.tmp_ny_ny, 1:ndata, 1:ndata))
                end
            end
            if length(etah) > 0
                # eta_t = Q*R'*r0_t
                get_etah!(view(etah, :, t), vQ, vR, r0_1, ws.tmp_np)
                if length(Veta) > 0
                    # Veta_t = Q - Q*R'*N0_t*R*Q
                    get_Veta!(view(Veta, :, :, t), vQ, vR, N0_1, ws.RQ, ws.tmp_ns_np)
                end
            end
            if length(alphah) > 0
                # alphah_t = a_t + Pstar_t*r0_{t-1} + Pinf_t*r1_{t-1}     (DK 5.24)
                get_alphah!(view(alphah, :, t), va, vPstar, vPinf, r0, r1)
            end
            if length(Valpha) > 0
                # (DK 5.30)
                get_Valpha!(view(Valpha, :, :, t), vPstar, vPinf, N0, N1, N2, ws.PTmp)
            end
            copy!(r1_1, r1)
            copy!(r0_1, r0)
            copy!(N0_1, N0)
            copy!(N1_1, N1)
            copy!(N2_1, N2)
        else
            if isnan(vcholF[1])
                @views viFv .= qr(ws.F[:,:,t], Val(true))\vv
            else
                # iFv = Finf \ v
                get_iFv!(viFv, vcholF, vv)
            end 
            mul!(vKDK0, vT, transpose(vK0))
            mul!(vKDK, vT, transpose(vK))
            # L0_t = T - KDK0*Z (DK 5.12)
            get_L!(L0, vT, vKDK0, vZsmall)
            # L1_t = - KDK*Z (DK 5.12)
            get_L1!(L1, vKDK, vZsmall)
            # r1_{t-1} = Z_t'*iFinf_t*v_t + L0_t'r1_t + L1_t'*r0_t  (DK 5.21)
            update_r!(r1, vZsmall, viFv, L0, r1_1, L1, r0_1)
            # r0_{t-1} = L0_t'r0_t (DK 5.21)
            mul!(r0, transpose(L0), r0_1)
            if (length(Valpha) > 0 ||
                length(Vepsilon) > 0 ||
                length(Veta) > 0)
                # N0_{t-1} = L0_t'N0_t*L0_t (DK 5.29)
                update_N0!(N0, L0, N0_1, ws.PTmp)
                # Finf = inv(Finf)
                # N1_{t-1} = Z'*Finf*Z + L0'*N1_t*L0 + L1'*N0_t*L0
                viFZ = view(ws.iFZ, 1:ndata, :)
                get_iFZ!(viFZ, vcholF, vZsmall)
                update_N1!(N1, vZsmall, viFZ, L0, N1_1, L1, N0_1, ws.PTmp)
                # Fstar = -inv(Finf)*Fstar*inv(Finv)
                # N2_{t-1} = Z'*Fstar*Z + L0'*N2_t*L0 + L0'*N1_t*L1
                #            + L1'*N1_t*L0 + L1'*N0_t*L1
                vTmp = view(ws.tmp_ny_ns, 1:ndata, :) 
                vFstar =view(ws.Fstar, 1:ndata, 1:ndata, t)
                update_N2!(N2, viFZ, vFstar, L0, N2_1, N1_1,
                           L1, N0_1, vTmp, ws.PTmp)
            end

            if length(epsilonh) > 0
                # the rows of the observed variables (all of them: a range, for BLAS)
                rows = ndata == ny ? (1:ndata) : pattern
                vepsilonh = view(epsilonh, rows, t)
                # epsilon_t = -H_t*KDK0*r0_t         (DK p. 135)
                @views get_epsilonh!(vepsilonh, vH, vKDK0, r0_1, ws.tmp_ny[1:ndata])
                if length(Vepsilon) > 0
                    vVepsilon = view(Vepsilon, rows, rows, t)
                    vTmp = view(ws.tmp_ny_ns, 1:ndata, :)
                    vD = view(ws.D, 1:ndata, 1:ndata) 
                    # D_t = KDK0_t'*N0_t*KDK0_t    (DK p. 135)
                    @views get_D!(vD, vKDK0, N0_1, vTmp)
                    # Vepsilon_t = H - H*D_t*H         (DK p. 135)
                    vTmp = view(ws.tmp_ny_ny, 1:ndata, 1:ndata)
                    get_Vepsilon!(vVepsilon, vH, vD, vTmp)
                end
            end
            if length(etah) > 0
                vetah = view(etah, :, t)
                # eta_t = Q*R'*r0_t                    (DK p. 135)
                get_etah!(vetah, vQ, vR, r0_1, ws.tmp_np)
                if length(Veta) > 0
                    vVeta = view(Veta, :, :, t)
                    # Veta_t = Q - Q*R'*N0_t*R*Q        (DK p. 135)
                    get_Veta!(vVeta, vQ, vR, N0_1, ws.RQ, ws.tmp_ns_np)
                end
            end

            if length(alphah) > 0
                valphah = view(alphah, :, t)
                # alphah_t = a_t + Pstar_t*r0_{t-1} + Pinf_t*r1_{t-1}     (DK 5.24)
                get_alphah!(valphah, va, vPstar, vPinf, r0, r1)
            end

            if length(Valpha) > 0
                vValpha = view(Valpha, :, :, t)
                # Valpha_t = Pstar_t - Pstar_t*N0_{t-1}*Pstar_t
                #            -(Pinf_t*N1_{t-1}*Pstar_t)'
                #            -Pinf_t*N1_{t-1}*Pstar_t
                #            -Pinf_t*N2_{t-1}*Pinf_t                       (DK 5.30)
                get_Valpha!(vValpha, vPstar, vPinf,
                            N0, N1, N2, ws.PTmp)
            end
            copy!(r1_1, r1)
            copy!(r0_1, r0)
            copy!(N0_1, N0)
            copy!(N1_1, N1)
            copy!(N2_1, N2)
        end
    end
end

# kalman_tol: a period whose forecast error variance is not positive definite as in MATLAB Dynare's smoother
# (kalman_filter!); the exception UnivariateSmootherRequired where only univariate_kalman_smoother gives
# MATLAB's results
function diffuse_kalman_smoother!(Y::AbstractArray{X},
                                  c::AbstractArray{U},
                                  Z::AbstractArray{W},
                                  H::AbstractArray{U},
                                  d::AbstractArray{U},
                                  T::AbstractArray{U},
                                  R::AbstractArray{U},
                                  Q::AbstractArray{U},
                                  a::AbstractArray{U},
                                  att::AbstractArray{U},
                                  Pinf::AbstractArray{U},
                                  Pinftt::AbstractArray{U},
                                  Pstar::AbstractArray{U},
                                  Pstartt::AbstractArray{U},
                                  alphah::AbstractArray{U},
                                  epsilonh::AbstractArray{U},
                                  etah::AbstractArray{U},
                                  Valphah::AbstractArray{U},
                                  Vepsilonh::AbstractArray{U},
                                  Vetah::AbstractArray{U},
                                  start::V,
                                  last::V,
                                  presample::V,
                                  tol::U,
                                  ws::KalmanWs,
                                  data_pattern::Vector{Vector{V}};
                                  kalman_tol::Union{Nothing, Real} = nothing,
                                  univariate::Bool = false) where {U <: AbstractFloat, V <: Integer, W <: Real, X <: Union{AbstractFloat, Missing}}
    ny = size(Y,1)
    nobs = last - start + 1
    # MATLAB runs the univariate smoother on the whole sample if a diffuse period needs it
    univariate_periods = Ref(univariate)
    t = diffuse_kalman_filter_init!(Y, c, Z, H, d, T, R, Q, a, att,
                                    Pinf, Pinftt, Pstar, Pstartt,
                                    start, last, presample, tol, ws,
                                    data_pattern; kalman_tol = kalman_tol, univariate = univariate_periods)
    if t < last
        kalman_smoother!(Y, c, Z, H, d, T, R, Q, a, att, Pstar, Pstartt,
                         alphah, epsilonh, etah, Valphah, Vepsilonh,
                         Vetah, t + 1, last, presample, ws, data_pattern;
                         kalman_tol = kalman_tol, univariate = univariate_periods[])
    else
        # every period is diffuse
        fill!(ws.r_1, 0.0)
        fill!(ws.N_1, 0.0)
    end
    diffuse_kalman_smoother_coda!(Y, c, Z, H, d, T, R, Q, a, att,
                                  Pinf, Pinftt, Pstar, Pstartt,
                                  alphah, epsilonh, etah, Valphah,
                                  Vepsilonh, Vetah, start, t,
                                  presample, ws, data_pattern)
    vlik = view(ws.lik, start + presample:last)
    return -0.5*sum(vlik)
end

function diffuse_kalman_smoother!(Y::AbstractArray{X},
                                  c::AbstractArray{U},
                                  Z::AbstractArray{W},
                                  H::AbstractArray{U},
                                  d::AbstractArray{U},
                                  T::AbstractArray{U},
                                  R::AbstractArray{U},
                                  Q::AbstractArray{U},
                                  a::AbstractArray{U},
                                  att::AbstractArray{U},
                                  Pinf::AbstractArray{U},
                                  Pinftt::AbstractArray{U},
                                  Pstar::AbstractArray{U},
                                  Pstartt::AbstractArray{U},
                                  alphah::AbstractArray{U},
                                  epsilonh::AbstractArray{U},
                                  etah::AbstractArray{U},
                                  Valphah::AbstractArray{U},
                                  Vepsilonh::AbstractArray{U},
                                  Vetah::AbstractArray{U},
                                  start::V,
                                  last::V,
                                  presample::V,
                                  tol::U,
                                  ws::KalmanWs) where {U <: AbstractFloat,
                                                       V <: Integer,
                                                       W <: Real,
                                                       X <: Union{AbstractFloat, Missing}}

    m, n = size(Y)
    full_data_pattern = [collect(1:m) for i = 1:n]
    lik = diffuse_kalman_smoother!(Y, c, Z, H, d, T, R, Q, a, att,
                                   Pinf, Pinftt, Pstar, Pstartt,
                                   alphah, epsilonh, etah, Valphah,
                                   Vepsilonh, Vetah, start, last,
                                   presample, tol, ws,
                                   full_data_pattern)
    return lik
end
