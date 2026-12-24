0.1.12-DEV
==========
- fix the diffuse smoother in the diffuse periods where no nonstationary variable is observed (Finf = 0):
  diffuse_kalman_smoother_coda! put Z'*inv(Fstar)*v in r1 instead of r0 (DK (2003), eq. (14)), so the smoothed
  observed variables were not the data; the variances and the smoothed measurement errors of these periods too. A
  diffuse period without observations is a prediction step (it raised a BoundsError).
- diffuse_kalman_filter_init! ends the diffuse phase when no observed variable depends on what is left of Pinf, as MATLAB
  Dynare (rank(Z*Pinf*Z') = 0), and returns the last period if the phase doesn't end; diffuse_kalman_smoother! and
  diffuse_kalman_filter! then run (they raised an error).
- diffuse smoother, all diffuse periods: the variances of the smoothed states used N1 for its transpose (get_Valpha!,
  update_N2!); the variances of the smoothed measurement errors used K1 for K0 (DK (2012), p. 135); smoothed measurement
  errors in the rows of the observed variables (with missing observations they went to the first rows).
- with kalman_tol, a badly conditioned Fstar where Finf = 0 raises UnivariateSmootherRequired (MATLAB's code 421).
- the smoothers as MATLAB Dynare 7.2 runs them where the forecast error variance F of a period is not positive
  definite (src/dynare_smoother.jl): kalman_filter!, kalman_smoother! and diffuse_kalman_smoother! have the keyword
  kalman_tol. With it, a period whose Cholesky decomposition fails is tested as in
  missing_DiffuseKalmanSmootherH1_Z.m: exception SingularForecastVariance where MATLAB stops, otherwise inv(F) whatever
  its signs, forward and backward; exception UnivariateSmootherRequired where MATLAB runs the univariate smoother. New
  univariate_kalman_smoother (missing_DiffuseKalmanSmootherH3_Z.m, without OccBin). Without kalman_tol, and
  for a positive definite F, nothing changes, except that a negative Fstar in a univariate diffuse step raises
  UnivariateSmootherRequired instead of a DomainError.
- kalman_filter_d_likelihood: keyword complex_likelihood, the flag of a diffuse period after the presample whose
  Fstar has a negative determinant (a DomainError without it).
- kalman_likelihood(...; kalman_tol), both methods: past MATLAB's test of F (badly_conditioned_F),
  every period gets the multivariate step, as kalman_filter.m and missing_observations_kalman_filter.m
  do (with rcond(F) < kalman_tol MATLAB inverts F rescaled by its diagonal; the Cholesky factor gives
  the same step up to rounding). Until now a period whose Cholesky factor had a squared diagonal ratio
  below 1e-12 (1e-10 with missing observations) took a univariate step instead: no gain, so with
  riccati_tol the switch to the steady-state filter never came where F is badly scaled. The
  univariate step stays for a failed factorization, and without kalman_tol nothing changes.

0.1.10-DEV
==========
- kalman_likelihood(...; kalman_tol): the exact (LU) conditioning test runs only where a rigorous
  certificate from the Cholesky factor (comparison-matrix bounds on the inverse) does not prove
  rcond(F) >= kalman_tol; replaces the dpocon estimate. Same decisions and results; the check costs
  a few percent of the filter instead of 15 to 45%.

0.1.9-DEV
=========
- likelihood filters as MATLAB Dynare 7.2 runs them (src/dynare_likelihood.jl):
  kalman_likelihood(...; kalman_tol) stops at a badly conditioned forecast error variance
  (kalman_filter.m's test) and returns -Inf, and steps over periods without observations; new
  univariate_kalman_likelihood (univariate_kalman_filter.m), kalman_filter_d_likelihood
  (kalman_filter_d.m, missing_observations_kalman_filter_d.m) and
  univariate_kalman_filter_d_likelihood (univariate_kalman_filter_d.m). Without kalman_tol,
  kalman_likelihood is unchanged.

0.1.7-DEV
=========
- fix the smoothed state variance of kalman_smoother! (Valpha): P_t - P_t*N_{t-1}*P_t in every
  period (it used N_t, and the last period returned P_t)
- fix the univariate step of the diffuse Kalman smoother (Finf singular): smoothed shocks of the
  diffuse periods computed from r_t (they used r_{t-1}), the step without the N matrices (it raised
  a DimensionMismatch and processed the observations in the wrong order), N2 and N0 of the step with
  the N matrices, the innovations of the univariate diffuse filter stored in column t (they went to
  column 1), the measurement-error variance of each observation, the same thresholds on Finf and
  Fstar in the filter and the smoother; smoothed measurement errors of the univariate diffuse
  periods as y_t - Z*alphah_t (missing_DiffuseKalmanSmootherH3_Z.m, Dynare 7.2)

0.1.6
=====
- fix filter when F is singular

0.1.5
=====
- add error for stochastic singularity

0.1.4
=====
- fixing univariate diffuse smoother

0.1.3
=====
- fixing bugs in diffuse filter

0.1.2
=====
- fix diffuse filter when Finf == 0

0.1.1
=====
- fix diffuse smoother

0.1.0
====
- initial version
