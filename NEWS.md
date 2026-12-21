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
