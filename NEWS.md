0.1.7-DEV
=========
- fix the smoothed state variance of kalman_smoother! (Valpha): P_t - P_t*N_{t-1}*P_t in every
  period (it used N_t, and the last period returned P_t)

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
