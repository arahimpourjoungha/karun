r"""Simulated dense-sampling studies with planted, returned ground truth.

Every method in precisionwear is validated by recovering what this simulator
planted. :func:`simulate_study` returns a :class:`SimulatedStudy` with an
ordinary :class:`~precisionwear.Study` (``.study``), a :class:`GroundTruth`
holding every generating parameter (``.truth``), the trial-level behaviour
(``.trials``) and ``.write_raw(folder)`` for device-format files.

The generative model
--------------------
Subjects ``i`` belong to groups ``g(i)``; sessions ``s = 1..S`` fall on
irregularly spaced study days ``d(i,s)``. Treated subjects switch at session
``k_i`` (common to all in the synchronous design, spread over a range in the
staggered one); treatment is on from the day after the last baseline session.

**Latent daily states** (mood, stress, energy, sleep need; ``K`` of them)::

    x_it = mu_i + shift * sd_i * T_it + e_it,      e_it = A_i e_i,t-1 + eta_it,   eta_it ~ N(0, Q)
    mu_i ~ N(m_g(i) * tau, tau^2 I)                                     (trait levels)
    A_i = diag(a + N(0, sd_a^2)) + C + N(0, sd_C^2) on C's non-zeros   (person-specific VAR(1))
    Sigma_i = A_i Sigma_i A_i' + Q,   sd_i = sqrt(diag Sigma_i)         (stationary within-person covariance)
    z_it = (x_it - mu_i) / sd_i,      u_i = mu_i / tau

``z`` is the within-person standardised state (unit variance at baseline)
and ``u`` the trait in between-person SD units; every coupling below is per
unit of ``z`` (within) or ``u`` (between).

**Wristband** (minute ``m`` of day ``t``)::

    HR = hr_i + b_i z_stress,t + amp cos(2 pi (h - 16) / 24) + c * smooth(steps) - drop * asleep + AR(1)
    steps: walking bouts at rate r exp(b_E z_energy,t) per waking hour, zero in bed and off the wrist
    sleep_min(night ending t) = s_i + b_N z_sleep_need,t-1 + b_S z_stress,t-1 + noise      (lag 1)
    log RMSSD = l_i + b_R z_stress,t-1 + noise

with daily non-wear gaps (no HR, zero steps) and occasional whole days off.

**EMA** item ``j`` loading on state ``k(j)`` at prompt ``p`` on day ``t``::

    y*_ijp = c_j + lambda_j z_ik,t + lambda_j^B u_ik + sqrt(1 - lambda_j^2) eps,   eps ~ N(0, 1)
    y_ijp  = 1 + #(cut points of item j below y*)                       (1..5 or 1..7)

so ``lambda_j`` is the within-person correlation of the latent response with
the state (negative for reverse-keyed items); the observed ordinal item is
slightly attenuated by the coarsening. A prompt is answered with probability
``logistic(logit(compliance) + mnar * z_mnar_state,t)``.

**Brain maps**, element ``e`` (channel, or channel pair for connectivity) of
family ``(modality, task, measure)``::

    y_ise = c_e + p_i + pc_ie + ps_is + w_e lambda_i' z_i,d(i,s)-lag
            + gamma_i weeks_is + delta_i 1[s >= kappa_i]
            + theta_i h(s - k_i) r_e + eps_ise
    p_i  = N(0, v_p) + beta' u_i + group shift,   pc_ie ~ N(0, v_pc),   ps_is ~ N(0, v_ps),
    c_e  ~ mean + N(0, v_c),   eps ~ N(0, v_e),   w_e ~ N(1, sd_w^2),   r_e = 1 on responsive elements

``h`` is 0 before the switch plus ``delay`` sessions, then ramps linearly to
1 over ``ramp + 1`` sessions. Growth ``gamma`` and the change point
``(kappa, delta)`` act on every element; treatment ``theta`` only on
responsive ones, for responders. The G-theory components of
``y = mu + p + ps + c + pc + e`` then are, for the stationary part,
with ``q = lambda' Rbar lambda + sd_lambda^2 * #coupled states``::

    person         = v_p + beta'beta
    person_session = v_ps + q
    channel        = v_c
    person_channel = v_pc
    error          = v_e + q sd_w^2

and ``Rc = ps / (ps + e/k)``, ``R1F = (p + pc/k) / (p + pc/k + e/k)``.
``MapTruth.variance`` reports these and the exact decomposition of the
noise-free maps actually generated (every effect included);
``MapTruth.reliability`` both coefficients at ``k = 1`` and ``k = n_elements``.

**Behaviour** (per task condition ``c``): trials are first-passage times of a
Wiener process with ``s = 0.1``, start ``a/2`` and::

    v_isc = v_i + offset_c + b' z_i,d(i,s) + practice weeks_is + delta_v T_is + N(0, sd^2)
    a_is  = a_i + N(0, sd_a^2),   Ter_is = Ter_i + N(0, sd_T^2)

so EZ-diffusion has known targets per session (``GroundTruth.behaviour``).

Maps and the session features derived from them are named as the fNIRS and
EEG pipelines name what they compute from recordings (``hbo_beta/task``,
``hbo_beta/task/dlPFC``, ``alpha_log_abs``, ``alpha_abs``; see
:mod:`precisionwear.conventions`), so an analysis written against a simulated
study runs unchanged on the same study rebuilt from ``write_raw`` files.

Channel-level resting-state fNIRS (scalp physiology with a person-specific
spatial fingerprint, AR noise, motion, planted zero-lag and lagged
connections) is generated separately by :func:`resting_state` and
:func:`rest_cohort` (:mod:`precisionwear.simulate.fnirs_rest`).

Presets: :func:`null_study` (no effects; false-positive calibration),
:func:`demo_study` (every effect), :func:`confounded_study` versus
:func:`staggered_study` (treatment and time confounded or separable).
"""
from .config import (BehaviourConfig, BrainConfig, DesignConfig, EMAConfig, EMAItem, MapEffects, StateConfig,
                     StudyConfig, WristbandConfig)
from .fnirs_rest import RestTruth, physiology_weights, rest_cohort, resting_state
from .maps import MapTruth, fnirs_channels, to_matrix
from .presets import (confounded_config, confounded_study, demo_config, demo_study, null_config, null_study,
                      staggered_config, staggered_study)
from .states import Dynamics
from .study import SimulatedStudy, simulate_study
from .truth import GroundTruth

__all__ = [
    "BehaviourConfig", "BrainConfig", "DesignConfig", "Dynamics", "EMAConfig", "EMAItem", "GroundTruth",
    "MapEffects", "MapTruth", "RestTruth", "SimulatedStudy", "StateConfig", "StudyConfig", "WristbandConfig",
    "confounded_config", "confounded_study", "demo_config", "demo_study", "fnirs_channels", "null_config",
    "null_study", "physiology_weights", "rest_cohort", "resting_state", "simulate_study", "staggered_config", "staggered_study", "to_matrix",
]
