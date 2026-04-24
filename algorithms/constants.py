# --- ORKM (frozen baseline) -------------------------------------------------
# ORKM is frozen as a no-relaxation explicit-octonion row-action method. This
# policy applies to ORKM only; other algorithms may keep relaxation, weights,
# or other algorithm-specific knobs (e.g. CRKM/CWRKM/OWKM).

DEFAULT_POWER_ITERS: int = 1
# Implementation-level numerical safeguards (not optimization hyperparameters).
DEFAULT_PHASE_EPS: float = 1e-18
DEFAULT_BETA_EPS: float = 1e-18

# ORKM_omega is a diagnostic fixed-step variant used only for probing the effect
# of restoring a constant over-relaxation factor inside the current ORKM framework.
# It is NOT the frozen ORKM baseline used in theory and main experiments.
DEFAULT_ORKM_OMEGA_PROBE: float = 1.5
DEFAULT_ORKM_OMEGA: float = 1.0  # 0.65

# --- OWRKM (weighted randomized Kaczmarz; extends ORKM) --------------------
# eta = 0 recovers ORKM step scale. eta > 1 is allowed (w may exceed 2).
DEFAULT_OWRKM_ETA: float = 2.5
DEFAULT_OWRKM_OMEGA: float = 1.0  # 0.75
# Denominator guard in normalized amplitude mismatch; numerical stability only.
DEFAULT_OWRKM_WEIGHT_EPS: float = 1e-18

# --- ORRKM (confidence-gated step scale on ORKM geometry) -------------------
DEFAULT_ORRKM_OMEGA0: float = 1.0  # 1.2
DEFAULT_ORRKM_ETA_CONF: float = 2.0
DEFAULT_ORRKM_CONF_BETA: float = 3.0
DEFAULT_ORRKM_WEIGHT_EPS_CONF: float = 1e-12
DEFAULT_ORRKM_S_MAX: float = 2.2

# --- Other algorithms (not subject to the ORKM freeze) --------------------
DEFAULT_OWKM_ETA: float = 1.0
DEFAULT_OWKM_WEIGHT_EPS: float = 1e-18
# CRKM default with beta_l = ||G_l||_F^2 / 8:
# omega=1/8 restores the legacy effective step scale (close to pre-/8 behavior).
DEFAULT_CRKM_OMEGA: float = 1.0
# CWRKM-v2: row sampling ``p_l ∝ beta_l^alpha`` with ``beta_l=||G_l||_F^2``; ``alpha=0`` uniform, ``alpha=1`` legacy weighted.
DEFAULT_ALPHA_SCALE: float = 0.018
DEFAULT_MU_MAX: float = 0.005

OMEGA_PROBE: float = 1.5

T_UNI: int = 80
