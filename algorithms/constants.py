# Common numerical defaults.
DEFAULT_POWER_ITERS: int = 1
DEFAULT_PHASE_EPS: float = 1e-18
DEFAULT_BETA_EPS: float = 1e-18

# ORKM defaults.
DEFAULT_ORKM_OMEGA: float = 1.0
DEFAULT_ORKM_OMEGA_PROBE: float = 1.5

# ORRKM defaults.
DEFAULT_ORRKM_OMEGA0: float = 1.0
DEFAULT_ORRKM_ETA_CONF: float = 2.0
DEFAULT_ORRKM_CONF_BETA: float = 3.0
DEFAULT_ORRKM_WEIGHT_EPS_CONF: float = 1e-12
DEFAULT_ORRKM_S_MAX: float = 2.2

# CWF / related defaults.
DEFAULT_ALPHA_SCALE: float = 0.018
DEFAULT_MU_MAX: float = 0.005

# Legacy alias still referenced by scripts.
OMEGA_PROBE: float = DEFAULT_ORKM_OMEGA_PROBE

# Unified default iteration budget used by multiple drivers.
T_UNI: int = 80
