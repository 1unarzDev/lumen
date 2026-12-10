"""GEN-SENSORS: named sensor profiles selectable per cell (`sensor_profile` key) as domain overrides."""
from .profiles import PROFILES, apply_profile, profile_overrides, profile_env_kw, profile_table

__all__ = ["PROFILES", "apply_profile", "profile_overrides", "profile_env_kw", "profile_table"]
