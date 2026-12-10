"""Run tier. Enables JAX's persistent compilation cache (episodes take minutes to compile with full physics)."""
import os as _os

import jax as _jax

_jax.config.update("jax_compilation_cache_dir", _os.environ.get(
    "LUMEN_JAX_CACHE", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
                                     ".tmp", "jaxcache")))
_jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)
