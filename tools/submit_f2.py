"""Submit GATE-F2 Mitsuba jobs: adds mitsuba deps and forces the scalar_rgb variant (box libLLVM breaks llvm_ad_*; incident 187)."""
import sys
import lumen.cluster.submit as S
S.DEPS = S.DEPS + ["mitsuba==3.9.1", "drjit==1.5.0"]
import os
_rl = S.run_line
_v = os.environ.get("LUMEN_F2_VARIANT_REMOTE")  # e.g. scalar_rgb; unset = runner default (llvm_ad; boxes have libLLVM 20 since crane-program 6b13f4d)
def run_line(*a, **k):
    return (f"export LUMEN_F2_VARIANT={_v}; " if _v else "") + _rl(*a, **k)
S.run_line = run_line
sys.exit(S.main())
