import os
from pathlib import Path

if os.environ.get("BI_FLOOR") not in ("0.0005", "0.002", "0.005"):
    raise SystemExit("Set BI_FLOOR to an experimental correction floor")
src = Path("bin/shift/clean.inc").read_text()
src = src.replace(
    "if (!any_need) { converged",
    """fprintf(stderr,"TRACE %d %d %.8g\\n",restarts,matvecs,max_rel);
        if (!any_need) { converged""",
)
if src.count("? 5e-4 : 3e-6") != 1 or src.count("TRACE %d") != 1:
    raise ValueError("unexpected template")
src = src.replace("? 5e-4 : 3e-6", f"? {os.environ['BI_FLOOR']} : 3e-6")
Path("bin/probe").mkdir(exist_ok=True)
Path("bin/probe/clean.inc").write_text(src)
