"""Optional second CPU worker; per-run locks prevent duplicate writes with run_suite."""
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for weight, rank, tag in [('0', '5', 'no_cl'), ('0.05', '5', 'cl005'), ('0.2', '1', 'rank1'), ('0.2', '10', 'rank10')]:
    subprocess.run([sys.executable, str(ROOT / 'scripts/run_experiments.py'), '--model', 'LightGCL',
                    '--cl_weight', weight, '--rank', rank, '--tag', tag], cwd=ROOT, check=True)
