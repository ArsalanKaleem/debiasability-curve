#!/usr/bin/env bash
# Build exp23_bundle.zip for the Kaggle Qwen run: code, configs, prepared data splits.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f exp23_bundle.zip
.venv/Scripts/python.exe - <<'EOF'
import zipfile, pathlib
root = pathlib.Path(".")
pats = ("src/p12/*.py", "experiments/*.py", "scripts/*.py", "configs/*.yaml", "kaggle/*",
        "data/biasbios/raw.parquet", "data/biasbios/rho_*/*.parquet",
        "data/civil/raw.parquet", "data/civil/rho_*/*.parquet", "saes/saebench/*.json",
        "requirements.txt")
keep = sorted({p for pat in pats for p in root.glob(pat) if p.is_file()})
with zipfile.ZipFile("exp23_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in keep:
        z.write(f, str(f).replace("\\", "/"))
print(len(keep), "files")
EOF
ls -la exp23_bundle.zip
