# Kaggle notebook: missing pieces of the CivilComments run plus Qwen Bias in Bios inputs.
# Copies the bundle, runs kaggle/run_missing.sh, then keeps only the results zip and log.
import glob, os, subprocess

hits = glob.glob("/kaggle/input/**/kaggle/run_missing.sh", recursive=True)
assert hits, "bundle not found: add the debiasability-civil-bundle dataset"
src = os.path.dirname(os.path.dirname(hits[0]))
print("bundle:", src, flush=True)

def sh(cmd, check=False):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)

sh("pip install -q pyyaml scikit-learn scipy pandas pyarrow")
sh(f'rm -rf /kaggle/working/dc && cp -r "{src}" /kaggle/working/dc', check=True)
sh("cd /kaggle/working/dc && bash kaggle/run_missing.sh 2>&1 | tee /kaggle/working/missing.log")
sh("cd /kaggle/working && zip -qr missing_results.zip dc/results dc/logs missing.log && rm -rf dc")
sh("ls -la /kaggle/working")
