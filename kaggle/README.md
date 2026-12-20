# exp23 on Kaggle: Qwen2.5-0.5B

The Pythia-70M arm runs on a CPU. This folder runs the same experiment on
Qwen2.5-0.5B (layer 15 of 24, TopK SAEs of width 8192, three seeds) on one GPU.

1. On your machine: `bash kaggle/make_bundle.sh` builds `exp23_bundle.zip` (code,
   configs and the prepared Bias in Bios splits; no activations, no SAEs).
2. Kaggle: Datasets, New Dataset, upload `exp23_bundle.zip`.
3. New notebook: Accelerator GPU T4 x1, Internet On, add the dataset.
4. One cell:

   ```
   import glob, os
   src = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/kaggle/run_qwen.sh", recursive=True)[0]))
   print("bundle:", src)
   !pip install -q pyyaml scikit-learn scipy pandas pyarrow
   !rm -rf /kaggle/working/dc && cp -r "{src}" /kaggle/working/dc
   %cd /kaggle/working/dc
   !SKIP_EXP23=1 bash kaggle/run_qwen.sh 2>&1 | tee /kaggle/working/qwen_exp23.log
   !cd /kaggle/working && zip -qr exp24_qwen_results.zip dc/results/exp23 dc/results/exp24 dc/logs qwen_exp23.log
   ```

5. Save Version, Save & Run All. Expect about 1 to 2 hours; the token cache and
   SAE training take most of it.
6. Download `exp24_qwen_results.zip` from the Output tab.

## CivilComments run (second real-text benchmark)

Attribute: the comment mentions White (s = 1) or Black (s = 0) identity, from the
WILDS identity annotations; task: toxicity. `data/civil/` is in the bundle, so the
notebook needs no dataset download. It does download the three public SAEBench
dictionaries for Pythia-70M from Hugging Face (about 100 MB).

1. `bash kaggle/make_bundle.sh && mv exp23_bundle.zip civil_bundle.zip`, then upload `civil_bundle.zip` as a new Kaggle dataset
   (or a new version of the old one).
2. Notebook: Accelerator GPU T4 x1, Internet On, add the dataset. One cell:

   ```
   import glob, os
   src = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/kaggle/run_civil.sh", recursive=True)[0]))
   print("bundle:", src)
   !pip install -q pyyaml scikit-learn scipy pandas pyarrow
   !rm -rf /kaggle/working/dc && cp -r "{src}" /kaggle/working/dc
   %cd /kaggle/working/dc
   !bash kaggle/run_civil.sh 2>&1 | tee /kaggle/working/civil.log
   !cd /kaggle/working && zip -qr civil_results.zip dc/results dc/logs civil.log
   ```

3. Save Version, Save & Run All. Expect 5 to 8 hours; the last step (bases fitted on
   the token pool) is the slowest, and everything before it is saved if time runs out.
4. Download `civil_results.zip` from the Output tab.
