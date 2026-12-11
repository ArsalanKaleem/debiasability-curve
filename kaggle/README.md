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
