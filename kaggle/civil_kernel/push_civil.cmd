@echo off
rem Starts the Kaggle CivilComments run (created by Claude; one-time scheduled task "Kaggle civil run").
echo %date% %time% pushing >> "C:\Projects\debiasability-curve\kaggle\civil_kernel\push_log.txt"
"C:\Users\Abbasi\miniconda3-pbe\envs\python-3.14\Scripts\kaggle.exe" kernels push -p "C:\Projects\debiasability-curve\kaggle\civil_kernel" >> "C:\Projects\debiasability-curve\kaggle\civil_kernel\push_log.txt" 2>&1
echo %date% %time% exit %errorlevel% >> "C:\Projects\debiasability-curve\kaggle\civil_kernel\push_log.txt"
