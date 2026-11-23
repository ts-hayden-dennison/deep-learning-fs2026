@echo off
REM Experiment queue (all on the leakage-free grouped split, compared with Run 3).
REM Run from the VS Code terminal with (marsrover) active:
REM   deep-learning-fs2026\src\chrismika\run_queue.bat
REM Decisions are made on VALIDATION mIoU; test is reported only.

cd /d C:\Users\Carter\Desktop\Mars_rover
set S=deep-learning-fs2026\src\chrismika
set SPLIT=%S%\split_grouped.csv
set COMMON=--split-csv %SPLIT% --monitor val_miou --patience 10

echo ===== 0. Validation metrics for earlier runs + TTA on Run 3 =====
python %S%\evaluate.py --run-name baseline_grouped_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_miou_p10_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_aug_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_sqrtw_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_miou_p10_seed0 --split-csv %SPLIT% --split val --tta
python %S%\evaluate.py --run-name grouped_miou_p10_seed0 --split-csv %SPLIT% --tta

echo ===== 1. Run 3 repeated, seed 1 (noise estimate) =====
python %S%\train_baseline.py --run-name grouped_miou_p10_seed1 %COMMON% --seed 1
python %S%\evaluate.py --run-name grouped_miou_p10_seed1 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_miou_p10_seed1 --split-csv %SPLIT%

echo ===== 2. Run 3 repeated, seed 2 (noise estimate) =====
python %S%\train_baseline.py --run-name grouped_miou_p10_seed2 %COMMON% --seed 2
python %S%\evaluate.py --run-name grouped_miou_p10_seed2 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_miou_p10_seed2 --split-csv %SPLIT%

echo ===== C. Cross-entropy + Dice loss =====
python %S%\train_baseline.py --run-name grouped_cedice_seed0 %COMMON% --loss ce_dice
python %S%\evaluate.py --run-name grouped_cedice_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_cedice_seed0 --split-csv %SPLIT%

echo ===== D. U-Net + scSE attention =====
python %S%\train_baseline.py --run-name grouped_unet_scse_seed0 %COMMON% --arch unet --attention scse
python %S%\evaluate.py --run-name grouped_unet_scse_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_unet_scse_seed0 --split-csv %SPLIT%

echo ===== E. Head learning rate x10 (instead of x100) =====
python %S%\train_baseline.py --run-name grouped_headlr10_seed0 %COMMON% --head-lr-factor 10
python %S%\evaluate.py --run-name grouped_headlr10_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_headlr10_seed0 --split-csv %SPLIT%

echo ===== F. Weight decay 1e-4 (AdamW) =====
python %S%\train_baseline.py --run-name grouped_wd1e-4_seed0 %COMMON% --weight-decay 1e-4
python %S%\evaluate.py --run-name grouped_wd1e-4_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_wd1e-4_seed0 --split-csv %SPLIT%

echo ===== Summary of all runs =====
python %S%\summarize.py
echo ===== QUEUE FINISHED =====