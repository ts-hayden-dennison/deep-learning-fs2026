@echo off
REM Round 3: resolution, encoders, learning curve. Grouped split, compared with Run 3 (3 seeds).
REM Run from VS Code terminal with (marsrover) active. Decisions on VALIDATION mIoU.
cd /d C:\Users\Carter\Desktop\Mars_rover
set S=deep-learning-fs2026\src\chrismika
set SPLIT=%S%\split_grouped.csv
set COMMON=--split-csv %SPLIT% --monitor val_miou --patience 10

echo ===== Native-resolution scores for Run 3 seeds (reference for G) =====
for %%R in (grouped_miou_p10_seed0 grouped_miou_p10_seed1 grouped_miou_p10_seed2) do (
  python %S%\evaluate.py --run-name %%R --split-csv %SPLIT% --split val --native
  python %S%\evaluate.py --run-name %%R --split-csv %SPLIT% --native
)

echo ===== G. Input size 288 =====
python %S%\train_baseline.py --run-name grouped_size288_seed0 %COMMON% --size 288
python %S%\evaluate.py --run-name grouped_size288_seed0 --split-csv %SPLIT% --split val --native
python %S%\evaluate.py --run-name grouped_size288_seed0 --split-csv %SPLIT% --native

echo ===== H. ResNet-101 encoder =====
python %S%\train_baseline.py --run-name grouped_r101_seed0 %COMMON% --encoder resnet101
python %S%\evaluate.py --run-name grouped_r101_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_r101_seed0 --split-csv %SPLIT%

echo ===== I. ResNeXt-50 encoder =====
python %S%\train_baseline.py --run-name grouped_rx50_seed0 %COMMON% --encoder resnext50_32x4d
python %S%\evaluate.py --run-name grouped_rx50_seed0 --split-csv %SPLIT% --split val
python %S%\evaluate.py --run-name grouped_rx50_seed0 --split-csv %SPLIT%

echo ===== J. Learning curve: 25%%, 50%%, 75%% of training tiles =====
for %%F in (25 50 75) do (
  python %S%\train_baseline.py --run-name grouped_frac%%F_seed0 %COMMON% --train-fraction 0.%%F
  python %S%\evaluate.py --run-name grouped_frac%%F_seed0 --split-csv %SPLIT% --split val
  python %S%\evaluate.py --run-name grouped_frac%%F_seed0 --split-csv %SPLIT%
)

python %S%\summarize.py
echo ===== QUEUE 3 FINISHED =====