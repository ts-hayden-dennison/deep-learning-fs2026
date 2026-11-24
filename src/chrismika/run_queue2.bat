@echo off
REM Round 2 (no training): TTA on all Run-3 seeds + 3-seed ensemble. Run from VS Code terminal, (marsrover).
cd /d C:\Users\Carter\Desktop\Mars_rover
set S=deep-learning-fs2026\src\chrismika
set SPLIT=%S%\split_grouped.csv
set ENS=--runs grouped_miou_p10_seed0 grouped_miou_p10_seed1 grouped_miou_p10_seed2 --name ens3_p10 --split-csv %SPLIT%

echo ===== TTA on seeds 1 and 2 =====
python %S%\evaluate.py --run-name grouped_miou_p10_seed1 --split-csv %SPLIT% --split val --tta
python %S%\evaluate.py --run-name grouped_miou_p10_seed1 --split-csv %SPLIT% --tta
python %S%\evaluate.py --run-name grouped_miou_p10_seed2 --split-csv %SPLIT% --split val --tta
python %S%\evaluate.py --run-name grouped_miou_p10_seed2 --split-csv %SPLIT% --tta

echo ===== 3-seed ensemble, with and without TTA =====
python %S%\ensemble_eval.py %ENS% --split val
python %S%\ensemble_eval.py %ENS% --split val --tta
python %S%\ensemble_eval.py %ENS% --split test
python %S%\ensemble_eval.py %ENS% --split test --tta

python %S%\summarize.py
echo ===== QUEUE 2 FINISHED =====