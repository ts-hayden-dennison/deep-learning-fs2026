This is my 2D CNN for labeling terrain in the authors' images. It uses a small U-Net-style model trained from scratch. The authors used DeepLabv3+ with ResNet50, so this is a baseline for the same task.

Use Python 3.11 or newer. Activate your virtual environment and run these commands from the project root. Add any new dependencies to requirements.txt so everyone can install them.

```bash
python -m pip install -r requirements.txt
python -m src.dietrich.prepare --download
```

The download is about 614 MB. This checks the files and prepares the training, validation, and test splits. Data stays in src/dietrich/data. Equivalent masks stay in the same split, but we cannot guarantee that nearby source locations are separated.

Run training with:

```bash
python -m src.dietrich.train train
```

Training runs for up to 50 epochs. It stops early after five epochs without a validation-loss improvement greater than 0.0001. You can change this with --patience and --min-delta. The checkpoint with the lowest validation loss is saved in src/dietrich/runs/baseline. Use --run-dir to choose a new folder for another run.

For a Linux server, choose your GPU by changing 0 below. Your environment needs a CUDA-enabled PyTorch installation.

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.dietrich.train train --device cuda --run-dir src/dietrich/runs/server-baseline
```

Run Optuna tuning with:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.dietrich.tune --device cuda --n-trials 20
```

Optuna tries different learning rates, weight decay values, channel widths, and batch sizes. Each trial gets up to 50 epochs with the same early stopping. Unpromising trials can also be pruned. Leave off CUDA_VISIBLE_DEVICES and --device cuda to let the program choose the available device.

The study stays in src/dietrich/runs/optuna. Running the same command again resumes it and adds another 20 trials. Use a new --study-dir if you change the training settings, code, or data splits. The best completed trial and its settings are copied into src/best_model, which can be committed and pushed.

Once you have chosen the final model, evaluate it on the test split:

```bash
python -m src.dietrich.train evaluate --checkpoint src/best_model/best.pt --manifest src/best_model/manifest.json --output src/dietrich/runs/final_test_metrics.json
```

To predict terrain in an RGB image, replace the image path below:

```bash
python -m src.dietrich.predict --checkpoint src/best_model/best.pt --image path/to/image.png --output-dir src/dietrich/runs/prediction
```

This saves the terrain labels, a colored map, and an overlay. Choose an empty output folder for each prediction.

Run the tests with `python -m unittest src.dietrich.test_pipeline src.dietrich.test_tuning -v`.

If preparation reports that hashlib has no file_digest, check `python --version` and `python -c "import sys; print(sys.executable)"` inside tmux. That session may be using a different Python environment. The checksum code reads files in chunks and works without file_digest. After copying the updated code to the server, rerun preparation with --download; an existing data.zip is checked and reused.

These are terrain predictions. Applying the model to Mars still needs compatible imagery and independent validation. Terrestrial colonization rates cannot be assigned to Mars from these outputs.
