from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from itertools import combinations
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, root_mean_squared_error, mean_absolute_error, accuracy_score, log_loss, roc_auc_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.neural_network import MLPRegressor
import sys
from math import floor
import matplotlib.pyplot as plt
from matplotlib import rcParams
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import scipy
from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset
import joblib
from joblib import Parallel, delayed
from mnist_mlp import *
from mnist_convnet import *
import math
from torchvision import models
import torchvision


classes = ['BorderPixels', 'PolygonRidge', 'AeolianCover',
    'MottledGround', 'Road', 'ErodedRidgesAndTumuli',
    'Tumulus',  'Objects', 'PatternedGround',
    'DrainageChannelRidge', 'MudCrack', 'SaltPan']

class_to_label = [k:v for (k,v) in zip(classes, range(len(classes)))]

full_label_counds = array([     4752,  66722850, 258385464, 123432480,   4575420,  63656154,
        18654642,    122778,   6718122,   6505092,   7580232,  49313358])

full_label_prior = array([7.84583924e-06, 1.10163459e-01, 4.26610020e-01, 2.03794486e-01,
       7.55429499e-03, 1.05100158e-01, 3.07999416e-02, 2.02713900e-04,
       1.10920255e-02, 1.07403001e-02, 1.25154212e-02, 8.14193349e-02]) # obtained from np.bincount on full flattened dataset.

random_seed = int(sys.argv[1])

full_dataset = joblib.load("pajonales.joblib")
X = [x[0] for x in full_dataset]
y = [x[1] for x in full_dataset]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=random_seed, shuffle=True)


# pytorch training convenience functions
def train_and_eval_fold(train_set, test_set, model_type, input_columns, output_column, trial_params, return_model=False):
    X_fold_train = train_set[input_columns].to_numpy()
    y_fold_train = train_set[[output_column]].to_numpy()
    X_fold_test = test_set[input_columns].to_numpy()
    y_fold_test = test_set[[output_column]].to_numpy()

    if trial_params["2d input"]:
        X_fold_train = X_fold_train.reshape((X_fold_train.shape[0], 1, 28, 28))
        if trial_params["channels"] > 1:
            X_fold_train = np.tile(X_fold_train, (1, trial_params["channels"], 1, 1))
        X_fold_test = X_fold_test.reshape((X_fold_test.shape[0], 1, 28, 28))
        if trial_params["channels"] > 1:
            X_fold_test = np.tile(X_fold_test, (1, trial_params["channels"], 1, 1))
    
    X_fold_train = torch.tensor(X_fold_train, dtype=torch.float32).to(device)
    X_fold_test = torch.tensor(X_fold_test, dtype=torch.float32).to(device)
    if "resize" in trial_params.keys():
        resizer = torchvision.transforms.Resize(trial_params["resize"], interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
        X_fold_train = resizer(X_fold_train)
        X_fold_test = resizer(X_fold_test)
    y_fold_train_long = torch.zeros((y_fold_train.shape[0], 10))
    for i, label in enumerate(y_fold_train):
        y_fold_train_long[i, label] = 1
    y_fold_test_long = torch.zeros((y_fold_test.shape[0], 10))
    for i, label in enumerate(y_fold_test):
        y_fold_test_long[i, label] = 1
    y_fold_train_long = y_fold_train_long.to(device)
    y_fold_test_long = y_fold_test_long.to(device)
    train_loader = DataLoader(TensorDataset(X_fold_train, y_fold_train_long), batch_size=trial_params["batch_size"], shuffle=True)
    if model_type == "ce-mlp":
        model = MNIST_MLP(len(input_columns),
                         trial_params["hidden_layer_sizes"],
                         trial_params["dropout"],
                         trial_params["bias"],
                         trial_params["activation_fn"])
    elif model_type == "convnet":
        image_dim = math.floor(math.sqrt(len(input_columns)))
        model = MNIST_ConvNet((image_dim, image_dim),
                              trial_params["kernel_sizes"],
                              trial_params["strides"],
                              trial_params["padding_sizes"],
                              trial_params["feature_maps"],
                              trial_params["dropout"],
                              trial_params["bias"],
                              trial_params["activation_fn"])
    elif model_type == "resnet18":
        model = models.resnet18(weights="IMAGENET1K_V1")
        hidden_features = model.fc.in_features
        model.fc = nn.Linear(hidden_features, 10)
        nn.init.xavier_uniform_(model.fc.weight)
    elif model_type == "vgg11":
        model = models.vgg11(weights="IMAGENET1K_V1")
        # default classifier head is self.classifier = nn.Sequential(
        # nn.Linear(512 * 7 * 7, 4096),
        # nn.ReLU(True),
        # nn.Dropout(p=dropout),
        # nn.Linear(4096, 4096),
        # nn.ReLU(True),
        # nn.Dropout(p=dropout),
        # nn.Linear(4096, num_classes),
        # want to replace classifier with a simple one that only does 10 classes
        model.classifier = nn.Sequential(
            nn.Linear(512*7*7, 100),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(100, 10),
        )
        init_weights_relu(model.classifier)
    
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss(reduction="mean", label_smoothing=0.0)
    optimizer = torch.optim.Adam(list(model.parameters()), lr=trial_params["learning_rate"], weight_decay=trial_params["l2_reg"])
    best_loss = float("inf")
    best_epoch = 0
    best_weights = deepcopy(model.state_dict())
    train_losses = []
    val_losses = []
    smoothed_loss = 0
    train_accuracies = []
    val_accuracies = []
    for epoch in tqdm(range(MAX_EPOCHS), ascii=True, total=MAX_EPOCHS):
        model = model.train(True)
        for batch in train_loader:
            X_batch = batch[0] # may either be of shape (N, input_columns) or (N, 1, 28, 28) depending on the model
            y_batch = batch[1] # will be shape (N, 10)
            yp_batch = model(X_batch)
            loss_batch = loss_fn(yp_batch, y_batch)
            optimizer.zero_grad()
            loss_batch.backward()
            optimizer.step()
        #
        model = model.eval()
        with torch.no_grad():
            yp_val = model(X_fold_test)
            loss_mean_val = loss_fn(yp_val, y_fold_test_long)
            val_losses.append(float(loss_mean_val.cpu().numpy()))
            if model_type in ["resnet18", "vgg11"]:
                val_proba_predictions = F.softmax(model(X_fold_test), dim=1).cpu().numpy()
                val_predictions = np.argmax(val_proba_predictions, axis=1)
            else:
                val_predictions = model.predict(X_fold_test).cpu().numpy()
            val_accuracies.append(accuracy_score(val_predictions, y_fold_test))

            
            yp_train = model(X_fold_train)
            loss_mean_train = loss_fn(yp_train, y_fold_train_long)
            train_losses.append(float(loss_mean_train.cpu().numpy()))
            if model_type in ["resnet18", "vgg11"]:
                train_proba_predictions = F.softmax(model(X_fold_train), dim=1).cpu().numpy()
                train_predictions = np.argmax(train_proba_predictions, axis=1)
            else:
                train_predictions = model.predict(X_fold_train).cpu().numpy()
            train_accuracies.append(accuracy_score(train_predictions, y_fold_train))
        if epoch == 0:
            smoothed_loss = val_losses[-1]
        else:
            smoothed_loss = (ALPHA * val_losses[-1]) + ((1 - ALPHA)*smoothed_loss)
        if smoothed_loss <= best_loss:
            best_loss = smoothed_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
    
    
    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        predictions = model(X_fold_test)
        loss_mean_val = loss_fn(predictions, y_fold_test_long)
        yp_train = model(X_fold_train)
        loss_mean_train = loss_fn(yp_train, y_fold_train_long)
    if return_model:
        return {"val_ce":float(loss_mean_val.cpu().numpy()),
                "train_ce":float(loss_mean_train.cpu().numpy()),
                "best_epoch":best_epoch,
                "train_losses":train_losses,
                "val_losses":val_losses,
                "train_accuracies":train_accuracies,
                "val_accuracies":val_accuracies}, model
    return {"val_ce":float(loss_mean_val.cpu().numpy()),
            "train_ce":float(loss_mean_train.cpu().numpy()),
            "best_epoch":best_epoch,
            "train_losses":train_losses,
            "val_losses":val_losses,
            "train_accuracies":train_accuracies,
            "val_accuracies":val_accuracies}



def cv_(trial, splits, model_name, random_seed, input_columns, output_column):
    global CV_SPLITS
    trial_params = model_spaces[model_name]["hyperparam_space"](trial) | model_spaces[model_name]["default_params"] | {"random_state":random_seed}
    fold_scores = Parallel(n_jobs=CV_SPLITS, backend="threading", return_as='list', verbose=0)(
            delayed(train_and_eval_fold)(
                train_set, test_set, model_spaces[model_name]["model_type"], input_columns, output_column, **trial_params
            ) for (train_set, test_set) in splits
    )
    trial.set_user_attr("accuracy", np.mean([trial_scores["accuracy"] for trial_scores in fold_scores]))
    trial.set_user_attr("precision", np.mean([trial_scores["precision"] for trial_scores in fold_scores]))
    trial.set_user_attr("recall", np.mean([trial_scores["recall"] for trial_scores in fold_scores]))
    trial.set_user_attr("f1", np.mean([trial_scores["f1"] for trial_scores in fold_scores]))
    return np.mean([trial_scores["mcc"] for trial_scores in fold_scores])



def perform_model_crossval(model_name, train_set, holdout_set, random_seed, input_columns=None, output_column=None):
    global scaled_features, NUM_TRIALS, CV_SPLITS, skf
    if input_columns == None:
        input_columns = train_set.columns
    if output_column == None:
        output_column = "target"
    splits = [(train_set.iloc[split_ndxs[0]], train_set.iloc[split_ndxs[1]]) for split_ndxs in skf.split(train_set[input_columns], train_set[output_column])]
    if model_spaces[model_name]["standardize"]:
        for split in splits:
            scaler = StandardScaler(with_mean=True, with_std=True).fit(split[0][scaled_features])
            split[0][scaled_features] = scaler.transform(split[0][scaled_features])
            split[1][scaled_features] = scaler.transform(split[1][scaled_features])
        #
    #
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(f"seed{random_seed}-{model_name}.log"))
    study = optuna.create_study(
        storage=storage,
        sampler=None,
        pruner=None,
        study_name="mcc optimization",
        directions=["maximize"],
        load_if_exists=True,
    )
    
    study.set_metric_names(["Matthews correlation"])
    trials_needed = NUM_TRIALS - len(study.trials)
    if trials_needed > 0:
        study.optimize((lambda trial: cv_(trial, splits, model_name, random_seed, input_columns, output_column)), n_trials=trials_needed, show_progress_bar=True)
    return
