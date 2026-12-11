import torch
import torch.nn as nn
import numpy as np
import scipy
from PIL import Image
import joblib
from tqdm import tqdm

img_data = '/raid/dennisty/deeplearning/deep-learning-fs2026/data/pajonales/ImageData/6cm/Vis'
label_data = '/raid/dennisty/deeplearning/deep-learning-fs2026/data/pajonales/LabelData/6cm/Vis'

img_prefix = '6p9cmVis'
label_prefix = '6p9cmVisLabel'
classes = ['BorderPixels', 'PolygonRidge', 'AeolianCover',
    'MottledGround', 'Road', 'ErodedRidgesAndTumuli',
    'Tumulus',  'Objects', 'PatternedGround',
    'DrainageChannelRidge', 'MudCrack', 'SaltPan']
class_to_label = {k:v for (k,v) in zip(classes, list(range(0, len(classes))))} # 0-indexed

all_img_data = []
all_label_data = []

img_width = 267
img_height = 267

preprocess_dataset = []


for i in tqdm(range(1, 8497), ascii=True): # 8496 total samples
    img = np.array(Image.open(f"{img_data}/{img_prefix}{i}.png").get_flattened_data()).reshape((img_width, img_height, 3))
    img = np.moveaxis(img, -1, 0)
    lab = np.array(Image.open(f"{label_data}/{label_prefix}{i}.png").get_flattened_data()).reshape((img_width, img_height))
    #lab = lab - 1 # convert to 0-indexed classes
    preprocess_dataset.append((img, lab))

joblib.dump(preprocess_dataset, "pajonales.joblib", compress=("zlib", 3))
