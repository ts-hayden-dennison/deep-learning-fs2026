import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from math import sqrt

@torch.no_grad
def init_weights_sigmoid(m):
    if type(m) == nn.Linear:
        nn.init.xavier_normal_(m.weight)

@torch.no_grad
def init_weights_tanh(m):
    if type(m) == nn.Linear:
        nn.init.xavier_normal_(m.weight)

@torch.no_grad
def init_weights_leakyrelu(m):
    if type(m) == nn.Linear:
        nn.init.kaiming_uniform_(m.weight, nonlinearity="leaky_relu", a=0.01)

@torch.no_grad
def init_weights_selu(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, mean=0, std=(1/sqrt(m.out_features)))
        if m.bias is not None:
            nn.init.uniform_(m.bias, -0.001, 0.001)

@torch.no_grad
def init_weights_gelu(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)

class Microhab_ConvNet(nn.Module):
    def __init__(self, input_features:int, kernel_sizes:list[int], strides:list[int], padding_sizes:list[int], feature_maps:list[int], dropout:float, bias:bool, activation_fn:str):
        super().__init__()
        activation_fn_params = {}
        activation_fn_cls = nn.Sigmoid
        if activation_fn == "Tanh":
            activation_fn_cls = nn.Tanh
        elif activation_fn == "SELU":
            activation_fn_cls = nn.SELU
        elif activation_fn == "GELU":
            activation_fn_cls = nn.GELU
            activation_fn_params["approximate"] = "tanh"
        elif activation_fn == "LeakyReLU":
            activation_fn_cls = nn.LeakyReLU
            activation_fn_params["negative_slope"] = 0.01

        # digit prediction fully-connected head
        net = [nn.Conv2d(1, feature_maps[0], kernel_sizes[0], strides[0], padding_sizes[0], dilation=1, bias=bias, padding_mode="zeros")]
        net.append(activation_fn_cls(**activation_fn_params))
        net.append(nn.MaxPool2d(kernel_sizes[1], stride=strides[1], padding=padding_sizes[1], dilation=1, return_indices=False, ceil_mode=False))

        # Will have the same number of channels as first convolution layer
        net.append(nn.Conv2d(feature_maps[0], feature_maps[1], kernel_sizes[2], strides[2], padding_sizes[2], dilation=1, bias=bias, padding_mode="zeros"))
        net.append(activation_fn_cls(**activation_fn_params))
        net.append(nn.MaxPool2d(kernel_sizes[3], stride=strides[3], padding=padding_sizes[3], dilation=1, return_indices=False, ceil_mode=False))

        net.append(nn.Flatten())
        net.append(nn.LazyLinear(20, bias=bias))
        net.append(activation_fn_cls(**activation_fn_params))
        if activation_fn == "SELU":
            net.append(nn.AlphaDropout(p=dropout))
        else:
            net.append(nn.Dropout(p=dropout))
        net.append(nn.LazyLinear(out_features=10, bias=True)) # 10 possible classes, outputs logits
        self.net = nn.Sequential(*net)
        self.init_weights_(input_features, activation_fn)
        print(self.net)
        self.input_size = input_features
        #
    def init_weights_(self, input_features, activation_fn):
        with torch.no_grad():
            self.eval()
            example_input = torch.tensor(np.random.rand(2, 1, input_features[0], input_features[1]), dtype=torch.float32) # 2 samples with 1 channel of size input_features
            self.net(example_input)
        if activation_fn == "Sigmoid":
            self.net.apply(init_weights_sigmoid)
        elif activation_fn == "Tanh":
            self.net.apply(init_weights_tanh)
        elif activation_fn == "SELU":
            self.net.apply(init_weights_selu)
        elif activation_fn == "LeakyReLU":
            self.net.apply(init_weights_leakyrelu)
        elif activation_fn == "GELU":
            self.net.apply(init_weights_gelu)
        self.train()
        return
    def forward(self, X):
        _2d_X = torch.reshape(X, (X.shape[0], 1, self.input_size[0], self.input_size[1]))
        return self.net(_2d_X)
    def predict(self, X):
        if len(X.shape) < 4:
            _2d_X = torch.reshape(X, (X.shape[0], 1, self.input_size[0], self.input_size[1]))
            predictions_logits = self.net(_2d_X)
        else:
            predictions_logits = self.net(X)
        predictions_probs = F.softmax(predictions_logits, dim=1)
        predictions = torch.argmax(predictions_probs, dim=1)
        return predictions
    def predict_proba(self, X):
        if len(X.shape) < 4:
            _2d_X = torch.reshape(X, (X.shape[0], 1, self.input_size[0], self.input_size[1]))
            predictions_logits = self.net(_2d_X)
        else:
            predictions_logits = self.net(X)
        predictions_probs = F.softmax(predictions_logits, dim=1)
        return predictions_probs
