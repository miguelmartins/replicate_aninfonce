import argparse
import os
import torch

import numpy as np
import torch
import random

import re 
import yaml

import shutil
import warnings

from datetime import datetime

def get_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--name', type=str, default='cifar10_tests')
    parser.add_argument('--ckpt-dir', type=str, default='/mnt/qb/work/bethge/erusak/simclr_prototyping/logs/')
    parser.add_argument('--save-dir', type=str, default='/mnt/qb/work/bethge/erusak/simclr_prototyping/logs/')

    parser.add_argument('--backbone', choices=['resnet18', 'resnet50'], default="resnet18")
    parser.add_argument('--projector-dim', default=512, type=int)
    parser.add_argument('--use-bn-in-projector', action='store_true')
    parser.add_argument("--batchsize", type=int, default=2048)
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--weight-decay', default=5e-4, type=float)
    parser.add_argument('--weight-decay-proj', default=1e-6, type=float)
    parser.add_argument('--lr', default=0.03, type=float)
    parser.add_argument("--epochs", default=1000, type=int)
    parser.add_argument('--warmup-lr', default=0, type=float)
    parser.add_argument('--final-lr', default=0, type=float)
    
    parser.add_argument('--train-readout-with-projector', action='store_true')
    parser.add_argument('--lr-eval', type=float, default=30)
    parser.add_argument('--batchsize-eval', default=256, type=int)
    parser.add_argument('--eval-num-epochs', default=100, type=int)
    parser.add_argument('--save-spectrum-file', default='logs/embeddings', type=str)
    parser.add_argument('--resume', default='a', type=str)
    parser.add_argument('--divide-by-factor', default=-1.0, type=float)
    parser.add_argument('--use-bn-in-mlp', default=-1, type=int)
    
    parser.add_argument('--root-marginals', default='', type=str)
    parser.add_argument('--root-conditionals', default='', type=str)
    parser.add_argument('--num-conditionals', default=5, type=int)
    parser.add_argument('--dataset-length', type=int, default=70000)
    parser.add_argument('--gamma', type=float, default=2.)
    parser.add_argument('--train-gamma', type=float, default=-1)
    parser.add_argument('--fewer-neg-samples', action='store_true')
    parser.add_argument('--gamma-lr-factor', type=float, default=10.)
    parser.add_argument('--use-quadr-act', type=int, default=-1)
    parser.add_argument('--use-linear-encoder', type=int, default=-1)
    parser.add_argument("--readout-transform", type=str, choices=["horizontal_flip", "color_jitter", "grayscale", "gaussian_noise", "rotate", "brightness", "contrast", "hue", "saturate", 'crop'])
    parser.add_argument("--p-transform", type=float, default=0.5)
    parser.add_argument('--no-linear-eval', action='store_true')
    parser.add_argument('--disable-lr-scheduling', action='store_true')
    parser.add_argument('--use-adam', action='store_true')
    parser.add_argument('--use-extendedsphere-loss', action='store_true')
    parser.add_argument('--use-ssl-simclr-loss', action='store_true')
    parser.add_argument('--use-tri-CL', action='store_true')
    parser.add_argument('--use-NT-XentLoss-loss', action='store_true')
    parser.add_argument('--eval-from', default='', type=str)
    parser.add_argument('--non-linear-eval-readout', type=int, default=-1)
    parser.add_argument('--transform', default=str, choices=['reuse_m', 'dual', 'sym', 'triple', 'dual-seed', 'dual-seed-wo-hf'])
    parser.add_argument('--cat-neg-pos', default=1, type=float)
    parser.add_argument('--eps-loss', default=0.0, type=float)
    parser.add_argument('--additive-loss-parameter', default=0.0, type=float)
    
    parser.add_argument('--augmentation-strength', type=float, default=0.5)
    parser.add_argument('--use-nns-as-positives', type=int, default=-1, choices=[-1,1,5,10,15,20])
    parser.add_argument('--optimizer', choices=['SGD', 'LARS'], default='SGD', type=str)
    parser.add_argument('--dec-loss', type=float, default=0.0)
    parser.add_argument('--wd-gamma', type=float, default=0.0)
    parser.add_argument('--dropout', type=int, default=0)
    parser.add_argument('--train-w-supcon-loss', action='store_true')
    parser.add_argument('--normalize', default=1, type=int)
    parser.add_argument('--box-norm', action='store_true')
    parser.add_argument('--randn-factor', default=0.1, type=float)
    parser.add_argument('--use-bn-in-aug-readout', default=-1, type=float)
    parser.add_argument('--gamma-init-fixed', type=int, choices=[0,1,2,3,4,5,6], default=0)
    parser.add_argument('--val-dataset-path-imagenet', type=str, default="/mnt/qb/datasets/ffcv_imagenet_data/val_500_0.50_90.ffcv")
    parser.add_argument('--train-dataset-path-imagenet', type=str, default="/mnt/qb/datasets/ffcv_imagenet_data/train_500_0.50_90.ffcv")
    parser.add_argument('--add-bn-last-layer', type=int, default=-1)
    
    parser.add_argument('--number-of-hns', type=int, default=0)
    parser.add_argument('--use-custom-color', type=int, default=-1)
    parser.add_argument('--use-custom-color-no-crop', type=int, default=-1)
    parser.add_argument('--use-grayscale', type=int, default=1)
    parser.add_argument("--grayscale-option", type=int, default=0, choices=[0,1,2,3])
    parser.add_argument("--use-only-crop", type=int, default=-1)
    parser.add_argument("--param-file", type=str, default="")
    parser.add_argument("--process-id", type=int, default=0)
    parser.add_argument("--use-cifar100", action='store_true')
    parser.add_argument("--corruption", type=str, default="brightness")
    parser.add_argument("--severity", type=int, default=0)
    parser.add_argument("--classifier-dict", type=str, default="")

    args = parser.parse_args()
    
    return args