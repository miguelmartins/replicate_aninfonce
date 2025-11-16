import torch
from cifar_resnet_1 import resnet50, resnet18


def get_backbone(backbone, castrate=True):
    backbone = eval(f"{backbone}()")

    if castrate:
        backbone.output_dim = backbone.fc.in_features
        backbone.fc = torch.nn.Identity()

    return backbone

import numpy as np


class LR_Scheduler(object):
    def __init__(self, optimizer, warmup_lr, num_epochs, base_lr, final_lr, iter_per_epoch, set_warmup_iter=-1, warmup_epochs=10, gamma_lr_factor=1.):
        self.base_lr = base_lr
        if set_warmup_iter > 0:
            warmup_iter = set_warmup_iter
            decay_iter = num_epochs * iter_per_epoch - warmup_iter
        else:  
            warmup_iter = iter_per_epoch * warmup_epochs
            decay_iter = iter_per_epoch * (num_epochs - warmup_epochs)
 
        warmup_lr_schedule = np.linspace(warmup_lr, base_lr, warmup_iter)
        cosine_lr_schedule = final_lr+0.5*(base_lr-final_lr)*(1+np.cos(np.pi*np.arange(decay_iter)/decay_iter))
        
        self.lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))
        self.optimizer = optimizer
        self.iter = 0
        self.current_lr = 0
        self.gamma_lr_factor = gamma_lr_factor
        print('self.gamma_lr_factor', self.gamma_lr_factor)
        self.print_once = 0
    def step(self):
        for j, param_group in enumerate(self.optimizer.param_groups):
            if j == 2:
                lr = param_group['lr'] = self.lr_schedule[self.iter] * self.gamma_lr_factor
            else:
                lr = param_group['lr'] = self.lr_schedule[self.iter]
            if self.print_once < 10:
                print('print_once', j, lr)
        self.print_once += 1        
        self.iter += 1
        self.current_lr = lr
        return lr
    def get_lr(self):
        return self.current_lr
    
    def set_iter(self, set_iter):
        self.iter = set_iter
    
