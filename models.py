import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.models import resnet50


class projection_with_batchnorm(nn.Module):
    def __init__(self, in_dim, out_dim=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
        )

    def forward(self, x):
        return self.net(x)


class projection_MLP(nn.Module):
    def __init__(self, in_dim, out_dim=2048, hidden_dim_factor=1):
        super().__init__()
        print("hidden_dim_factor", hidden_dim_factor)

        hidden_dim = hidden_dim_factor * in_dim
        self.layer1 = nn.Sequential(nn.Linear(in_dim, hidden_dim))
        self.layer2 = nn.Sequential(
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x


class SoftclipLayer(nn.Module):
    """Normalize the data to a hyperrectangle with fixed/learnable size."""

    def __init__(self, n=512, init_abs_bound=1.0, fixed_abs_bound=True):
        super().__init__()
        self.fixed_abs_bound = fixed_abs_bound
        if fixed_abs_bound:
            self.max_abs_bound = torch.ones(n, requires_grad=False) * init_abs_bound
        else:
            self.max_abs_bound = nn.Parameter(
                torch.ones(n, requires_grad=True) * init_abs_bound
            )

    def forward(self, x):
        x = torch.sigmoid(x)
        x = x * self.max_abs_bound.to(x.device).unsqueeze(0)

        return x


class SimCLRModel(nn.Module):
    def __init__(
        self,
        backbone=resnet50(),
        projector_dim=2048,
        hidden_dim_factor=1,
        use_bn_in_projector=False,
        train_mlp=False,
        box_norm=False,
    ):
        super().__init__()
        self.backbone = backbone
        if use_bn_in_projector:
            print("use bn in projector")
            self.projector = projection_with_batchnorm(
                backbone.output_dim, out_dim=projector_dim
            )
        else:
            print("use regular projector")
            self.projector = projection_MLP(
                backbone.output_dim,
                out_dim=projector_dim,
                hidden_dim_factor=hidden_dim_factor,
            )
        self.encoder = nn.Sequential(self.backbone, self.projector)
        self.train_mlp = train_mlp
        self.box_norm = box_norm
        if self.box_norm:
            self.box_norm_layer = SoftclipLayer(n=projector_dim)

    def encode(self, x1, x2):
        x1 = self.backbone(x1)
        x2 = self.backbone(x2)

        return x1, x2

    def forward(self, x1, x2):
        x1 = self.backbone(x1)
        x2 = self.backbone(x2)

        z1 = self.projector(x1)
        z2 = self.projector(x2)

        if self.box_norm:
            z1 = self.box_norm_layer(z1)
            z2 = self.box_norm_layer(z2)

        if self.train_mlp:
            return x1, x2, z1, z2
        return z1, z2


class SimCLRModel_HN(nn.Module):
    def __init__(
        self,
        backbone=resnet50(),
        projector_dim=2048,
        hidden_dim_factor=1,
        use_bn_in_projector=False,
        train_mlp=False,
        box_norm=False,
    ):
        super().__init__()
        self.backbone = backbone
        if use_bn_in_projector:
            print("use bn in projector")
            self.projector = projection_with_batchnorm(
                backbone.output_dim, out_dim=projector_dim
            )
        else:
            print("use regular projector")
            self.projector = projection_MLP(
                backbone.output_dim,
                out_dim=projector_dim,
                hidden_dim_factor=hidden_dim_factor,
            )
        self.encoder = nn.Sequential(self.backbone, self.projector)
        self.train_mlp = train_mlp
        self.box_norm = box_norm
        if self.box_norm:
            self.box_norm_layer = SoftclipLayer(n=projector_dim)

    def encode(self, x1, x2, x3):
        x1 = self.backbone(x1)
        x2 = self.backbone(x2)
        x3 = self.backbone(x3)

        return x1, x2, x3

    def forward(self, x1, x2, x3):
        x1 = self.backbone(x1)
        x2 = self.backbone(x2)
        x3 = self.backbone(x3)

        z1 = self.projector(x1)
        z2 = self.projector(x2)
        z3 = self.projector(x3)

        if self.box_norm:
            z1 = self.box_norm_layer(z1)
            z2 = self.box_norm_layer(z2)
            z3 = self.box_norm_layer(z3)

        if self.train_mlp:
            return x1, x2, z1, z2
        return z1, z2, z3
