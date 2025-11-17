import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np

from simclr_aug import (
    SimCLRTransform,
    SimCLRTransformSingle,
    SimCLRTransform_custom,
    SimCLRTransform_custom_no_crop,
    SimCLRTransformOnlyCrop,
)
from models import SimCLRModel
from utils import get_backbone, LR_Scheduler
from cifar_resnet_1 import resnet50, resnet18
from arguments import get_args

from linear_eval import main as linear_eval
from datetime import datetime
import time
import random


class SimCLRLoss_w_Gamma:
    def __init__(
        self,
        batch_size,
        world_size=1,
        gpu="cuda",
        gamma=torch.Tensor([1.0]),
        normalize=True,
    ):
        self.world_size = 1
        self.gamma = gamma
        self.gamma_activation = (
            torch.nn.functional.softplus
        )  # lambda x: x#torch.nn.functional.softplus #lambda x : x ** 2
        print("activation: ", self.gamma_activation)

        self.mask = self.mask_correlated_samples(batch_size, world_size).to(gpu)
        self.criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        self.normalize = normalize

        self.print_once = 1

    def mask_correlated_samples(self, batch_size, world_size):
        N = batch_size * world_size
        mask = np.ones((N, N))
        mask -= np.diag(np.ones(N - 1), 1)
        mask[-1][0] = 0
        mask = mask.astype("bool")
        return torch.Tensor(mask).bool()

    @property
    def effective_gamma(self):
        return self.gamma_activation(self.gamma)

    def loss(self, z1_rec, z2_con_z1_rec, z3_rec):
        """
        We do not sample negative examples explicitly.
        Instead, given a positive pair, similar to (Chen et al., 2017), we treat the other 2(N − 1) augmented examples within a minibatch as negative examples.
        """
        batch_size = z1_rec.size(0)
        N = 2 * batch_size * self.world_size

        if self.normalize:
            z1_rec = z1_rec / torch.norm(z1_rec, p=2, dim=-1, keepdim=True)
            z2_con_z1_rec = z2_con_z1_rec / torch.norm(
                z2_con_z1_rec, p=2, dim=-1, keepdim=True
            )
            z3_rec = z3_rec / torch.norm(z3_rec, p=2, dim=-1, keepdim=True)

        def get_neg_term(
            z_a: torch.Tensor, z_b: torch.Tensor, gamma_factor
        ) -> torch.Tensor:
            z_b = torch.roll(z_b, 1, 0)
            partial_a = torch.einsum("ij,ij -> i", z_a, gamma_factor * z_a)
            partial_b = torch.einsum("ij,ij -> i", z_b, gamma_factor * z_b)
            neg = (
                -partial_a.unsqueeze(1) / 2
                - partial_b.unsqueeze(0) / 2
                + torch.einsum("ij,kj -> ik", z_a, gamma_factor * z_b)
            )

            # Remove pairs of identical samples
            neg = neg[self.mask].reshape(len(z_a), -1)

            return neg

        gamma = self.gamma_activation(self.gamma)

        neg_cross = get_neg_term(z1_rec, z2_con_z1_rec, gamma)

        neg = torch.cat(
            (
                torch.cat((get_neg_term(z1_rec, z1_rec, gamma), neg_cross), 1),
                torch.cat(
                    (get_neg_term(z2_con_z1_rec, z2_con_z1_rec, gamma), neg_cross), 1
                ),
            ),
            dim=0,
        )

        diff_z1_rec_z2_con_z1_rec = z1_rec - z2_con_z1_rec
        pos = (
            -torch.einsum(
                "ij,ij -> i",
                diff_z1_rec_z2_con_z1_rec,
                gamma * diff_z1_rec_z2_con_z1_rec,
            )
            / 2
        )

        pos = torch.cat((pos, pos), dim=0).reshape(N, 1)

        neg_and_pos = torch.cat((neg, pos), dim=1)
        loss_neg = torch.logsumexp(neg_and_pos, dim=1)  # - np.log(z1_rec.shape[0])

        loss_pos = -pos

        loss = loss_pos + loss_neg
        loss_mean = torch.mean(loss)

        loss_pos_mean, loss_neg_mean = torch.mean(loss_pos), torch.mean(loss_neg)

        return loss_mean


def main(args):
    device = "cuda"

    # with open(args.param_file) as file:
    #     lines = [line.rstrip() for line in file]
    # id_ = args.process_id
    # line = lines[id_]
    # l_ = line.split(" ")
    # args.wd_gamma =  float(l_[1])
    # args.train_gamma = int(l_[2])
    # args.ckpt_dir = l_[3]

    if args.use_nns_as_positives > 0:
        train_dataset = CIFAR10(
            "./data/",
            train=True,
            transform=SimCLRTransformSingle(s=args.augmentation_strength),
            download=False,
            number_of_nns=args.use_nns_as_positives,
            indices_file="indices_20NNs_dreamsim/indices_10_nns_same_label.npy",
        )  #'indices_20NNs_dreamsim/indices_20_nns.npy')
    else:
        use_grayscale = True if args.use_grayscale > 0 else False
        if args.use_custom_color > 0:
            print("use custom color transform")
            train_dataset = torchvision.datasets.CIFAR10(
                "./data/",
                train=True,
                transform=SimCLRTransform_custom(
                    s=args.augmentation_strength, grayscale_option=args.grayscale_option
                ),
                download=True,
            )
        elif args.use_custom_color_no_crop > 0:
            print("use custom color transform, no crop")
            train_dataset = torchvision.datasets.CIFAR10(
                "./data/",
                train=True,
                transform=SimCLRTransform_custom_no_crop(
                    s=args.augmentation_strength, use_grayscale=use_grayscale
                ),
                download=True,
            )
        elif args.use_only_crop > 0:
            print("use only crop")
            train_dataset = torchvision.datasets.CIFAR10(
                "./data/",
                train=True,
                transform=SimCLRTransformOnlyCrop(),
                download=True,
            )
        else:
            if args.use_cifar100:
                print("concatenate cifar10 with cifar100 for training")
                dset1 = torchvision.datasets.CIFAR10(
                    "./data/",
                    train=True,
                    transform=SimCLRTransform(
                        s=args.augmentation_strength, use_grayscale=use_grayscale
                    ),
                    download=True,
                )
                dset2 = torchvision.datasets.CIFAR100(
                    "./data/",
                    train=True,
                    transform=SimCLRTransform(
                        s=args.augmentation_strength, use_grayscale=use_grayscale
                    ),
                    download=True,
                )
                train_dataset = torch.utils.data.ConcatDataset([dset1, dset2])

            else:
                print("use regular transform")
                train_dataset = torchvision.datasets.CIFAR10(
                    "./data/",
                    train=True,
                    transform=SimCLRTransform(
                        s=args.augmentation_strength, use_grayscale=use_grayscale
                    ),
                    download=True,
                )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=args.batchsize,
        num_workers=8,
        drop_last=True,
    )
    print("len dataset: ", len(train_dataset))

    scaler = torch.cuda.amp.GradScaler()

    if args.use_linear_encoder > 0:
        model = Model_linear(projector_dim=args.projector_dim)
    else:
        model = SimCLRModel(
            get_backbone(args.backbone),
            projector_dim=args.projector_dim,
            use_bn_in_projector=args.use_bn_in_projector,
            box_norm=args.box_norm,
        )
    print(model)
    model = torch.nn.DataParallel(model).to(device)

    if len(args.resume) > 1:
        state_dict = torch.load(args.resume)
        model.load_state_dict(state_dict["state_dict"])
        print("resumed model")

    if args.gamma > 0 and args.train_gamma < 0:
        if args.gamma_init_fixed == 0:
            gamma_init = [args.gamma] * args.projector_dim

    elif args.gamma > 0 and args.train_gamma > 0:
        if args.gamma_init_fixed == 0:
            gamma_init = torch.randn(args.projector_dim) * args.randn_factor
        elif args.gamma_init_fixed == 1:
            gamma_init = [args.gamma] * args.projector_dim
        elif args.gamma_init_fixed == 2:
            gamma_init = [3.3] * int(args.projector_dim / 2) + [1.4] * int(
                args.projector_dim / 2
            )
        elif args.gamma_init_fixed == 3:
            gamma_init = torch.randn(args.projector_dim) + 0.5
        elif args.gamma_init_fixed == 4:
            gamma_init = torch.rand(args.projector_dim) + 1
        elif args.gamma_init_fixed == 5:
            gamma_init = torch.rand(args.projector_dim) * 10 + 1
        elif args.gamma_init_fixed == 6:
            gamma_init = torch.randn(args.projector_dim) * 10 + 0.5
    else:
        gamma_init = list(np.sqrt(np.arange(args.projector_dim) + 1))
    gamma = torch.Tensor(gamma_init).to(device)

    if args.train_gamma > 0:
        gamma = gamma.requires_grad_()
    print("gamma at init: ", gamma)

    if args.use_adam:
        # if args.use_linear_encoder > 0 or args.use_adam:
        if args.use_linear_encoder > 0:
            optimizer = torch.optim.Adam(
                [
                    {"params": model.module.parameters()},
                    {"params": gamma, "lr": args.gamma_lr_factor * args.lr},
                ],
                lr=args.lr,
            )
            print("using learning rate: ", args.lr)
        else:
            optimizer = torch.optim.Adam(
                [
                    {"params": model.module.backbone.parameters()},
                    {
                        "params": model.module.projector.parameters(),
                        "weight_decay": args.weight_decay_proj,
                    },
                    {"params": gamma, "lr": args.gamma_lr_factor * args.lr},
                ],
                lr=args.lr,
            )
            print("using learning rate: ", args.lr)

        # optimizer = torch.optim.SGD([{'params': model.module.parameters()},
        #                             {'params': gamma, "weight_decay": 0.0, 'lr': args.gamma_lr_factor * args.lr*args.batchsize/256}
        #                            ], lr=args.lr*args.batchsize/256, momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        if args.optimizer == "SGD":
            print("use SGD-M")
            optimizer = torch.optim.SGD(
                [
                    {"params": model.module.backbone.parameters()},
                    {
                        "params": model.module.projector.parameters(),
                        "weight_decay": args.weight_decay_proj,
                    },
                    {
                        "params": gamma,
                        "weight_decay": args.wd_gamma,
                        "lr": args.gamma_lr_factor * args.batchsize / 256,
                    },
                ],
                lr=args.lr * args.batchsize / 256,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
            )
        else:
            print("use LARS")
            optimizer = LARS(
                [
                    {"params": model.module.backbone.parameters()},
                    {
                        "params": model.module.projector.parameters()
                    },  # , "weight_decay": args.weight_decay_proj},
                    {"params": gamma},
                ],
                lr=args.lr * args.batchsize / 256,
            )
        print("using learning rate: ", args.lr * args.batchsize / 256)

    for param_group in optimizer.param_groups:
        print("param group len", len(param_group["params"]))

    if not args.disable_lr_scheduling:
        lr_scheduler = LR_Scheduler(
            optimizer=optimizer,
            warmup_lr=args.warmup_lr * args.batchsize / 256,
            num_epochs=args.epochs,
            base_lr=args.lr * args.batchsize / 256,
            final_lr=args.final_lr * args.batchsize / 256,
            iter_per_epoch=len(train_loader),
            gamma_lr_factor=args.gamma_lr_factor,
        )
        print("use lr scheduling")

    # Start training
    start_epoch = 0
    global_progress = range(start_epoch, args.epochs)

    # if args.use_extendedsphere_loss:
    #     loss_fn = ExtendedSimCLRLoss(gamma=gamma, normalize=True, use_quadr_act=args.use_quadr_act)
    # elif args.use_ssl_simclr_loss:
    #     loss_fn = SimCLRLoss(batch_size=args.batchsize)
    # elif args.use_NT_XentLoss_loss:
    #     print('use xent')
    #     loss_fn = NT_XentLoss()
    # elif args.use_tri_CL:
    #     loss_fn = SimCLRLoss_w_GammaTriCL(batch_size=args.batchsize, gamma=gamma, cat_neg_pos=args.cat_neg_pos, eps_loss=args.eps_loss)
    # elif args.train_w_supcon_loss:
    #     loss_fn = SupConLoss()
    # else:
    print("use simclrloss_w_gamma")
    normalize = False
    if args.normalize > 0:
        normalize = True
    print("normalize: ", normalize)
    loss_fn = SimCLRLoss_w_Gamma(
        batch_size=args.batchsize, gamma=gamma, normalize=normalize
    )
    if args.additive_loss_parameter > 0:
        loss_fn_2 = SimCLRLoss_w_Gamma(
            batch_size=args.batchsize,
            gamma=gamma,
            cat_neg_pos=args.cat_neg_pos,
            eps_loss=0.0,
        )

    print(loss_fn)
    g_values_all = list()
    save_once = True
    for epoch in global_progress:
        print(epoch)
        model.train()
        start = time.time()
        local_progress = train_loader
        for idx, ((images1, images2), labels) in enumerate(local_progress):
            model.zero_grad()
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                z1, z2 = model.forward(
                    images1.to(device, non_blocking=True),
                    images2.to(device, non_blocking=True),
                )
                z3 = torch.roll(z1, 1, 0)

                #                 if args.train_w_supcon_loss:
                #                     B, D = z1.shape[0], z1.shape[1]

                #                     z1 = nn.functional.normalize(z1)
                #                     z2 = nn.functional.normalize(z2)

                #                     z1 = z1.view(B,1,D)
                #                     z2 = z2.view(B,1,D)
                #                     features = torch.cat((z1,z2), dim=1)

                #                     loss_mean  = loss_fn(features, labels=labels.to(device, non_blocking=True))
                #                 else:
                #                     try:
                #                         loss_mean, dec_loss = loss_fn.loss(z1, z2, z3)
                #                     except:
                loss_mean = loss_fn.loss(z1, z2, z3)

                # if args.additive_loss_parameter > 0:
                #     loss_mean2 = loss_fn_2.loss(z1, z2, z3)
                #     loss_mean = loss_mean + loss_mean2

            #                 if save_once:
            #                     images_both = dict()
            #                     images_both['im1'] = images1[:20].cpu().data.numpy()
            #                     images_both['im2'] = images2[:20].cpu().data.numpy()

            #                     np.save(args.ckpt_dir+'/images.npy', images_both)
            #                     save_once = False

            scaler.scale(loss_mean).backward()
            scaler.step(optimizer)
            scaler.update()

            if not args.disable_lr_scheduling:
                lr_scheduler.step()

            if idx % 25 == 0:
                print("loss: ", loss_mean.item())
        #                 try:
        #                     print('dec_loss: ', dec_loss.item())
        #                 except:
        #                     pass

        end = time.time()
        print("time for one epoch: ", end - start)

        if epoch % 10 == 0:
            if args.use_quadr_act > 0:
                g_values = list((gamma**2).cpu().detach().numpy())
            else:
                g_values = list(
                    torch.nn.functional.softplus(gamma).cpu().detach().numpy()
                )
            g_values_all.append(g_values)
            np.save(args.ckpt_dir + "/gammas.npy", g_values_all)

        if epoch % 200 == 0:
            # Save checkpoint
            fname = f"{args.name}_" + str(epoch) + ".pth"
            model_path = os.path.join(args.ckpt_dir, fname)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                model_path,
            )
            print(f"Model saved to {model_path}")

    # Save checkpoint
    model_path = os.path.join(
        args.ckpt_dir, f"{args.name}_{datetime.now().strftime('%m%d%H%M%S')}.pth"
    )  # datetime.now().strftime('%Y%m%d_%H%M%S')
    torch.save(
        {
            "epoch": epoch + 1,
            "state_dict": model.module.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        model_path,
    )
    print(f"Model saved to {model_path}")

    with open(os.path.join(args.ckpt_dir, f"checkpoint_path.txt"), "w+") as f:
        f.write(f"{model_path}")

    if not args.no_linear_eval:
        args.eval_from = model_path
        linear_eval(args)

        args.train_readout_with_projector = True
        linear_eval(args)


if __name__ == "__main__":
    args = get_args()
    print(args)
    main(args=args)
