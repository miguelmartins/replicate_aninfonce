import os
import torch
import torch.nn as nn
import torch.nn.functional as F 
import torchvision
import numpy as np

from simclr_aug import SimCLRTransform
from eval_aug import TransformEval, TransformEvalSimCLRaug, TransformEval2, TransformEval3
from models import SimCLRModel
from utils import get_backbone, LR_Scheduler
from cifar_resnet_1 import resnet50, resnet18
from arguments import get_args

#from linear_eval import main as linear_eval
from datetime import datetime
import time
#from main_cifar import Model_linear


class Model_linear(torch.nn.Module):
    def __init__(self, projector_dim=10):
        super().__init__()
        self.n = projector_dim
        self.backbone = nn.Sequential(
            torch.nn.Linear(3072, 4000),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(4000, 400),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(400, 400),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(400, 400),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(400, 400),
            #torch.nn.LeakyReLU(),
            #torch.nn.Linear(400, self.n),
        )
        self.projector = nn.Sequential(
            torch.nn.Linear(400, 400),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(400, self.n),
        )
        self.backbone.output_dim = 400
        self.encoder = nn.Sequential(
            self.backbone,
            self.projector
        )
    def forward(self, x1, x2):
        
        x1, x2 = x1.view(-1, 3072), x2.view(-1, 3072)
        x1, x2 = self.backbone(x1), self.backbone(x2)
        x1, x2 = self.projector(x1), self.projector(x2)

        return x1, x2

class Model_nonlinear(torch.nn.Module):
    def __init__(self, in_features=512, num_classes=10):
        super().__init__()
        self.n = num_classes
        self.net = nn.Sequential(
            torch.nn.BatchNorm1d(in_features),
            torch.nn.Linear(in_features, in_features),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(in_features),
            torch.nn.Linear(in_features, in_features),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features, self.n),
        )
  
    def forward(self, x):
        
        x = self.net(x)

        return x


def main(args):
    print(args)
    device = 'cuda'
    args.device = device

    train_dataset_no_aug = torchvision.datasets.CIFAR10('./data/', train=True, transform=TransformEval(train=True), download=True)
    test_dataset_no_aug = torchvision.datasets.CIFAR10('./data/', train=False, transform=TransformEval(train=False), download=True)
    
    #train_dataset_no_aug = torchvision.datasets.CIFAR10('./data/', train=True, transform=TransformEval3(True), download=True)
    #test_dataset_no_aug = torchvision.datasets.CIFAR10('./data/', train=False, transform=TransformEval3(False), download=True)

    train_loader = torch.utils.data.DataLoader(train_dataset_no_aug, shuffle=True, batch_size=args.batchsize_eval, num_workers=8)
    test_loader = torch.utils.data.DataLoader(test_dataset_no_aug, shuffle=False, batch_size=args.batchsize_eval, num_workers=8)
    
    if args.use_linear_encoder > 0:
        model = Model_linear(projector_dim=args.projector_dim)
    else:
        model = SimCLRModel(get_backbone(args.backbone), projector_dim=args.projector_dim, use_bn_in_projector=args.use_bn_in_projector)
    assert args.eval_from is not None
    save_dict = torch.load(args.eval_from)
   # model = torch.nn.DataParallel(model).cuda()
    
    msg = model.load_state_dict(save_dict['state_dict'], strict=True)
    print(msg)
    model.eval()

    if args.non_linear_eval_readout > 0:
        classifier = Model_nonlinear(in_features=args.projector_dim, num_classes=10).to(args.device)
    else:
        if args.train_readout_with_projector:
            bn1 = nn.BatchNorm1d(args.projector_dim)
            classifier = nn.Linear(in_features=args.projector_dim, out_features=10, bias=True).to(args.device)
        else:
            bn1 = nn.BatchNorm1d(model.backbone.output_dim)
            classifier = nn.Linear(in_features=model.backbone.output_dim, out_features=10, bias=True).to(args.device)
    #classifier = nn.Sequential(bn1, classifier)
    print(classifier)
    
    out_features = 2
    
    

    model = torch.nn.DataParallel(model).cuda()
    classifier = torch.nn.DataParallel(classifier).cuda()
    
    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr_eval*args.batchsize_eval/256, weight_decay=1e-6)
    #optimizer = torch.optim.SGD(classifier.parameters(), lr=args.lr_eval*args.batchsize_eval/256, momentum=0.9, weight_decay=0.0)
    lr_scheduler = LR_Scheduler(
        optimizer,
        warmup_lr=args.warmup_lr*args.batchsize_eval/256, 
        num_epochs=args.eval_num_epochs, base_lr=args.lr_eval*args.batchsize_eval/256, final_lr=0, 
        iter_per_epoch=len(train_loader),
    )

    global_progress = range(0, args.eval_num_epochs)
    for epoch in global_progress:

        model.eval()
        classifier.train()
        
        train_acc = 0
        for idx, (images, labels) in enumerate(train_loader):

            if args.use_linear_encoder > 0: 
                images = images.view(-1, 3072)
            classifier.zero_grad()
            with torch.no_grad():
                if args.train_readout_with_projector:
                    feature = model.module.encoder(images.to(args.device))
                else:
                    feature = model.module.backbone(images.to(args.device))
            
            preds = classifier(feature)
            correct = (preds.argmax(dim=1) == labels.to(args.device)).sum().item()
            
            train_acc += correct

            loss = F.cross_entropy(preds, labels.to(args.device))
            
            loss.backward()
            optimizer.step()
            lr = lr_scheduler.step()

        print("loss: ", loss)
        print('epoch: ', epoch, 'Train acc: ', train_acc/ len(train_loader.dataset))

    classifier.eval()
    correct, total = 0, 0
    if args.train_readout_with_projector:
        embeddings = np.zeros((0, args.projector_dim))
    else:
        embeddings = np.zeros((0, model.module.backbone.output_dim))
    for idx, (images, labels) in enumerate(test_loader):
        if args.use_linear_encoder > 0: 
            images = images.view(-1, 3072)
        with torch.no_grad():
            if args.train_readout_with_projector:
                feature = model.module.encoder(images.to(args.device))
            else:
                feature = model.module.backbone(images.to(args.device))
             
            embeddings = np.append(embeddings, feature.data.cpu().numpy(), axis=0)
            preds = classifier(feature.float()).argmax(dim=1)
            correct = (preds == labels.to(args.device)).sum().item()
            total += correct
    
    accuracy_final = total / len(test_loader.dataset)
    
    print('Accuracy final: ', accuracy_final, ', use projector: ', args.train_readout_with_projector)
    
    np.save(args.ckpt_dir + '/accuracy_use_projector_'  + str(args.train_readout_with_projector) + '.npy', accuracy_final)
    
    #embeddings = embeddings / np.linalg.norm(embeddings, axis=1).reshape(-1, 1)
    #embeddings = embeddings - np.mean(embeddings, axis=0)
    cov_A = np.cov(embeddings.T)
    _, s, _ = np.linalg.svd(cov_A)
    fname =args.ckpt_dir + '/spectrum_use_projector_'  + str(args.train_readout_with_projector) + '.npy'
    np.save(fname, s)

    fname = "linear_classifier_use_proj_"+str(args.train_readout_with_projector)+".pth"
    model_path = os.path.join(args.ckpt_dir, fname)
    torch.save({
        'state_dict':classifier.state_dict(),
    }, model_path)
    print(f"Model saved to {model_path}")
    
if __name__ == "__main__":
    main(args=get_args())
















