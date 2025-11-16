from torchvision import transforms
from PIL import Image

import torchvision.transforms as T
try:
    from torchvision.transforms import GaussianBlur
except ImportError:
    from .gaussian_blur import GaussianBlur
    T.GaussianBlur = GaussianBlur
    

imagenet_norm =  [[0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]] #[[0.485, 0.456, 0.406],[0.229, 0.224, 0.225]]

class TransformEval():
    def __init__(self, train, normalize=imagenet_norm, resize_for_eval=0.08):
        if train == True:

            #A1
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(32, scale=(resize_for_eval, 1.0), ratio=(3.0/4.0,4.0/3.0), interpolation=Image.BICUBIC), #0.08
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*normalize)
            ])
        else:
            #A2
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(*normalize)
            ])
                
    def __call__(self, x):
        return self.transform(x)

    
class TransformEvalSimCLRaug():
    def __init__(self, mean_std=imagenet_norm, resize_for_eval=0.08, s=0.5):

               #A3
            self.transform = T.Compose([
                T.RandomResizedCrop(32, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([GaussianBlur()], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])

                
    def __call__(self, x):
        return self.transform(x)
    
    
class TransformEval2():
    def __init__(self, train, normalize=imagenet_norm, resize_for_eval=0.08, s=0.5, mean_std=imagenet_norm,):
        if train == True:

            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(32, scale=(resize_for_eval, 1.0), ratio=(3.0/4.0,4.0/3.0), interpolation=Image.BICUBIC), #0.08
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*normalize)
            ])
        else:
            self.transform = T.Compose([
                T.RandomResizedCrop(32, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([GaussianBlur()], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])

    def __call__(self, x):
        return self.transform(x)
    
    
class TransformEval3():
    def __init__(self, train, normalize=imagenet_norm, resize_for_eval=0.08, mean_std=imagenet_norm, s=0.5):
        if train == True:

            self.transform = T.Compose([
                T.RandomResizedCrop(32, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([GaussianBlur()], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(*normalize)
            ])
                
    def __call__(self, x):
        return self.transform(x)
