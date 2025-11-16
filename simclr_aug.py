import torchvision.transforms as T
try:
    from torchvision.transforms import GaussianBlur
except ImportError:
    from .gaussian_blur import GaussianBlur
    T.GaussianBlur = GaussianBlur
    
import torch
import random
imagenet_mean_std =  [[0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]] # [[0.485, 0.456, 0.406],[0.229, 0.224, 0.225]]
import numpy as np

class ColorTransformCustomGrayscale():
    def __init__(self, s=1.0, grayscale_option=0):
        self.s = s
        print("setting augmentation strength to: ", self.s)
        self.grayscale_option = grayscale_option
        print("grayscale_option: ", self.grayscale_option)
        self.rnd_gray = T.RandomGrayscale(p=0.2)
        self.totensor = T.ToTensor()
        # grayscale_option= 0: no grayscale
        #grayscale_option=1: default grayscale
        #grayscale_option=2: custom grayscale, uniform sampling
        #grayscale_option=3: custom grayscale, Gaussian sampling


    def rgb2gray(self, rgb):

        r, g, b = rgb[0,:,:], rgb[1,:,:], rgb[2,:,:]
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

        return gray.unsqueeze(0).repeat(3, 1, 1)

    def sample_grayscale_prob(self):
        if self.grayscale_option == 2:
            return random.uniform(0.0, 0.5)
        else:
            p = np.random.normal(loc=0.25, scale=0.15)
            return np.clip(p, 0, 1)

    def __call__(self, x):

        s_ = random.uniform(0.0, self.s) #set s =[0.52]
        transform = T.ColorJitter(0.8*s_,0.8*s_,0.8*s_,0.2*s_) #vary s
        x = transform(x)
        x = self.totensor(x)
        if self.grayscale_option == 1:
            x = self.rnd_gray(x)
        elif self.grayscale_option in [2,3]:    
            x_gray = self.rgb2gray(x)
            p = self.sample_grayscale_prob()
            x = (1-p)*x + p*x_gray

        return x

class SimCLRTransform_custom():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5, number_of_hns=0, grayscale_option=0):
            self.transform_base = [
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
            ]
            
            self.transform_final = [
                #T.ToTensor(),
                T.Normalize(*mean_std)
            ]
            print('use custom color')
            self.s = s
            self.grayscale_option = grayscale_option
            print("grayscale_option: ", grayscale_option)
            self.transform = [ColorTransformCustomGrayscale(s=self.s, grayscale_option=self.grayscale_option)]
            self.transform_full = T.Compose(self.transform_base + self.transform + self.transform_final)


    def __call__(self, x):

        x1 = self.transform_full(x)
        x2 = self.transform_full(x)
        
        return x1, x2
    
class SimCLRTransform_custom_no_crop():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5, number_of_hns=0, use_grayscale=True):

            self.transform_final = [
                T.ToTensor(),
                T.Normalize(*mean_std)
            ]
            print('use custom color, no crop')
            self.s = s
            self.use_grayscale = use_grayscale
            print("use grayscale: ", self.use_grayscale)

    def __call__(self, x):
        
        s_ = random.uniform(0.0, self.s)
        transform = [T.ColorJitter(0.8*s_,0.8*s_,0.8*s_,0.2*s_)]
        if self.use_grayscale:
            transform += [T.RandomGrayscale(p=0.2)],
        transform_full = T.Compose(transform + self.transform_final)
        x1 = transform_full(x)

        s_ = random.uniform(0.0, self.s)
        transform = [T.ColorJitter(0.8*s_,0.8*s_,0.8*s_,0.2*s_)]
        if self.use_grayscale:
            transform += [T.RandomGrayscale(p=0.2)],
        transform_full = T.Compose(transform + self.transform_final)
        x2 = transform_full(x)
        
        return x1, x2
    
class SimCLRTransformOnlyCrop():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5, number_of_hns=0, use_grayscale=True):

            self.transform = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])

    def __call__(self, x):
        
        x1 = self.transform(x)
        x2 = self.transform(x)
        
        return x1, x2

    
class SimCLRTransform():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5, number_of_hns=0, use_grayscale=True):

            self.crop_par = dict()
            self.crop_par[1.] = 0.08
            self.crop_par[0.5] = 0.2
            self.crop_par[0.3] = 0.4
            if use_grayscale:
                self.transform = T.Compose([
                    T.RandomResizedCrop(image_size, scale=(self.crop_par[s], 1.0)),
                    T.RandomHorizontalFlip(),
                    T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                    T.RandomGrayscale(p=0.2),
                    T.ToTensor(),
                    T.Normalize(*mean_std)
                ])
            else:
                self.transform = T.Compose([
                    T.RandomResizedCrop(image_size, scale=(self.crop_par[s], 1.0)),
                    T.RandomHorizontalFlip(),
                    T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                    T.ToTensor(),
                    T.Normalize(*mean_std)
                ])

            s_ = 0.8
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.08, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s_,0.8*s_,0.8*s_,0.2*s_)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.number_of_hns = number_of_hns

    def __call__(self, x):
        
        x1 = self.transform(x)
        x2 = self.transform(x)
        
        if self.number_of_hns > 0:
            x3 = self.transform2(x).unsqueeze(0)
            for i in range(1, self.number_of_hns):
                x3 = torch.cat((x3, self.transform2(x).unsqueeze(0)))
            
            return x1, x2, x3
        
        return x1, x2



class SimCLRTransformSingle():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

            self.crop_par = dict()
            self.crop_par[0.5] = 0.2
            self.crop_par[0.3] = 0.4
            self.transform = T.Compose([
                T.RandomResizedCrop(image_size, scale=(self.crop_par[s], 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
    def __call__(self, x):
        
        x1 = self.transform(x)
        return x1  

class SimCLRTransformDual():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

            self.transform = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                #T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                #T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
    def __call__(self, x):
        
        x1 = self.transform(x)
        x2 = self.transform(x)
        
        x3 = self.transform2(x)
        x4 = self.transform2(x)
        return x1, x2, x3, x4

class SimCLRTransformDualSeed():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

            self.transform_crop = T.RandomResizedCrop(image_size, scale=(0.2, 1.0))
            self.transform_flip = T.RandomHorizontalFlip(),
            self.transform_color = T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8)
            self.transform_grayscale = T.RandomGrayscale(p=0.2)
            
            self.transform = T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                 T.ToTensor(),
                T.Normalize(*mean_std)
            ])
        
        # fix crop seed for view-pair-1, fix color jitter seed for view pair 2.
    def __call__(self, x):
        
        x_crop = self.transform_crop(x)
        x1 = self.transform(x_crop)
        x2 = self.transform(x_crop)
        
        x_color = self.transform_color(x)
        x3 = self.transform2(x_color)
        x4 = self.transform2(x_color)

        return x1, x2, x3, x4 
    
class SimCLRTransformDualSeedWoHFlip():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

            self.transform_crop = T.RandomResizedCrop(image_size, scale=(0.2, 1.0))
            self.transform_flip = T.RandomHorizontalFlip(),
            self.transform_color = T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8)
            self.transform_grayscale = T.RandomGrayscale(p=0.2)
            
            self.transform = T.Compose([
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
        
        # fix crop seed for view-pair-1, fix color jitter seed for view pair 2.
    def __call__(self, x):
        
        x_crop = self.transform_crop(x)
        x1 = self.transform(x_crop)
        x2 = self.transform(x_crop)
        
        x_color = self.transform_color(x)
        x3 = self.transform2(x_color)
        x4 = self.transform2(x_color)

        return x1, x2, x3, x4
    
class SimCLRTransformTriple():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

            self.transform = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                #T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                #T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform3 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                #T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            
    def __call__(self, x):
        
        x1 = self.transform(x)
        x2 = self.transform(x)
        
        x3 = self.transform2(x)
        x4 = self.transform2(x)
        
        x5 = self.transform3(x)
        x6 = self.transform3(x)
        
        return x1, x2, x3, x4, x5, x6

    
    
class SimCLRTransformReUseMarginals():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

        
            self.transformNone = T.Compose([
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
        
            self.transform = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
    def __call__(self, x):
        
        x1 = self.transformNone(x)
        x2 = self.transform(x)   
        x4 = self.transform2(x)
        
        return x1, x2, x1, x4
    
    
class SimCLRTransformSymmetric():
    def __init__(self, image_size=32, mean_std=imagenet_mean_std, s=0.5):

            self.transform = T.Compose([
                #T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
            
            self.transform2 = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(),
                #T.RandomApply([T.ColorJitter(0.8*s,0.8*s,0.8*s,0.2*s)], p=0.8),
                #T.RandomGrayscale(p=0.2),
                #T.RandomApply([T.GaussianBlur(kernel_size=image_size//20*2+1, sigma=(0.1, 2.0))], p=0.5),
                # We blur the image 50% of the time using a Gaussian kernel. We randomly sample σ ∈ [0.1, 2.0], and the kernel size is set to be 10% of the image height/width.
                T.ToTensor(),
                T.Normalize(*mean_std)
            ])
    def __call__(self, x):
        
        x1 = self.transform(x)
        x2 = self.transform(x)
        
        x3 = self.transform2(x)
        x4 = self.transform2(x)
        return x1, x2, x3, x4