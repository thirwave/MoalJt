import numpy as np
from utils.toolkit import split_images_labels
import os
import jittor as jt
import jittor.transform as transforms
from jittor import dataset

#jt.flags.use_cuda = 1
class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None

class iCIFAR100(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.ToTensor()
    ]
    test_trsf = [transforms.ToTensor()]
    common_trsf = [
        transforms.ImageNormalize(
            mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)
        ),
    ]

    class_order = np.arange(100).tolist()
    def download_data(self):
        data_path = "/root/autodl-tmp/jww/data/cifar-100-python"
        if os.path.exists(data_path):
            train_dataset = dataset.cifar.CIFAR100("/root/autodl-tmp/data", train=True, download=False)
            test_dataset = dataset.cifar.CIFAR100("/root/autodl-tmp/data", train=False, download=False)
        else:
            train_dataset = dataset.cifar.CIFAR100("/root/autodl-tmp/data", train=True, download=True)
            test_dataset = dataset.cifar.CIFAR100("/root/autodl-tmp/data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )

def build_transform_coda_prompt(is_train, args):
    if is_train:        
        transform = [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.ImageNormalize([0.0,0.0,0.0], [1.0,1.0,1.0]),
        ]
        return transform

    t = []
    if args["dataset"].startswith("imagenet"):
        t = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.ImageNormalize([0.0,0.0,0.0], [1.0,1.0,1.0]),
        ]
    else:
        t = [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.ImageNormalize([0.0,0.0,0.0], [1.0,1.0,1.0]),
        ]

    return t

def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3. / 4., 4. / 3.)
        
        transform = [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            transforms.Resize(size),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())
    
    # return transforms.Compose(t)
    return t

class iCIFAR224(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = False

        if args["model_name"] == "coda_prompt":
            self.train_trsf = build_transform_coda_prompt(True, args)
            self.test_trsf = build_transform_coda_prompt(False, args)
        else:
            self.train_trsf = build_transform(True, args)
            self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()
    def download_data(self):
        train_dataset = dataset.cifar.CIFAR100("/root/autodl-tmp/data/cifar224", train=True, download=True)
        test_dataset = dataset.cifar.CIFAR100("/root/autodl-tmp/data/cifar224", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )