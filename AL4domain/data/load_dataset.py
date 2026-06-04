import torch
import torchvision.transforms as T
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR100, CIFAR10

from config import *
from utils.make_imbalance import *
from torchvision.datasets import CIFAR100, CIFAR10, SVHN, ImageFolder, FashionMNIST
from PIL import Image
from torchvision import datasets, transforms
import numpy as np
from .randaugment import RandAugmentMC

# cifar10_mean = (0.4914, 0.4822, 0.4465)
# cifar10_std = (0.2023, 0.1994, 0.2010)
cifar10_mean = (0.485, 0.456, 0.406)
cifar10_std = (0.229, 0.224, 0.225)
cifar100_mean = (0.5071, 0.4867, 0.4408)
cifar100_std = (0.2675, 0.2565, 0.2761)
normal_mean = (0.5, 0.5, 0.5)
normal_std = (0.5, 0.5, 0.5)
class TransformFixMatch(object):
    def __init__(self, mean, std):
        self.weak = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(size=32,
                                  padding=int(32*0.125),
                                  padding_mode='reflect')])
        self.strong = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(size=32,
                                  padding=int(32*0.125),
                                  padding_mode='reflect'),
            RandAugmentMC(n=2, m=10)])
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)])

        self.train = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(size=32, padding=4),
        ])

    def __call__(self, x):
        weak = self.weak(x)
        strong1 = self.strong(x)
        normal = self.train(x)
        return self.normalize(normal), self.normalize(weak), self.normalize(strong1)

class MyDataset(Dataset):
    def __init__(self, dataset_name, dataset_path, train_flag=None, transf=None, args=None):
        self.dataset_name = dataset_name
        self.dataset_path = dataset_path
        self.args = args

        if args is not None:
            # random.seed(args.seed)
            # np.random.seed(args.seed)
            # torch.manual_seed(args.seed)
            torch.backends.cudnn.deterministic = True

        if self.dataset_name == "cifar10":
            self.dataset = CIFAR10(dataset_path, train=train_flag,
                                   download=False, transform=transf)
        elif self.dataset_name == "cifar100":
            self.dataset = CIFAR100(dataset_path, train=train_flag,
                                    download=False, transform=transf)

    def __getitem__(self, index):
        data, target = self.dataset[index]
        moving_prob = self.moving_prob[index]
        return data, target, index, moving_prob

    def __len__(self):
        return len(self.dataset)


def sync_dataset(labeled_set, unlabeled_set):
    unlabeled_set.dataset.data = labeled_set.dataset.data
    unlabeled_set.dataset.targets = labeled_set.dataset.targets
    return unlabeled_set

class CalDataset(Dataset):
    def __init__(self, filenames, labels, transform, args=None):
        self.filenames = filenames
        self.labels = labels
        self.transform = transform
        self.args = args

        if self.args is not None:
            # random.seed(args.seed)
            # np.random.seed(args.seed)
            # torch.manual_seed(args.seed)
            torch.backends.cudnn.deterministic = True
            self.moving_prob = np.zeros((NUM_TRAIN, NUM_CLASS), dtype=np.float32)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        if self.args is not None:
            image = Image.open(self.filenames[idx]).convert('RGB')
            image = self.transform(image)
            moving_prob = self.moving_prob[idx]
            return image, self.labels[idx], idx, moving_prob
        else:
            image = Image.open(self.filenames[idx]).convert('RGB')
            image = self.transform(image)
            return image, self.labels[idx], idx

class SVHNDataset(Dataset):
    def __init__(self, dataset_name, transform, args=None):
        self.dataset_name = dataset_name
        self.args = args

        if self.args is not None:
            # random.seed(args.seed)
            # np.random.seed(args.seed)
            # torch.manual_seed(args.seed)
            torch.backends.cudnn.deterministic = True

            self.moving_prob = np.zeros((NUM_TRAIN, NUM_CLASS), dtype=np.float32)
        DATA_DIR = '/home/data/jiww/wan/Tidal-torch/data/svhn'
        self.dataset = SVHN(root=DATA_DIR, split='train', transform=transform, download=False)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if self.args is not None:
            data, target = self.dataset[idx]
            moving_prob = self.moving_prob[idx]
            return data, target, idx, moving_prob
        else:
            data, target = self.dataset[idx]
            return data, target, idx

def imagenet_transformer():
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


class ImageNet(Dataset):
    def __init__(self, path, transform, args=None):
        self.imagenet = datasets.ImageFolder(root=path, transform=transform)
        self.args = args
        if self.args is not None:
            # random.seed(args.seed)
            # np.random.seed(args.seed)
            # torch.manual_seed(args.seed)
            torch.backends.cudnn.deterministic = True
            self.moving_prob = np.zeros((NUM_TRAIN, NUM_CLASS), dtype=np.float32)

    def __getitem__(self, index):
        if self.args is not None:
            if isinstance(index, np.float64):
                index = index.astype(np.int64)
            data, target = self.imagenet[index]
            moving_prob = self.moving_prob[index]
            return data, target, index, moving_prob
        else:
            if isinstance(index, np.float64):
                index = index.astype(np.int64)
            data, target = self.imagenet[index]
        return data, target, index

    def __len__(self):
        return len(self.imagenet)

def x_u_split(args, labels):
    label_per_class = args.initial_size// args.class_num
    labels = np.array(labels)
    labeled_idx = []
    # unlabeled data: all data (https://github.com/kekmodel/FixMatch-pytorch/issues/10)
    all_idx = np.array(range(len(labels)))
    for i in range(args.class_num):
        idx = np.where(labels == i)[0]
        idx = np.random.choice(idx, label_per_class, False)
        labeled_idx.extend(idx)
    labeled_idx = np.array(labeled_idx)
    assert len(labeled_idx) == args.initial_size
    np.random.shuffle(labeled_idx)
    unlabeled_idx = [x for x in all_idx if x not in labeled_idx]
    # unlabeled_idx = np.array(unlabeled_idx)
    return list(labeled_idx), unlabeled_idx

# Data
def load_dataset(args):
    dataset = args.dataset

    # random.seed(args.seed)
    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    if dataset == 'cifar10' or dataset =='cifar100':
        train_transform = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(size=32, padding=4),
            T.ToTensor(),
            T.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
            # T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)) # CIFAR-100
        ])

        test_transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
            # T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)) # CIFAR-100
        ])

    if dataset == 'cifar10':
        data_train = MyDataset(dataset, train_flag=True, transf=train_transform, args=args)
        if args.auxiliary =='semi':
            data_unlabeled = MyDataset(dataset, train_flag=True,
                                       transf=TransformFixMatch(mean=cifar10_mean, std=cifar10_std), args=args)
        else:
            data_unlabeled = MyDataset(dataset, train_flag=True, transf=test_transform, args=args)

        data_unlabeled = sync_dataset(data_train, data_unlabeled)
        if args.auxiliary == 'semi':
            train_labeled_idxs, train_unlabeled_idxs = x_u_split(args, data_train.dataset.targets)
        data_test = CIFAR10('/home/data/jiww/wan/Tidal-torch/data', train=False, download=False, transform=test_transform)
        NO_CLASSES = 10
        NUM_TRAIN = len(data_train)
        no_train = NUM_TRAIN

    elif dataset == 'cifar100':
        data_train = MyDataset(dataset, train_flag=True, transf=train_transform, args=args)
        if args.auxiliary == 'semi':
            data_unlabeled = MyDataset(dataset, train_flag=True, transf=TransformFixMatch(mean=cifar100_mean, std=cifar100_std), args=args)
        else:
            data_unlabeled = MyDataset(dataset, train_flag=True, transf=test_transform, args=args)
        data_unlabeled = sync_dataset(data_train, data_unlabeled)
        if args.auxiliary == 'semi':
            train_labeled_idxs, train_unlabeled_idxs = x_u_split(args, data_train.dataset.targets)
        data_test = CIFAR100('/home/data/jiww/wan/Tidal-torch/data', train=False, download=False, transform=test_transform)
        NO_CLASSES = 100
        NUM_TRAIN = len(data_train)
        no_train = NUM_TRAIN

    elif dataset == 'svhn':
        train_transform = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(size=32, padding=4),
            T.ToTensor(),
            T.Normalize([0.4310, 0.4302, 0.4463], [0.1965, 0.1984, 0.1992])
        ])
        test_transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.4310, 0.4302, 0.4463], [0.1965, 0.1984, 0.1992])
        ])
        DATA_DIR = '/home/data/jiww/wan/Tidal-torch/data/svhn'
        data_train = SVHNDataset(dataset, transform=train_transform, args=args)
        data_unlabeled = SVHNDataset(dataset, transform=test_transform, args=args)
        data_test = SVHN(root=DATA_DIR, split='test', transform=test_transform, download=False)
        NO_CLASSES = 10
        NUM_TRAIN = len(data_train)
        no_train = NUM_TRAIN

    elif dataset == 'caltech101':
        train_transform = T.Compose(
            [
                T.Resize((256, 256)),
                T.CenterCrop(224),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize([0.5020, 0.5020, 0.5020], [1.0, 1.0, 1.0])
            ])
        test_transform = T.Compose(
            [
                T.Resize((256, 256)),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize([0.5020, 0.5020, 0.5020], [1.0, 1.0, 1.0])
            ])

        ratio = [0.9, 0.1]
        dataset = ImageFolder('/home/data/jiww/wan/Tidal-torch/data/101_ObjectCategories')
        character = [[] for i in range(len(dataset.classes))]
        for x, y in dataset.imgs:  # .samples:    use .imgs for torchvision 0.2.0, and .samples for 0.4.2
            # if y != 0:     # remove the Background class, will incur cuda issue
            character[y].append(x)
        del character[0]  # use this to remove the Background class

        train_inputs, val_inputs, test_inputs = [], [], []
        train_labels, val_labels, test_labels = [], [], []
        for i, data in enumerate(character):
            num_sample_train = int(len(data) * ratio[0])
            num_sample_val = len(data) - num_sample_train
            index = list(range(len(data)))
            random.shuffle(index)
            train_index = index[:num_sample_train]
            val_index = index[num_sample_train:num_sample_train + num_sample_val]
            for x in train_index:
                train_inputs.append(str(data[x]))
                train_labels.append(i)
            for x in val_index:
                val_inputs.append(str(data[x]))
                val_labels.append(i)

        # from utils.custom_dataset import MyDataset

        data_train = CalDataset(train_inputs, train_labels, transform=train_transform, args=args)
        data_unlabeled = CalDataset(train_inputs, train_labels, transform=train_transform, args=args)
        data_test = CalDataset(val_inputs, val_labels, transform=test_transform)
        NO_CLASSES = 101
        NUM_TRAIN = 7766
        no_train = NUM_TRAIN

    elif args.dataset == 'imagenet100' :
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
        ])
        data_test = datasets.ImageFolder('/home/data/jiww/wan/data/imagenet100/test', transform=transform)
        data_train = ImageNet('/home/data/jiww/wan/data/imagenet100/train', transform=transform, args=args)
        data_unlabeled = ImageNet('/home/data/jiww/wan/data/imagenet100/train', transform=transform, args=args)
        NUM_TRAIN = len(data_train)
        NO_CLASSES = 100
        no_train = NUM_TRAIN

    elif args.dataset == 'imagenet':
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        data_test = datasets.ImageFolder('/home/data/watj/data/imagenet/val', transform=transform)
        data_train = ImageNet('/home/data/watj/data/imagenet/train', transform=transform, args=args)
        data_unlabeled = ImageNet('/home/data/watj/data/imagenet/train', transform=transform, args=args)


        # args.num_val = 128120
        NUM_TRAIN = len(data_train)
        NO_CLASSES = 1000
        no_train = NUM_TRAIN

    if args.auxiliary == 'semi':
        return data_train, data_unlabeled, data_test, NO_CLASSES, no_train, train_labeled_idxs, train_unlabeled_idxs
    else:
        return data_train, data_unlabeled, data_test, NO_CLASSES, no_train
