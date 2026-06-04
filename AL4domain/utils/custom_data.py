import os
import cv2
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import albumentations as A
import scipy.ndimage as ndimage
import torchvision.transforms as T
from albumentations.pytorch import ToTensorV2

from PIL import Image
from torch.utils.data import Dataset, DataLoader


# define heavy augmentations
def get_training_augmentation(dim):
    train_transform = [
        A.Resize(dim, dim),
        A.HorizontalFlip(),
        A.VerticalFlip(),
        A.GaussianBlur(),
        A.RandomRotate90(),
        A.RandomBrightnessContrast(),
        # A.ShiftScaleRotate(border_mode=cv2.BORDER_REFLECT_101),
        A.ShiftScaleRotate(),
        A.PadIfNeeded(min_height=dim, min_width=dim, always_apply=True),
        A.Normalize(),
        ToTensorV2(),
    ]

    return A.Compose(train_transform)


def get_validation_augmentation(dim):
    test_transform = [
        A.Resize(dim, dim),
        A.PadIfNeeded(min_height=dim, min_width=dim, always_apply=True, border_mode=0, value=0),
        A.Normalize(),
        ToTensorV2(),
    ]

    return A.Compose(test_transform)


class CustomDataset(Dataset):
    def __init__(self, img_list, dim=256, data_type='train'):
        self.images = img_list
        self.masks = [item.replace('.jpg', '.png') for item in self.images]
        self.aug = get_training_augmentation(dim) if data_type == 'train' else get_validation_augmentation(dim)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = cv2.imread(self.images[i])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.masks[i], cv2.IMREAD_GRAYSCALE)

        augmented = self.aug(image=image, mask=mask)
        image, mask = augmented['image'].float(), augmented['mask'].long()

        return image, mask


class CustomDatasetVideo(Dataset):
    def __init__(self, img_list):
        self.images = img_list
        self.masks = [item.replace('.jpg', '.png') for item in self.images]

        self.aug = A.Compose([
            A.Normalize(),
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = cv2.imread(self.images[i])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.masks[i], cv2.IMREAD_GRAYSCALE)

        augmented = self.aug(image=image, mask=mask)
        image, mask = augmented['image'].float(), augmented['mask'].long()

        return image, mask
