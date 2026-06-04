from typing import Callable

import numpy as np
from modAL.models.base import BaseLearner
from modAL.uncertainty import uncertainty_sampling
from sklearn.base import BaseEstimator
import torch
import random
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.data import DataLoader

from backbone.smpmodel import *
from torch.optim import Optimizer
import torch.nn as nn
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

"""
Classes for active learning algorithms
--------------------------------------
"""

DATASETS = '0.25'
GPUS = 1
DIM = 256
MODEL_NAME = 'unet'
RF = 0.9
LR= 3e-4
WD = 1e-5
IN_CHANNELS = 3

class CustomLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice_loss = smp.losses.DiceLoss(mode="multiclass")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, y_pred, y_true):
        return self.dice_loss(y_pred, y_true) + self.ce_loss(y_pred, y_true)


def dice(pred, target, eps=1.0):
    """
    计算每个类别的 Dice 系数，并返回平均值。
    pred: 预测的类别（预测的最大类别索引）。
    target: 真实标签类别（每个像素的类别索引）。
    """
    num_classes = pred.shape[1]
    pred = torch.argmax(pred, dim=1)

    dice_list = []
    for c in range(1, num_classes):
        # 对于每个类别，计算该类别的 Dice 系数
        pred_c = (pred == c)
        target_c = (target == c)

        intersection = torch.sum(pred_c & target_c)

        # 计算 Dice 系数
        dice_list.append((2 * intersection) / (torch.sum(pred_c) + torch.sum(target_c) + eps))

    return torch.mean(torch.tensor(dice_list))  # 返回所有类别的平均 Dice 系数


def iou(pred, target, eps=1.0):
    """
    计算每个类别的 IoU 系数，并返回平均值。
    pred: 预测的类别（预测的最大类别索引）。
    target: 真实标签类别（每个像素的类别索引）。
    """
    num_classes = pred.shape[1]
    pred = torch.argmax(pred, dim=1)

    iou_list = []
    for c in range(1, num_classes):
        # 对于每个类别，计算该类别的 IoU
        pred_c = (pred == c)
        target_c = (target == c)

        intersection = torch.sum(pred_c & target_c)
        union = torch.sum(pred_c | target_c)

        # 计算 IoU
        if union != 0:
            iou_list.append(intersection / (union + eps))

    return torch.mean(torch.tensor(iou_list))  # 返回所有类别的平均 IoU


class SegLearner(BaseLearner):
    def __init__(self,
                 estimator: BaseEstimator,
                 data_manager,
                 args,
                 query_strategy: Callable = uncertainty_sampling,
                 on_transformed: bool = False,
                 **fit_kwargs
                 ) -> None:
        # TODO: Check if given query strategy works for Deep Learning
        super().__init__(estimator, query_strategy, on_transformed, **fit_kwargs)
        print(1)
        self.model = SMPModelFactory(in_channels=IN_CHANNELS).get_model(MODEL_NAME)
        self.data_train = data_manager[0]
        self.data_test = data_manager[1]
        self.criterion = CustomLoss()

        self.args = args
        self.query_strategy = query_strategy
        indices = list(range(self.args["num_train"]))
        random.shuffle(indices)
        self.device = torch.device('cuda' if GPUS > 0 and torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.labeled_set = indices[:self.args["start"]]
        self.unlabeled_set = indices[self.args["start"]:]
        self.train_loader = DataLoader(dataset=self.data_train, batch_size=self.args["batch_size"],  # BATCH
                                  sampler=SubsetRandomSampler(self.labeled_set),
                                  pin_memory=True, num_workers=self.args["num_workers"])
        self.unlabeled_loader = DataLoader(dataset=self.data_train, batch_size=self.args["batch_size"],  # BATCH
                                  sampler=SubsetRandomSampler(self.unlabeled_set),
                                  pin_memory=True, num_workers=self.args["num_workers"])
        self.test_loader = DataLoader(self.data_test, batch_size=self.args["batch_size"],
                                      pin_memory=True, num_workers=self.args["num_workers"])

    def train_epoch(self, train_loader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        total_iou = 0
        total_dice = 0
        num_batches = 0

        for batch_idx, (x, y) in enumerate(train_loader):
            with torch.cuda.device(0):
                x, y = x.cuda(), y.cuda()

            optimizer.zero_grad()
            pd = self.model(x)
            loss = criterion(pd, y)
            loss.backward()
            optimizer.step()

            train_iou = iou(pd, y)
            train_dice = dice(pd, y)

            total_loss += loss.item()
            total_iou += train_iou.item()
            total_dice += train_dice.item()
            num_batches += 1

        return {
            'train_loss': total_loss / num_batches,
            'train_iou': total_iou / num_batches,
            'train_dice': total_dice / num_batches
        }

    def test(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        total_iou = 0
        total_dice = 0
        num_batches = 0

        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(val_loader):
                with torch.cuda.device(0):
                    x, y = x.cuda(), y.cuda()

                pd = self.model(x)
                loss = criterion(pd, y)
                val_iou = iou(pd, y)
                val_dice = dice(pd, y)

                total_loss += loss.item()
                total_iou += val_iou.item()
                total_dice += val_dice.item()
                num_batches += 1

        return {
            'val_loss': total_loss / num_batches,
            'val_iou': total_iou / num_batches,
            'val_dice': total_dice / num_batches
        }


    def teach(self, warm_start: bool = True, bootstrap: bool = False,**fit_kwargs) -> None:
        # 设置优化器和学习率调度器
        optimizer = torch.optim.Adam(self.model.parameters(), lr=LR, weight_decay=WD)
        scheduler = ReduceLROnPlateau(optimizer, factor=RF, mode='max', patience=2, min_lr=0)



        print(f"Starting training for {self.args['epoch_num']} epochs...")
        print(f"Training on {len(self.labeled_set)} labeled samples")

        # 训练循环
        for epoch in range(self.args["epoch_num"]):
            print(f"\nEpoch {epoch + 1}/{self.args['epoch_num']}")

            # 训练
            train_metrics = self.train_epoch(self.train_loader, optimizer, self.criterion)

            # 验证
            val_metrics = self.test(self.test_loader, self.criterion)

            # 更新学习率
            scheduler.step(val_metrics['val_loss'])

    def fit(self,bootstrap: bool = False, **fit_kwargs) -> None:
        print("fit")

    def predict(self, data_loader):
        """进行预测"""
        self.model.eval()
        predictions = []
        labels = []

        with torch.no_grad():
            for batch_idx, (x, lbl) in enumerate(data_loader):
                with torch.cuda.device(0):
                    x = x.cuda()

                pred = self.model(x)
                predictions.append(pred.cpu())
                labels.append(lbl)

        return torch.cat(predictions, dim=0), torch.cat(labels, dim=0)

    def query(self, X_pool, *query_args, idx=None):
        predictions, _ = self.predict(self.unlabeled_loader)

        if isinstance(predictions, list):
            predictions = torch.tensor(predictions)
        probs = torch.softmax(predictions, dim=1)  # 形状: [B, C, H, W]
        if probs.shape[1] == 2:  # 二分类
            # 前景概率
            foreground_prob = probs[:, 1, :, :]  # 形状: [B, H, W]
            # 背景概率
            background_prob = probs[:, 0, :, :]  # 形状: [B, H, W]

            # 计算margin = |P(前景) - P(背景)|
            margin = torch.abs(foreground_prob - background_prob)  # 形状: [B, H, W]

            # 不确定性 = 1 - margin (margin越小，不确定性越大)
            uncertainty = 1.0 - margin  # 形状: [B, H, W]

        batch_uncertainty = uncertainty.mean(dim=(1, 2))

        args = np.argsort(batch_uncertainty.cpu().numpy())

        query_idx = args[-self.args["query_number"]:]
        add_idx = torch.tensor(self.unlabeled_set)[query_idx].numpy()

        self.labeled_set += list(add_idx)

        self.unlabeled_set = [i for i in range(self.args["num_train"]) if i not in self.labeled_set]
        print(len(self.labeled_set), min(self.labeled_set), max(self.labeled_set))
        self.train_loader = DataLoader(self.data_train, batch_size= self.args["batch_size"],
                                          sampler=SubsetRandomSampler(self.labeled_set),
                                          pin_memory=True, num_workers=self.args["num_workers"])

        self.unlabeled_loader = DataLoader(self.data_train, batch_size=self.args["batch_size"],
                                       sampler=SubsetRandomSampler(self.unlabeled_set),
                                       pin_memory=True, num_workers=self.args["num_workers"])

        return add_idx

    def score(self, **fit_kwargs) -> None:

        test_accuracy = self.test(self.test_loader, self.criterion)
        return test_accuracy["val_iou"]

    @property
    def num_epochs(self):
        """
        Returns the number of epochs of a single fit cycle.
        """
        return self.estimator.max_epochs

    @num_epochs.setter
    def num_epochs(self, value):
        """
        Sets the number of epochs of a single fit cycle. The number of epochs
        can be changed at any time, even after the model was trained.
        """
        if isinstance(value, int):
            if 0 < value:
                self.estimator.max_epochs = value
            else:
                raise ValueError("num_epochs must be larger than zero")
        else:
            raise TypeError("num_epochs must be of type integer!")

    @property
    def batch_size(self):
        """
        Returns the batch size of a single forward pass.
        """
        return self.estimator.batch_size

    @batch_size.setter
    def batch_size(self, value):
        """
        Sets the batch size of a single forward pass. The batch size
        can be changed at any time, even after the model was trained.
        """
        if isinstance(value, int):
            if 0 < value:
                self.estimator.batch_size = value
            else:
                raise ValueError("batch size must be larger than 0")
        else:
            raise TypeError("batch size must be of type integer!")
