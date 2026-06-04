from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from modAL.acquisition import max_EI
from modAL.disagreement import max_std_sampling, vote_entropy_sampling
from modAL.models.base import BaseCommittee, BaseLearner
from modAL.uncertainty import uncertainty_sampling
from modAL.utils.data import data_vstack, modALinput, retrieve_rows
from modAL.utils.validation import check_class_labels, check_class_proba
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score
from sklearn.utils import check_X_y
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import random
from torch.utils.data.sampler import SubsetRandomSampler
from data.sampler import SubsetSequentialSampler
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from utils.data_manager import DataManager
"""
Classes for active learning algorithms
--------------------------------------
"""

class DeepActiveLearner(BaseLearner):
    """
    This class is an model of a general deep active learning algorithm.
    Differences to the classical ActiveLearner are:
        - Data is no member variable of the DeepActiveLearner class
        - Misses the initial add/train data methods, therefore always trains on new data
        - Uses different interfaces to sklearn in some functions

    Args:
        estimator: The estimator to be used in the active learning loop.
        query_strategy: Function providing the query strategy for the active learning loop,
            for instance, modAL.uncertainty.uncertainty_sampling.
        on_transformed: Whether to transform samples with the pipeline defined by the estimator
            when applying the query strategy.
        **fit_kwargs: keyword arguments.

    Attributes:
        estimator: The estimator to be used in the active learning loop.
        query_strategy: Function providing the query strategy for the active learning loop.
    """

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
        self.data_train = data_manager.get_dataset(source="train", mode="train")
        self.data_unlabeled = data_manager.get_dataset(source="train", mode="test")
        self.data_test = data_manager.get_dataset(source="test", mode="train")

        self.models = estimator

        self.args = args
        self.query_strategy = query_strategy
        indices = list(range(self.args["num_train"]))
        random.shuffle(indices)
        self.labeled_set = indices[:self.args["start"]]
        self.unlabeled_set = indices[self.args["start"]:]
        self.train_loader = DataLoader(self.data_train, batch_size=self.args["batch_size"],  # BATCH
                                  sampler=SubsetRandomSampler(self.labeled_set),
                                  pin_memory=True)
        self.test_loader = DataLoader(self.data_test, batch_size=self.args["batch_size"],
                                      pin_memory=True, num_workers=self.args["num_workers"])

    def LossPredLoss(self, input, target, margin=1.0, reduction='mean'):
        assert len(input) % 2 == 0, 'the batch size is not even.'
        assert input.shape == input.flip(0).shape
        criterion = nn.BCELoss()
        input = (input - input.flip(0))[:len(input) // 2]
        target = (target - target.flip(0))[:len(target) // 2]
        target = target.detach()

        diff = torch.sigmoid(input)
        one = torch.sign(torch.clamp(target, min=0))  # 1 operation which is defined by the authors

        if reduction == 'mean':
            loss = criterion(diff, one)
        elif reduction == 'none':
            loss = criterion(diff, one)
        else:
            NotImplementedError()

        return loss

    def update_ema_variables(self, model, ema_model, alpha, global_step):
        # Use the true average until the exponential average is more correct
        alpha = min(1 - 1 / (global_step + 1), alpha)
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

    def hard_update_variables(self, model, target_model):

        key_list = list(model.state_dict().keys())
        state_dict_t = target_model.state_dict()
        state_dict_c = model.state_dict()
        for key in key_list:
            state_dict_t[key] = state_dict_c[key]
        target_model.load_state_dict(state_dict_t)

    def train_epoch(self, optimizers, criterion, epoch):
        self.models['backbone'].train()
        if self.args["query_strategy"] in ['tidal', 'lloss']:
            self.models['module'].train()
        if  self.args["query_strategy"] == 'tod':
            self.models['ema'].train()
        global iters
        for data in tqdm(self.train_loader, leave=False, total=len(self.train_loader)):
            with torch.cuda.device(0):
                inputs = data[0].cuda()
                labels = data[1].cuda()
                iters += 1
                index = data[2].detach().numpy().tolist()

            optimizers['backbone'].zero_grad()
            if self.args['query_strategy'] in ['tidal', 'lloss']:
                optimizers['module'].zero_grad()

            scores, cons_scores, features, features_list = self.models['backbone'](inputs)

            target_loss = criterion['CE'](scores, labels)
            probs = torch.softmax(scores, dim=1)
            m_backbone_loss = torch.sum(target_loss) / target_loss.size(0)

            if self.args['query_strategy'] == 'tidal' or self.args['query_strategy'] == 'disal':
                moving_prob = data[3].cuda()
                moving_prob = (moving_prob * epoch + probs * 1) / (epoch + 1)
                self.train_loader.dataset.moving_prob[index, :] = moving_prob.cpu().detach().numpy()
                if self.args['query_strategy'] == 'tidal':
                    cumulative_logit = self.models['module'](features_list)
                    m_module_loss = criterion['KL_Div'](F.log_softmax(cumulative_logit, 1), moving_prob.detach())
                else:
                    m_module_loss = criterion['KL_Div'](F.log_softmax(scores, 1), moving_prob.detach())
                WEIGHT = 0.5
                loss = m_backbone_loss + WEIGHT * m_module_loss

            elif self.args['query_strategy'] == 'lloss':
                if epoch > self.args['epoch_loss']:
                    features[0] = features[0].detach()
                    features[1] = features[1].detach()
                    features[2] = features[2].detach()
                    features[3] = features[3].detach()

                pred_loss = self.models['module'](features)
                pred_loss = pred_loss.view(pred_loss.size(0))
                m_module_loss = self.LossPredLoss(pred_loss, target_loss, margin=self.args['margin'])
                loss = m_backbone_loss + WEIGHT * m_module_loss

            elif self.args['query_strategy'] == 'tod':
                self.unlabeled_loader = DataLoader(self.data_unlabeled, batch_size=self.args["batch_size"],
                                              sampler=SubsetRandomSampler(self.unlabeled_set), pin_memory=True)
                u_inputs = next(iter(self.unlabeled_loader))[0]
                u_inputs = u_inputs.cuda()
                u_scores, cons_u_scores, features_u, u_features_list = self.models['backbone'](u_inputs)
                ema_scores, _, _, _ = self.models['ema'](inputs)
                ema_u_scores, _, _, _ = self.models['ema'](u_inputs)
                res_loss = F.mse_loss(scores, cons_scores) + F.mse_loss(u_scores, cons_u_scores)
                consistency_loss = F.mse_loss(cons_scores, ema_scores) + F.mse_loss(cons_u_scores, ema_u_scores)
                WEIGHT = 0.02
                loss = m_backbone_loss + WEIGHT * (res_loss + consistency_loss)

            else:
                m_backbone_loss = torch.sum(target_loss) / target_loss.size(0)
                loss = m_backbone_loss

            loss.backward()
            optimizers['backbone'].step()
            if self.args['query_strategy'] in ['tidal', 'lloss']:
                optimizers['module'].step()
            elif self.args['query_strategy'] == 'tod':
                self.update_ema_variables(self.models['backbone'], self.models['ema'], 0.999, iters)
        return loss


    def test(self):
        self.models['backbone'].eval()

        total = 0
        correct = 0
        with torch.no_grad():
            for data in self.test_loader:
                with torch.cuda.device(0):
                    inputs = data[0].cuda()
                    labels = data[1].cuda()

                scores = self.estimator['backbone'](inputs)[0]

                _, preds = torch.max(scores.data, 1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()

        return 100 * correct / total

    def teach(self, warm_start: bool = True, bootstrap: bool = False,**fit_kwargs) -> None:
        """
        Trains the predictor with the passed data (warm_start decides if params are resetted or not).

        Args:
            X: The new samples for which the labels are supplied by the expert.
            y: Labels corresponding to the new instances in X.
            warm_start: If False, the model parameters are resetted and the training starts from zero,
                otherwise the pre trained model is kept and further trained.
            bootstrap: If True, training is done on a bootstrapped dataset. Useful for building Committee models
                with bagging.
            **fit_kwargs: Keyword arguments to be passed to the fit method of the predictor.
        """
        if warm_start:
            global iters
            iters = 0
            criterion = {}
            criterion['CE'] = nn.CrossEntropyLoss(reduction='none')
            criterion['KL_Div'] = nn.KLDivLoss(reduction='batchmean')
            torch.backends.cudnn.benchmark = True
            optim_backbone = optim.SGD(self.models['backbone'].parameters(), lr=self.args["lr"],
                                       momentum=self.args["momentum"], weight_decay=self.args["wdecay"])
            sched_backbone = lr_scheduler.MultiStepLR(optim_backbone, milestones=self.args["milestones"])
            if self.args['query_strategy'] in ['tidal', 'lloss']:
                optim_module = optim.SGD(self.models['module'].parameters(), lr=self.args["lr"],
                                         momentum=self.args["momentum"], weight_decay=self.args["wdecay"])
                sched_module = lr_scheduler.MultiStepLR(optim_module, milestones=self.args["milestones"])
                optimizers = {'backbone': optim_backbone, 'module': optim_module}
                schedulers = {'backbone': sched_backbone, 'module': sched_module}
            else:
                optimizers = {'backbone': optim_backbone}
                schedulers = {'backbone': sched_backbone}

            best_acc = 0.
            for epoch in range(self.args["epoch_num"]):
                loss = self.train_epoch(optimizers, criterion, epoch)
                schedulers['backbone'].step()
                if epoch == (self.args["epoch_num"]-2) and self.args['query_strategy'] == 'disal':
                    self.hard_update_variables(self.models['backbone'], self.models['cod'])
                if True and epoch % 20 == 0:
                    acc = self.test()
                    if best_acc < acc:
                        best_acc = acc
                        print('Val Acc: {:.3f} \t Best Acc: {:.3f}'.format(acc, best_acc))
            print('>> Finished.')
        else:
            #######
            print('model init.')

    def fit(self,bootstrap: bool = False, **fit_kwargs) -> None:
        """
        Interface for the fit method of the predictor. Fits the predictor to the supplied data.

        Args:
            X: The samples to be fitted.
            y: The corresponding labels.
            bootstrap: If true, trains the estimator on a set bootstrapped from X.
                Useful for building Committee models with bagging.
            **fit_kwargs: Keyword arguments to be passed to the fit method of the predictor.

        Returns:
            self
        """
        print("fit")


    def query(self, X_pool, *query_args, idx=None):
        subset = self.unlabeled_set[:self.args["subset"]]
        if self.args["query_strategy"] == 'coreset':
            self.unlabeled_loader = DataLoader(self.data_unlabeled, batch_size=self.args["batch_size"] * 2,
                                          sampler=SubsetSequentialSampler(subset + self.labeled_set),
                                          pin_memory=True, num_workers=self.args["num_workers"])
        else:
            self.unlabeled_loader = DataLoader(self.data_unlabeled, batch_size=self.args["batch_size"] * 2,
                                          sampler=SubsetSequentialSampler(subset),
                                          pin_memory=True, num_workers=self.args["num_workers"])
        if self.args["query_strategy"] == 'coreset' or self.args["query_strategy"] == 'active_finetuning' or self.args["query_strategy"] == 'kmeans' \
                or self.args["query_strategy"] == 'kMedoids' or self.args["query_strategy"] == 'hdbscan':
            self.models['backbone'].eval()
            with torch.cuda.device(0):
                features = torch.tensor([])

            with torch.no_grad():
                for data in self.unlabeled_loader:
                    with torch.cuda.device(0):
                        inputs = data[0].cuda()
                    features_batch = self.models['backbone'](inputs)[2]
                    features_batch = features_batch.detach().cpu()
                    features = torch.cat((features, features_batch), 0)
                feat = features.numpy()
                if self.args["query_strategy"] == 'coreset':
                    num_subset = len(subset)
                    new_av_idx = np.arange(num_subset, (num_subset + len(self.labeled_set)))
                    query_idx = self.query_strategy(feat, self.args["query_number"], new_av_idx)
                else:
                    query_idx = self.query_strategy(feat, self.args["query_number"])
        else:
            ### output  filename.zip
            query_idx = self.query_strategy(self.unlabeled_loader, self.models, self.args["query_number"])
        self.labeled_set += list(torch.tensor(subset)[query_idx].numpy())

        listd = [i for i in subset if i not in query_idx]
        self.unlabeled_set = listd + self.unlabeled_set[self.args["subset"]:]
        print(len(self.labeled_set), min(self.labeled_set), max(self.labeled_set))
        self.train_loader = DataLoader(self.data_train, batch_size= self.args["batch_size"],
                                          sampler=SubsetRandomSampler(self.labeled_set),
                                          pin_memory=True, num_workers=self.args["num_workers"])
        if self.args['query_strategy'] == 'tod':
            self.hard_update_variables(self.models['backbone'], self.models['cod'])


    def score(self, **fit_kwargs) -> None:
        """
        Trains the predictor with the passed data (warm_start decides if params are resetted or not).

        Args:
            X: The new samples for which the labels are supplied by the expert.
            y: Labels corresponding to the new instances in X.
            warm_start: If False, the model parameters are resetted and the training starts from zero,
                otherwise the pre trained model is kept and further trained.
            bootstrap: If True, training is done on a bootstrapped dataset. Useful for building Committee models
                with bagging.
            **fit_kwargs: Keyword arguments to be passed to the fit method of the predictor.
        """
        test_accuracy = self.test()
        return test_accuracy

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
