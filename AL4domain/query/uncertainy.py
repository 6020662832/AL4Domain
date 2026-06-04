import random

import numpy as np
import torch

from data.sampler import SubsetSequentialSampler
from utils.KcenterGreedy import kCenterGreedy
import torch.nn as nn
import torch.nn.functional as F

def BCEAdjLoss(scores, lbl, nlbl, l_adj):
    lnl = torch.log(scores[lbl])
    lnu = torch.log(1 - scores[nlbl])
    labeled_score = torch.mean(lnl)
    unlabeled_score = torch.mean(lnu)
    bce_adj_loss = -labeled_score - l_adj * unlabeled_score
    return bce_adj_loss


def aff_to_adj(x, y=None):
    x = x.detach().cpu().numpy()
    adj = np.matmul(x, x.transpose())
    adj += -1.0 * np.eye(adj.shape[0])
    adj_diag = np.sum(adj, axis=0)  # rowise sum
    adj = np.matmul(adj, np.diag(1 / adj_diag))
    adj = adj + np.eye(adj.shape[0])
    adj = torch.Tensor(adj).cuda()

    return adj


def read_data(dataloader, labels=True):
    if labels:
        while True:
            for img, label, _ in dataloader:
                yield img, label
    else:
        while True:
            for img, _, _ in dataloader:
                yield img


def lloss(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    models['module'].eval()
    with torch.cuda.device(0):
        uncertainty = torch.tensor([])

    with torch.no_grad():
        for data in unlabeled_loader:
            with torch.cuda.device(0):
                inputs = data[0].cuda()
            _, _, features = models['backbone'](inputs)
            pred_loss = models['module'](features)  # pred_loss = criterion(scores, labels) # ground truth loss
            pred_loss = pred_loss.view(pred_loss.size(0))
            pred_loss = pred_loss.detach().cpu()
            uncertainty = torch.cat((uncertainty, pred_loss), 0)

    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


def confidence(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    with torch.cuda.device(0):
        uncertainty = torch.tensor([])

    with torch.no_grad():
        for data in unlabeled_loader:
            with torch.cuda.device(0):
                inputs = data[0].cuda()

            scores, _, _ = models['backbone'](inputs)
            prob = torch.softmax(scores, dim=1)

            top1 = torch.topk(scores, k=1, dim=1)[0]
            top1 = -top1.detach().cpu()
            uncertainty = torch.cat((uncertainty, top1), 0)

    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


def margin(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    with torch.cuda.device(0):
        uncertainty = torch.tensor([])

    with torch.no_grad():
        for data in unlabeled_loader:
            with torch.cuda.device(0):
                inputs = data[0].cuda()

            output = models['backbone'](inputs)
            prob = torch.softmax(output[0], dim=1)

            top2 = torch.topk(output[0], k=2, dim=1)[0]
            top2 = -(top2[:, 0] - top2[:, 1]).detach().cpu()
            uncertainty = torch.cat((uncertainty, top2), 0)

    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


def entropy(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    with torch.cuda.device(0):
        uncertainty = torch.tensor([])

    with torch.no_grad():
        for data in unlabeled_loader:
            with torch.cuda.device(0):
                inputs = data[0].cuda()

            scores, _, _ = models['backbone'](inputs)
            prob = torch.softmax(scores, dim=1)

            entropy = -(prob * torch.log(prob)).sum(dim=1)
            entropy = entropy.detach().cpu()
            uncertainty = torch.cat((uncertainty, entropy), 0)

    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


def tidal(unlabeled_loader, models, n_instances, type = None):
    models['backbone'].eval()
    models['module'].eval()
    with torch.cuda.device(0):
        sub_logit_all = torch.tensor([])
        pred_label_all = torch.tensor([])

    with torch.no_grad():
        for data in unlabeled_loader:
            with torch.cuda.device(0):
                inputs = data[0].cuda()
            main_logit, _, _, features = models['backbone'](inputs)

            _, pred_label = torch.max(main_logit, dim=1)
            pred_label = pred_label.detach().cpu()
            pred_label_all = torch.cat((pred_label_all, pred_label), 0)

            sub_logit = models['module'](features)
            sub_logit = sub_logit.detach().cpu()
            sub_logit_all = torch.cat((sub_logit_all, sub_logit), 0)

    sub_prob = torch.softmax(sub_logit_all, dim=1)

    # get uncertainty
    if type == 'AUM' or type == None:
        n_classes = sub_prob.size(1)
        sub_assigned_prob_onehot = torch.eye(n_classes)[pred_label_all.type(torch.int64)] * sub_prob
        sub_assigned_prob = torch.sum(sub_assigned_prob_onehot, dim=1)
        sub_second_prob = torch.max(sub_prob - sub_assigned_prob_onehot, dim=1)[0]
        AUM = sub_assigned_prob - sub_second_prob
        uncertainty = -AUM
    elif type == 'Entropy':
        sub_entropy = -(sub_prob * torch.log(sub_prob)).sum(dim=1)  # Entropy
        uncertainty = sub_entropy

    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


# Derived from
# https://github.com/Javadzb/Class-Balanced-AL/blob/4f89a4b1c49a1b71178da4f5e2a6caa0db773443/query_strategies/bayesian_active_learning_disagreement_dropout.py#L5
def bald(unlabeled_loader, models, n_instances, n_drop=10):
    models['backbone'].eval()
    for m in models['backbone'].modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

    with torch.cuda.device(0):
        probs = torch.tensor([])
        # targets = unlabeled_loader.dataset.targets
        # probs = torch.zeros([n_drop, len(targets), len(np.unique(targets))]).cuda()

        with torch.no_grad():
            for data in unlabeled_loader:
                with torch.cuda.device(0):
                    inputs = data[0].cuda()

                with torch.cuda.device(0):
                    batch_probs = torch.tensor([])

                for i in range(n_drop):
                    scores, _, _ = models['backbone'](inputs, method='BALD')
                    prob = torch.softmax(scores, dim=1).unsqueeze(1)  # [B,        1, N_CLS]
                    prob = prob.detach().cpu()
                    batch_probs = torch.cat((batch_probs, prob), dim=1)  # [B,   N_DROP, N_CLS]

                probs = torch.cat((probs, batch_probs), dim=0)  # [B*K, N_DROP, N_CLS], where K is N_BATCH

        pb = probs.mean(1)
        entropy1 = (-pb * torch.log(pb)).sum(1)
        entropy2 = (-probs * torch.log(probs)).sum(2).mean(1)

    uncertainty = entropy1 - entropy2
    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


def get_features(unlabeled_loader, models):
    models['backbone'].eval()
    with torch.cuda.device(0):
        features = torch.tensor([]).cuda()
    with torch.no_grad():
        for data in unlabeled_loader:
            with torch.cuda.device(0):
                inputs = data[0].cuda()
                _, features_batch, _ = models['backbone'](inputs)
            features = torch.cat((features, features_batch), 0)
        feat = features  # .detach().cpu().numpy()
    return feat


# def coreset(unlabeled_loader, models, n_instances, labeled_data_size):
#     models['backbone'].eval()
#     with torch.cuda.device(0):
#         features = torch.tensor([])
#
#     with torch.no_grad():
#         for data in unlabeled_loader:
#             with torch.cuda.device(0):
#                 inputs = data[0].cuda()
#             features_batch = models['backbone'](inputs)[2]
#             features_batch = features_batch.detach().cpu()
#             features = torch.cat((features, features_batch), 0)
#         feat = features.numpy()
#
#         num_subset = len(unlabeled_loader.sampler) - labeled_data_size
#         new_av_idx = np.arange(num_subset, (num_subset + labeled_data_size))
#         sampling = kCenterGreedy(feat)
#         batch = sampling.select_batch_(new_av_idx, n_instances)
#     return batch

def loss1(scores, criterion=nn.CrossEntropyLoss(reduction='none')):
    loss = 0.0
    posterior = F.softmax(scores, dim=1)
    for i in range(posterior.shape[1]):
        label = torch.full([posterior.shape[0]], i)
        label = label.cuda()
        loss += posterior[:,i] * criterion(scores, label)
    return loss

def loss3(scores, criterion=nn.CrossEntropyLoss(reduction='none')):
    pseudo_label = F.softmax(scores.detach(), dim=-1)
    max_probs, targets_u = torch.max(pseudo_label, dim=-1)
    mask1 = max_probs.ge(0.9).float()
    mask_complement = 1.0 - mask1
    meta_train_loss_1 = criterion(scores, targets_u) * mask1
    ###########
    # 损失函数设计
    meta_train_loss_2 = loss1(scores) * mask_complement
    meta_train_loss = meta_train_loss_1 + meta_train_loss_2
    return meta_train_loss

def boosting(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    uncertainty = torch.tensor([]).cuda()

    criterion = nn.CrossEntropyLoss()
    for j in range(1):
        for data in unlabeled_loader:
            inputs = data[0].cuda()
            scores = models['backbone'](inputs)[0]

            loss = loss1(scores)

            grad_norm = torch.tensor([]).cuda()
            gradnorm = 0.0
            models['backbone'].zero_grad()
            loss.backward(retain_graph=True)
            for name, param in models['backbone'].named_parameters():
                if param.grad is not None:
                    grad = param.grad
                    gradnorm = torch.norm(grad)
                    gradnorm = gradnorm.unsqueeze(0)
                    grad_norm = torch.cat((grad_norm, gradnorm), 0)
            pred_gradnorm = torch.sum(grad_norm)
            pred_gradnorm = pred_gradnorm.unsqueeze(0)
            uncertainty = torch.cat((uncertainty, pred_gradnorm), 0)
    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx

def tod(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    models['cod'].eval()
    uncertainty = torch.tensor([]).cuda()

    with torch.no_grad():
        for data in unlabeled_loader:
            inputs = data[0].cuda()
            scores = models['backbone'](inputs)[0]
            scores = F.softmax(scores, dim=1)
            cod_scores = models['cod'](inputs)[0]
            cod_scores = F.softmax(cod_scores, dim=1)
            pred_loss = (scores - cod_scores).pow(2).sum(1) / 2

            uncertainty = torch.cat((uncertainty, pred_loss), dim=0)
    arg = np.argsort(uncertainty.cpu())
    query_idx = arg[-n_instances:]

    return query_idx

def disal(unlabeled_loader, models, n_instances):
    models['backbone'].eval()
    models['cod'].eval()
    kl_sum = torch.tensor([]).cuda()
    with torch.no_grad():
        for data in unlabeled_loader:
            inputs = data[0].cuda()
            scores = models['backbone'](inputs)[0]
            cod_scores = models['cod'](inputs)[0]
            logp_x = F.log_softmax(cod_scores, dim=-1)
            p_y = F.softmax(scores, dim=-1)
            kl = F.kl_div(logp_x, p_y, reduction='none')
            kl = torch.sum(kl, dim=-1)
            kl_sum = torch.cat((kl_sum, kl), dim=0)

    arg = np.argsort(kl_sum.cpu())
    query_idx = arg[-n_instances:]

    return query_idx


