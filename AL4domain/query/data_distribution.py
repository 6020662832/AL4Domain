import torch
import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.metrics.pairwise import euclidean_distances
import torch
from torch.nn import functional as F
from utils.sample import SampleModel
from torch import optim
from collections import defaultdict
import random
from utils.KcenterGreedy import kCenterGreedy
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn_extra.cluster import KMedoids
import argparse
from pathlib import Path


def optimize_dist_initial(features, sample_num):
    #  features: (n, c)
    temperature = 0.07
    init = 'random'
    distance = 'euclidean'
    balance = 1.0
    max_iter = 300
    lr = 0.001
    sample_model = SampleModel(features, sample_num, temperature, init, distance, balance)
    sample_model = sample_model.cuda()

    optimizer = optim.Adam(sample_model.parameters(), lr=lr)

    for i in range(max_iter):
        loss = sample_model.get_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr = optimizer.param_groups[0]["lr"]
        # print("Iter: %d, lr: %.6f, loss: %f" % (i, lr, loss.item()))

    centroids = sample_model.centroids.detach()
    centroids = F.normalize(centroids, dim=1)
    dist = torch.matmul(centroids, features.transpose(1, 0))  # (k, n)
    sample_ids = set()
    _, ids_sort = torch.sort(dist, dim=1, descending=True)
    for i in range(ids_sort.shape[0]):
        for j in range(ids_sort.shape[1]):
            if ids_sort[i, j].item() not in sample_ids:
                sample_ids.add(ids_sort[i, j].item())
                break
    print(len(sample_ids))
    sample_ids = list(sample_ids)
    return sample_ids


def active_finetuning(features, sample_num, last_ids=None):
    ########### sample data using prototypes
    outputs = torch.Tensor(features).cuda()
    outputs = F.normalize(outputs, dim=1)

    sample_ids = optimize_dist_initial(outputs, sample_num)

    return sample_ids

def kmeans(features, sample_num, last_ids=None):
    cluster_learner = KMeans(n_clusters=sample_num, init='k-means++', n_init=10)
    cluster_learner.fit(features)

    cluster_idxs = cluster_learner.predict(features)
    centers = cluster_learner.cluster_centers_[cluster_idxs]
    dis = (features - centers) ** 2
    dis = dis.sum(axis=1)
    sample_ids = np.array(
        [np.arange(features.shape[0])[cluster_idxs == i][dis[cluster_idxs == i].argmin()] for i in
         range(sample_num)])
    return sample_ids

def coreset(features, sample_num, last_ids=None):
    sampling = kCenterGreedy(features)
    sample_ids = sampling.select_batch_(already_selected=last_ids, N=sample_num)
    return sample_ids

def kMedoids(features, sample_num, last_ids=None):
    kmedoids = KMedoids(n_clusters=sample_num, random_state=42, method="pam")
    kmedoids.fit(features)

    # 每个簇的代表样本（medoid）的索引
    medoid_indices = kmedoids.medoid_indices_

    sample_ids = medoid_indices
    return sample_ids

def hdbscan(features, sample_num, min_cluster_size=2):
    N = features.shape[0]

    # 1) 使用HDBSCAN进行聚类
    cl = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = cl.fit_predict(features)

    # 2) 获取有效簇（排除噪声簇 -1）
    unique = [c for c in np.unique(labels) if c != -1]
    n_clusters = len(unique)

    # 3) 计算每个簇的大小
    cluster_sizes = {c: np.sum(labels == c) for c in unique}

    # 4) 按照簇的大小比例选择样本
    selected_indices = []
    remaining_k = sample_num
    for cluster_id in unique:
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_size = cluster_sizes[cluster_id]
        cluster_data = features[cluster_indices]

        # 按比例选择样本
        num_samples_in_cluster = int(np.round(remaining_k * (cluster_size / N)))
        num_samples_in_cluster = min(num_samples_in_cluster, cluster_size)

        # 对每个簇应用 KMeans 来选择样本
        kmeans = KMeans(n_clusters=num_samples_in_cluster, random_state=42)
        kmeans.fit(cluster_data)

        # 获取每个簇的最近中心点的样本
        distances = euclidean_distances(cluster_data, kmeans.cluster_centers_)
        closest_points = np.argmin(distances, axis=0)

        # 添加每个簇的代表样本
        selected_in_cluster = cluster_indices[closest_points]
        selected_indices.extend(selected_in_cluster)

        remaining_k -= num_samples_in_cluster

        # 如果已选样本数达到目标数，则退出
        if remaining_k <= 0:
            break

    # 5) 确保最终选择的样本数是 target_k
    selected_indices = np.array(selected_indices)
    if len(selected_indices) > sample_num:
        selected_indices = selected_indices[:sample_num]
    elif len(selected_indices) < sample_num:
        # 如果选的样本数小于 target_k，则在剩余的点中补充
        remaining_indices = np.setdiff1d(np.arange(N), selected_indices)
        additional_samples = np.random.choice(remaining_indices, size=target_k - len(selected_indices), replace=False)
        selected_indices = np.concatenate([selected_indices, additional_samples])

    return {
        "labels": labels,
        "n_clusters": n_clusters,
        "selected_indices": sorted(selected_indices)  # 返回按升序排序的索引
    }

