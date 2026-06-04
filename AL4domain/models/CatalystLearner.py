from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator
from models.base import BaseCommittee, BaseLearner
from sklearn.metrics import accuracy_score
from sklearn.utils import check_X_y
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.utils.data.sampler import SubsetRandomSampler
from data.sampler import SubsetSequentialSampler
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from utils.data_manager import DataManager

from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.metrics.pairwise import euclidean_distances
import torch
from torch.nn import functional as F
from al.utils.sample import SampleModel
from torch import optim
from collections import defaultdict
import random
from al.kCenterGreedy import kCenterGreedy
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn_extra.cluster import KMedoids
import argparse
from pathlib import Path

from dl.configs.StaticConfig import (StaticLargeConfig,
                run,FinetuneConfig,FinetuneModel,Runner)

import argparse
import logging
import os
os.environ['WANDB_MODE'] = 'offline'
import re
from logging import getLogger
from pathlib import Path
from typing import List, Optional, Tuple
from collections.abc import Generator
import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.data import Data

from jmp.datasets.finetune import LmdbDataset
from dl.configs.localConfig import finetune_config, infer_config

import sys
sys.path.append('../')
from pathlib import Path
import pandas as pd
from jmp.modules.ema import EMA

from jmp.tasks.finetune.base import FinetuneConfigBase, FinetuneModelBase

import os

from pymatgen.core.structure import Structure
import numpy as np

import lmdb
import pickle
import os
from torch_geometric.data import Data
import torch
from jmp.tasks.finetune import dataset_config
from jmp.tasks.finetune.base import FinetuneLmdbDatasetConfig,FreezeConfig
from jmp.modules.dataset.common import wrap_common_dataset
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from jmp.lightning.data.balanced_batch_sampler import (
    BalancedBatchSampler,
)
import argparse
from dl.models.model import FinetuneConfig, FinetuneModel
from dl.configs.localConfig import finetune_config, infer_config
"""
Classes for active learning algorithms
--------------------------------------
"""

class CatalystLearner(BaseLearner):

    def __init__(self,
                 estimator: BaseEstimator,
                 data_manager,
                 args,
                 query_strategy: Callable = None,
                 on_transformed: bool = False,
                 **fit_kwargs
                 ) -> None:
        # TODO: Check if given query strategy works for Deep Learning
        super().__init__(estimator, query_strategy, on_transformed, **fit_kwargs)

        self.query_strategy = query_strategy
        self.dataloader = data_manager

    def sub(self, experiment_name, data_dir, ckpt_path, output_dir, if5fold, batch):
        configs = []
        if if5fold:
            for i in range(5):
                data_dir_i = Path(data_dir) / f"{i}_fold"
                config = FinetuneConfig.draft()
                config.meta["ckpt_path"] = str(Path(ckpt_path).absolute())
                finetune_config(config, Path(data_dir_i), ['y', 'dft_energy'])
                StaticLargeConfig(config, batch=batch, scalar=True)
                config.name = f"{config.name}_{i}"
                config.project = experiment_name

                configs.append((config, FinetuneModel))
        else:
            config = FinetuneConfig.draft()
            config.meta["ckpt_path"] = str(Path(ckpt_path).absolute())
            StaticLargeConfig(config, batch=batch, scalar=True)
            finetune_config(config, Path(data_dir), ['y', 'dft_energy'])
            config.name = f"{config.name}_0"
            config.project = experiment_name
            config.runner.save_output.dirpath = './test/checkpoint'
            # config.trainer.default_root_dir='./test/1029'
            # config.trainer.auto_set_default_root_dir=False
            config.trainer.max_epochs = 1
            # config.trainer.auto_set_loggers=False
            configs.append((config, FinetuneModel))
        runner = Runner(run)
        results = runner.fast_dev_run(configs, n_batches=1000)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        np.save(os.path.join(output_dir, "results.npy"), results)

    def teach(self, args, warm_start: bool = True, bootstrap: bool = False,**fit_kwargs) -> None:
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
        self.sub(args['name'], args['fintune_data_dir'], args['fintune_ckpt_path'], args['fintune_output_dir'], args['if5fold'], args['batch'])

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

    def dataset_config(
            self, base_path: Path,
    ):
        lmdb_path = base_path
        assert lmdb_path.exists(), f"{lmdb_path} does not exist"

        config = FinetuneLmdbDatasetConfig(src=lmdb_path)
        return config

    ##########dataloader
    def pre_dataloader(self, model, src_path=None, temp=None):
        if temp == None:
            print(model)
            print(src_path)
            temp = self.dataset_config(src_path)
            dataset = temp.create_dataset()
            model.validate_dataset(dataset)
            dataset = model._apply_dataset_transforms(dataset)
            dataset = wrap_common_dataset(dataset, temp)
        sampler = None
        batch_size = model.config.eval_batch_size or model.config.batch_size
        if not model.config.use_balanced_batch_sampler:
            data_loader = DataLoader(
                dataset,
                sampler=sampler,
                batch_size=batch_size,
                collate_fn=model.collate_fn,
                num_workers=model.config.num_workers,
            )
        else:
            batch_sampler = BalancedBatchSampler(
                sampler,
                batch_size=batch_size,
                device=model.device,
            )
            data_loader = DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                collate_fn=model.collate_fn,
                num_workers=model.config.num_workers,
            )
        return data_loader

    def run(self, config: FinetuneConfigBase, model_cls: type[FinetuneModelBase], src_path, out_path):
        from jmp.lightning import Trainer
        from jmp.utils.finetune_state_dict import (
            filter_state_dict,
            retreive_state_dict_for_finetuning,
        )

        model = model_cls(config)

        if (ckpt_path := config.meta.get("ckpt_path")) is None:
            raise ValueError("ckpt_path must be provided")

        state_dict = retreive_state_dict_for_finetuning(
            ckpt_path,
            load_emas=False
            # config.meta.get("ema_backbone", False),
        )
        embedding = filter_state_dict(state_dict, "embedding.")
        backbone = filter_state_dict(state_dict, "backbone.")
        output_head = filter_state_dict(state_dict, "graph_outputs.")
        model.load_backbone_state_dict(backbone=backbone, embedding=embedding, strict=False)
        model.load_outputhead_state_dict(output_head=output_head, strict=False)
        model.freeze_parameters(model.parameters(), name='all_parameters')

        callbacks = []
        if (ema := config.meta.get("ema")) is not None:
            ema = EMA(decay=ema)
            callbacks.append(ema)

        trainer = Trainer(config, callbacks=callbacks)

        prediction: list = trainer.predict(model, self.pre_dataloader(model, src_path), return_predictions=True)
        all_Exf = {}
        for item in prediction:
            all_Exf.update(item)
        if model.config.return_backbone_output:
            # print(all_Exf)
            np.save(out_path / 'backbone_out.npy', all_Exf)
        else:
            prediction = pd.DataFrame.from_dict(all_Exf, orient='index', columns=['y', 'dft_energy'])
            # print(prediction)
            prediction.to_csv(out_path / 'prediction.csv', index=True, mode='a')
            return prediction


    def inference(self, ckpt_path, src_path, stats, out_path, backbone_out=False) -> list:
        from jmp.lightning import Runner

        configs: list[tuple[FinetuneConfigBase, type[FinetuneModelBase]]] = []
        config = FinetuneConfig.draft()

        out_path.mkdir(parents=True, exist_ok=True)
        infer_config(config, ckpt_path, stats, target=["y", 'dft_energy'])
        StaticLargeConfig(config, batch=16)
        config.return_backbone_output = backbone_out
        config = config.finalize()  # Actually construct the config object
        # config.freeze=FreezeConfig(backbone=True,embedding=True,backbone_bases=True)
        configs.append((config, FinetuneModel, src_path, out_path,))
        runner = Runner(self.run)
        runner.fast_dev_run(configs, n_batches=1000)
        return

    def load_from_paths(self, path):
        ids = []
        for file_path in path.glob('oracle*/concat_selected_ids.npy'):
            selected_ids = np.load(file_path)
            ids.extend(selected_ids.tolist())
        return ids


    def sample(self, args):
        file_path = args['features_path']
        last_ids_path = Path(args['last_ids_path'])
        backbone_output = np.load(file_path, allow_pickle=True).item()
        # for name, features in backbone_output.items():
        #     print(f"{name}: {features.shape}")
        print(f"成功加载数据，样本数: {len(backbone_output)}")

        last_ids = self.load_from_paths(last_ids_path)
        print(f"成功加载上一轮已选择的样本: {last_ids}")
        grouped_dict = defaultdict(dict)
        for key, value in backbone_output.items():
            prefix = key.split('-', 1)[0]
            suffix = key.split('-', 1)[1]
            grouped_dict[prefix][suffix] = value

        grouped_dict = dict(grouped_dict)

        subcl_values = [subdict['sub-Cl'] for subdict in grouped_dict.values() if 'sub-Cl' in subdict]
        cl_values = [subdict['Cl'] for subdict in grouped_dict.values() if 'Cl' in subdict]
        cl2_values = [subdict['Cl2'] for subdict in grouped_dict.values() if 'Cl2' in subdict]
        slab_values = [subdict['slab'] for subdict in grouped_dict.values() if 'slab' in subdict]

        keys_to_extract = ['sub-Cl', 'Cl', 'Cl2', 'slab']
        vectors = []
        for subdict in grouped_dict.values():
            vec = [subdict[k] for k in keys_to_extract]
            vec = np.concatenate(vec)
            vectors.append(vec)

        result_array = np.array(vectors)

        features = np.array(result_array)
        keys = list(grouped_dict.keys())
        keys_array = np.array(keys)

        sample_num = 5
        sample_ids = self.query_strategy(features, sample_num, last_ids)

        ###edit to cycles
        selected_keys = keys_array[sample_ids]
        output_path = Path(args['save_selected_dir'])
        output_path.mkdir(exist_ok=True, parents=True)
        np.save(output_path / "concat_selected_keys.npy", selected_keys)
        sample_ids = np.array(sample_ids)
        np.save(output_path / "concat_selected_ids.npy", sample_ids)

    def query(self, args, *query_args, idx=None):
        ckpt_path = Path(args['inference_ckpt_path'])
        src_path = Path(args['inference_src_path'])
        out_path = Path(args['inference_out_path'])
        stats = Path(args['stats'])
        backbone_out = bool(args['inference_backbone_out'])
        self.inference(ckpt_path, src_path, stats, out_path, backbone_out)

        # data selection
        self.sample(args)

    def score(self, args, **fit_kwargs) -> None:
        ckpt_path = Path(args['inference_ckpt_path'])
        src_path = Path(args['inference_src_path'])
        out_path = Path(args['inference_out_path'])
        stats = Path(args['stats'])
        backbone_out = bool(args['inference_backbone_out'])
        self.inference(ckpt_path, src_path, stats, out_path, backbone_out)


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
