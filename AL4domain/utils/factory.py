from utils.data_manager import DataManager
from backbone.DRNSeg import DRNSeg
import torch
import backbone.resnet as resnet
from query.uncertainy import bald, tidal, entropy, margin, confidence, lloss, boosting, tod, disal
from query.data_distribution import active_finetuning, kmeans, coreset, kMedoids, hdbscan
from torch.utils.data import DataLoader
from backbone.query_models import TDNet
import torch.nn as nn

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
import numpy as np
from functools import partial
from query.acquisition import (max_EI, max_PI, max_UCB, optimizer_EI,
                               optimizer_PI, optimizer_UCB)
from modAL.models import BayesianOptimizer

from models.CommitteeLearners import CommitteeLearner, variance_sampling, std_sampling
from models.SegsLearner import SegLearner

def get_model(model_name, data, args):
    QUERY_STRATEGIES = {
        'bald': bald,
        'coreset': coreset,
        'tidal': tidal,
        'entropy': entropy,
        'margin': margin,
        'confidence': confidence,
        'lloss': lloss,
        'boosting': boosting,
        'tod': tod,
        'disal': disal,
        'active_finetuning': active_finetuning,
        'kmeans': kmeans,
        'coreset': coreset,
        'KMedoids': kMedoids,
        'hdbscan': hdbscan,
    }
    if model_name == "deepAL":
        from models.deeplearners import DeepActiveLearner
        with torch.cuda.device(0):
            if args["dataset"] == 'cifar10' or args["dataset"] == 'cifar100' or args["dataset"] == 'caltech101' or args["dataset"] == 'imagenet100':
                if args["model"] == 'resnet50':
                    import models.imagenet_resnet as in_resnet

                    resnet_ = in_resnet.ResNet18(num_classes=args["class_num"])
                    pretrained_dict = torch.load('./resnet18-5c106cde.pth')
                    model_dict = resnet_.state_dict()
                    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
                    model_dict.update(pretrained_dict)
                    resnet_.load_state_dict(model_dict)
                    cod_model = in_resnet.ResNet18(num_classes=args["class_num"])
                    ema_model = in_resnet.ResNet18(num_classes=args["class_num"])
                else:
                    resnet_ = resnet.ResNet18(num_classes=args["class_num"])
                    cod_model = resnet.ResNet18(num_classes=args["class_num"])
                    ema_model = resnet.ResNet18(num_classes=args["class_num"])
            elif args["dataset"] == 'esc50' or args["dataset"] == 'audioset20k' or args["dataset"] == 'urbansound8k':
                if args["model"] == "SASTM":
                    import backbone.ast_models as ast_models
                    resnet_ = ast_models.ASTModel(label_dim=args['class_num'], fshape=args["fshape"], tshape=args["tshape"],
                                           fstride=args["fstride"], tstride=args["tstride"],
                                           input_fdim=args["num_mel_bins"], input_tdim=args["target_length"],
                                           model_size=args["model_size"], pretrain_stage=False,
                                           load_pretrained_mdl_path='/home/wan/PycharmProjects/modAL/checpoints/SSAST-Base-Patch-400.pth')
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    sd = torch.load('/home/wan/PycharmProjects/modAL/checpoints/SSAST-Base-Patch-400.pth', map_location=device)
                    resnet_.load_state_dict(sd, strict=False)
                    cod_model = ast_models.ASTModel(label_dim=args['class_num'], fshape=args["fshape"], tshape=args["tshape"],
                                           fstride=args["fstride"], tstride=args["tstride"],
                                           input_fdim=args["num_mel_bins"], input_tdim=args["target_length"],
                                           model_size=args["model_size"], pretrain_stage=False,
                                           load_pretrained_mdl_path='/home/wan/PycharmProjects/modAL/checpoints/SSAST-Base-Patch-400.pth')
                    ema_model = ast_models.ASTModel(label_dim=args['class_num'], fshape=args["fshape"], tshape=args["tshape"],
                                           fstride=args["fstride"], tstride=args["tstride"],
                                           input_fdim=args["num_mel_bins"], input_tdim=args["target_length"],
                                           model_size=args["model_size"], pretrain_stage=False,
                                           load_pretrained_mdl_path='/home/wan/PycharmProjects/modAL/checpoints/SSAST-Base-Patch-400.pth')
                else:
                    print("This is currently unsupported.")

            elif args["dataset"] == 'cityscapes':
                resnet_ = DRNSeg(args.arch, args['class_num'], None, pretrained=True)
                cod_model = DRNSeg(args.arch, args['class_num'], None, pretrained=True)
                ema_model = DRNSeg(args.arch, args['class_num'], None, pretrained=True)

            if args["query_strategy"] in ['tidal', 'lloss']:
                out_dim = args["class_num"] if args["query_strategy"] == 'tidal' else 1
                pred_module = TDNet(out_dim=out_dim)

        if args["query_strategy"] in ['tidal', 'lloss']:
            models = {'backbone': resnet_, 'module': pred_module}
        elif args["query_strategy"] in ['disal']:
            models = {'backbone': resnet_, 'cod': cod_model}
        elif args["query_strategy"] in ['tod']:
            models = {'backbone': resnet_, 'ema': ema_model, 'cod': cod_model}
        else:
            models = {'backbone': resnet_}
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        for key, val in models.items():
            models[key] = models[key].to(device)
        method = args["query_strategy"]
        learner = DeepActiveLearner(estimator=models, data_manager=data, args=args, query_strategy=QUERY_STRATEGIES[method])



    elif model_name == 'Bayesian_optimizer':

        trade_off = args.get('trade_off', 0.1)

        n_instances = args.get('query_number', 5)

        QUERY_STRATEGIES = {

            'PI': partial(max_PI, tradeoff=trade_off),

            'EI': partial(max_EI, tradeoff=trade_off),

            'UCB': partial(max_UCB, beta=trade_off),

        }

        # X_initial, y_initial = X[150].reshape(1, -1), y[150].reshape(1, -1)

        # 初始点的选择：随机选择start个点作为初始训练集

        X = data['X']

        y = data['y']

        initial_indices = np.random.choice(len(X), size=n_instances, replace=False)

        X_initial = X[initial_indices]

        y_initial = y[initial_indices]

        # defining the kernel for the Gaussian process

        kernel = Matern(length_scale=1.0)

        learner = BayesianOptimizer(

            estimator=GaussianProcessRegressor(kernel=kernel),

            X_training=X_initial, y_training=y_initial,

            query_strategy=QUERY_STRATEGIES[args["query_strategy"]]

        )

    elif model_name == 'Committee':
        # random_forest,lightgbm,catboost,xgboost
        estimator_type = args.get('model', 'random_forest')
        n_estimators = args.get('n_estimators', 4)  # 委员会成员数量
        query_strategy_name = args.get('query_strategy', 'variance')
        n_instances = args.get('query_number', 1)
        start = args.get('start', 1000)

        COMMITTEE_QUERY_STRATEGIES = {
            'variance': variance_sampling,
            'std': std_sampling
        }
        X = data['X']
        y = data['y']

        # Initial data selection
        initial_indices = np.random.choice(len(X), size=start, replace=False)
        X_initial = X[initial_indices]
        y_initial = y[initial_indices]

        # Estimator specific parameters
        estimator_kwargs = {}
        if estimator_type == 'random_forest':
            estimator_kwargs = {
                'estimator_n_estimators': args.get('rf_n_estimators', 100),  # 改名避免冲突
                'max_depth': args.get('rf_max_depth', None),
                'min_samples_split': args.get('rf_min_samples_split', 2)
            }
        elif estimator_type == 'lightgbm':
            estimator_kwargs = {
                'estimator_n_estimators': args.get('lgb_n_estimators', 100),  # 改名
                'learning_rate': args.get('lgb_learning_rate', 0.1),
                'max_depth': args.get('lgb_max_depth', -1)
            }
        elif estimator_type == 'catboost':
            estimator_kwargs = {
                'iterations': args.get('cat_iterations', 100),
                'learning_rate': args.get('cat_learning_rate', 0.1),
                'depth': args.get('cat_depth', 6)
            }
        elif estimator_type == 'xgboost':
            estimator_kwargs = {
                'estimator_n_estimators': args.get('xgb_n_estimators', 100),  # 改名
                'learning_rate': args.get('xgb_learning_rate', 0.1),
                'max_depth': args.get('xgb_max_depth', 6)
            }

        learner = CommitteeLearner(
            estimator_type=estimator_type,
            n_estimators=n_estimators,  # 委员会成员数量
            query_strategy=COMMITTEE_QUERY_STRATEGIES[query_strategy_name],
            X_training=X_initial,
            y_training=y_initial,
            bootstrap_init=args.get('bootstrap_init', False),
            **estimator_kwargs  # 现在不会有 n_estimators 冲突了
        )


    elif model_name == 'CatalystLearner':
        from models.CatalystLearner import CatalystLearner
        method = args["query_strategy"]
        learner = CatalystLearner(estimator=None, data_manager=None, args=args,
                                    query_strategy=QUERY_STRATEGIES[method])

    elif model_name == 'Segment':
        method = args["query_strategy"]

        learner = SegLearner(estimator=None, data_manager=data, args=args,
                                    query_strategy=QUERY_STRATEGIES[method])

    return learner