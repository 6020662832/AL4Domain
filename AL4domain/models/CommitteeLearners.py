"""
Committee Regressor Learner - Active Learning for Regression Tasks
------------------------------------------------------------------
This module contains CommitteeRegressorLearner implementation
following the pattern of BayesianOptimizerLearner for consistency.
Only regression tasks are supported.
"""

from typing import Any, Callable, List, Optional, Tuple, Union
import numpy as np
from functools import partial
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import catboost as cb

    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from modAL.models.learners import CommitteeRegressor, ActiveLearner
from modAL.disagreement import max_std_sampling
from modAL.utils.data import data_vstack, modALinput, retrieve_rows


def variance_sampling(committee, X, n_instances=1):
    predictions = committee.vote(X)
    variances = np.var(predictions, axis=0)

    if n_instances == 1:
        query_idx = np.argmax(variances)
        return query_idx, X[query_idx]

    query_idx = np.argsort(variances)[-n_instances:][::-1]
    return query_idx, X[query_idx]


def std_sampling(committee, X, n_instances=1):
    predictions = committee.vote(X)
    std_devs = np.std(predictions, axis=0)

    if n_instances == 1:
        query_idx = np.argmax(std_devs)
        return query_idx, X[query_idx]

    query_idx = np.argsort(std_devs)[-n_instances:][::-1]
    return query_idx, X[query_idx]


class CommitteeLearner(CommitteeRegressor):
    def __init__(self,
                 estimator_type: str = 'random_forest',
                 n_estimators: int = 4,
                 query_strategy: Callable = max_std_sampling,
                 X_training: Optional[modALinput] = None,
                 y_training: Optional[modALinput] = None,
                 bootstrap_init: bool = False,
                 **estimator_kwargs):

        self.estimator_type = estimator_type.lower()
        self.n_estimators = n_estimators
        self.bootstrap_init = bootstrap_init
        self.estimator_kwargs = estimator_kwargs

        self.y_min = np.inf
        self.y_max = -np.inf

        base_estimator = self._create_base_estimator()

        learner_list = []

        if X_training is not None and y_training is not None:
            y_training = np.ravel(y_training)

            self.y_min = min(self.y_min, np.min(y_training))
            self.y_max = max(self.y_max, np.max(y_training))

            n_samples = len(X_training)

            for i in range(n_estimators):
                if bootstrap_init and n_samples > 0:
                    indices = np.random.choice(n_samples, size=n_samples, replace=True)
                    X_boot = X_training[indices]
                    y_boot = y_training[indices]
                else:
                    X_boot = X_training
                    y_boot = y_training

                estimator = self._create_base_estimator()
                learner = ActiveLearner(
                    estimator=estimator,
                    X_training=X_boot,
                    y_training=y_boot
                )
                learner_list.append(learner)
        else:
            for i in range(n_estimators):
                estimator = self._create_base_estimator()
                learner = ActiveLearner(estimator=estimator)
                learner_list.append(learner)

        super().__init__(
            learner_list=learner_list,
            query_strategy=query_strategy
        )

        if X_training is not None and y_training is not None:
            self.X_training = X_training
            self.y_training = np.ravel(y_training)
        else:
            self.X_training = None
            self.y_training = None

    def _create_base_estimator(self) -> BaseEstimator:
        if self.estimator_type == 'random_forest':
            return self._create_random_forest()
        elif self.estimator_type == 'lightgbm':
            return self._create_lightgbm()
        elif self.estimator_type == 'catboost':
            return self._create_catboost()
        elif self.estimator_type == 'xgboost':
            return self._create_xgboost()
        else:
            raise ValueError(f"不支持的估计器类型: {self.estimator_type}. "
                             f"支持的类型: random_forest, lightgbm, catboost, xgboost")

    def _create_random_forest(self) -> RandomForestRegressor:
        """创建 Random Forest 回归器"""
        default_params = {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': None
        }

        rf_params = {}
        for key, default_value in default_params.items():
            param_key = f'rf_{key}'
            if param_key in self.estimator_kwargs:
                rf_params[key] = self.estimator_kwargs[param_key]
            elif key in self.estimator_kwargs:
                rf_params[key] = self.estimator_kwargs[key]
            else:
                rf_params[key] = default_value

        return RandomForestRegressor(**rf_params)

    def _create_lightgbm(self) -> BaseEstimator:
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM 未安装。请使用 'pip install lightgbm' 安装。")

        default_params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': -1,
            'num_leaves': 31,
            'random_state': None,
            'verbose': -1
        }

        lgb_params = {}
        for key, default_value in default_params.items():
            param_key = f'lgb_{key}'
            if param_key in self.estimator_kwargs:
                lgb_params[key] = self.estimator_kwargs[param_key]
            elif key in self.estimator_kwargs:
                lgb_params[key] = self.estimator_kwargs[key]
            else:
                lgb_params[key] = default_value

        return lgb.LGBMRegressor(**lgb_params)

    def _create_catboost(self) -> BaseEstimator:
        if not CATBOOST_AVAILABLE:
            raise ImportError("CatBoost 未安装。请使用 'pip install catboost' 安装。")

        default_params = {
            'iterations': 100,
            'learning_rate': 0.1,
            'depth': 6,
            'random_state': None,
            'verbose': False
        }

        cat_params = {}
        for key, default_value in default_params.items():
            param_key = f'cat_{key}'
            if param_key in self.estimator_kwargs:
                cat_params[key] = self.estimator_kwargs[param_key]
            elif key in self.estimator_kwargs:
                cat_params[key] = self.estimator_kwargs[key]
            else:
                cat_params[key] = default_value

        return cb.CatBoostRegressor(**cat_params)

    def _create_xgboost(self) -> BaseEstimator:
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost 未安装。请使用 'pip install xgboost' 安装。")

        default_params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 6,
            'random_state': None,
            'verbosity': 0
        }

        xgb_params = {}
        for key, default_value in default_params.items():
            param_key = f'xgb_{key}'
            if param_key in self.estimator_kwargs:
                xgb_params[key] = self.estimator_kwargs[param_key]
            elif key in self.estimator_kwargs:
                xgb_params[key] = self.estimator_kwargs[key]
            else:
                xgb_params[key] = default_value

        return xgb.XGBRegressor(**xgb_params)

    def teach(self, X: modALinput, y: modALinput, bootstrap: bool = False,
              only_new: bool = False, **teach_kwargs) -> None:
        y = np.ravel(y)

        self.y_min = min(self.y_min, np.min(y))
        self.y_max = max(self.y_max, np.max(y))

        if self.X_training is None:
            self.X_training = X
            self.y_training = y
        else:
            self.X_training = data_vstack((self.X_training, X))
            self.y_training = np.concatenate([self.y_training, y])

        for learner in self.learner_list:
            if bootstrap:
                n_samples = len(X)
                indices = np.random.choice(n_samples, size=n_samples, replace=True)
                X_boot = X[indices]
                y_boot = y[indices]
            else:
                X_boot = X
                y_boot = y

            if only_new:
                learner.teach(X_boot, y_boot, **teach_kwargs)
            else:
                learner.teach(X_boot, y_boot, **teach_kwargs)

    def query(self, X_pool: modALinput, n_instances: int = 1,
              **query_kwargs) -> Union[Tuple[int, Any], Tuple[np.ndarray, Any]]:
        query_idx, query_inst = self.query_strategy(self, X_pool, n_instances=n_instances, **query_kwargs)
        return query_idx, query_inst

    def vote(self, X: modALinput, **predict_kwargs) -> np.ndarray:
        predictions = np.zeros((len(self.learner_list), len(X)))
        for i, learner in enumerate(self.learner_list):
            predictions[i] = learner.predict(X, **predict_kwargs)
        return predictions

    def predict(self, X: modALinput, **predict_kwargs) -> np.ndarray:
        predictions = self.vote(X, **predict_kwargs)
        return np.mean(predictions, axis=0)

    def score(self, X: modALinput, y: modALinput, metric: str = 'mse', **score_kwargs) -> float:
        y = np.ravel(y)
        y_pred = self.predict(X)

        if metric == 'mse':
            return mean_squared_error(y, y_pred)
        elif metric == 'rmse':
            return np.sqrt(mean_squared_error(y, y_pred))
        elif metric == 'mae':
            return np.mean(np.abs(y - y_pred))
        else:
            raise ValueError(f"不支持的评估指标: {metric}. 支持的指标: mse, rmse, mae")

    def get_disagreement(self, X: modALinput) -> np.ndarray:
        predictions = self.vote(X)
        return np.std(predictions, axis=0)

    def get_variance(self, X: modALinput) -> np.ndarray:
        predictions = self.vote(X)
        return np.var(predictions, axis=0)

    def get_min_max(self) -> Tuple[float, float]:
        return self.y_min, self.y_max

    def reset(self) -> None:
        self.X_training = None
        self.y_training = None
        self.y_min = np.inf
        self.y_max = -np.inf

        self.learner_list = []
        for i in range(self.n_estimators):
            estimator = self._create_base_estimator()
            learner = ActiveLearner(estimator=estimator)
            self.learner_list.append(learner)

    def save_state(self) -> dict:
        state = {
            'estimator_type': self.estimator_type,
            'n_estimators': self.n_estimators,
            'X_training': self.X_training,
            'y_training': self.y_training,
            'y_min': self.y_min,
            'y_max': self.y_max,
            'estimator_kwargs': self.estimator_kwargs
        }
        return state

    def load_state(self, state: dict) -> None:
        self.estimator_type = state['estimator_type']
        self.n_estimators = state['n_estimators']
        self.X_training = state['X_training']
        self.y_training = state['y_training']
        self.y_min = state['y_min']
        self.y_max = state['y_max']
        self.estimator_kwargs = state['estimator_kwargs']

        if self.X_training is not None and self.y_training is not None:
            self.reset()
            self.teach(self.X_training, self.y_training)

    def __repr__(self) -> str:
        return (f"CommitteeRegressorLearner(estimator_type='{self.estimator_type}', "
                f"n_estimators={self.n_estimators}, "
                f"n_training_samples={len(self.X_training) if self.X_training is not None else 0})")


def get_query_strategy(strategy_name: str) -> Callable:
    strategies = {
        'variance': variance_sampling,
        'std': std_sampling,
        'max_std': max_std_sampling
    }

    strategy_name = strategy_name.lower()
    if strategy_name not in strategies:
        raise ValueError(f"不支持的查询策略: {strategy_name}. "
                         f"支持的策略: {', '.join(strategies.keys())}")

    return strategies[strategy_name]
