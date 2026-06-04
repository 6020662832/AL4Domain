import argparse
import importlib
import json
import argparse
from utils.data_manager import DataManager
from utils import factory
import numpy as np
import matplotlib.pyplot as plt
import os
import re
from pathlib import Path
import csv
import time
import tempfile
import zipfile
import shutil
from filelock import FileLock
from pathlib import Path
import pandas as pd
import glob
from utils.custom_data import CustomDataset


STATUS_FILE = "./interaction/status.json"
LOCK_FILE = STATUS_FILE + ".lock"

def safe_write_status(data):
    with FileLock(LOCK_FILE):
        # 临时文件写入
        dir_path = "./interaction"
        with tempfile.NamedTemporaryFile("w", delete=False, dir=dir_path) as tmp:
            tmp_path = tmp.name
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
            # 原子替换
            os.replace(tmp_path, STATUS_FILE)

def import_class_from_file(file_path, class_name):
    module_name = f"dynamic_module_{hash(file_path)}"

    spec = importlib.util.spec_from_file_location(module_name, file_path)

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return getattr(module, class_name)

def save_ckpt(parsed_args):
    #########
    log_file_path = '/home/wan/PycharmProjects/modAL_catalyst/test/checkpoint/log.log'  # 修改为实际日志文件路径
    # 定义目标路径的正则表达式
    pattern = r"LightningTrainer log directory: (.+)"
    # 打开并读取日志文件
    with open(log_file_path, 'r') as log_file:
        # 逐行读取文件内容
        for line in log_file:
            # 搜索包含路径的行
            match = re.search(pattern, line)
            if match:
                # 提取路径
                log_directory = match.group(1).replace('.', '')

                print(f"LightningTrainer log directory: {log_directory}")
    if log_directory:
        # 递归查找所有子目录中的 .ckpt 文件
        ckpt_files = [
            os.path.abspath(os.path.join(root, file))
            for root, _, files in os.walk(log_directory)
            for file in files if file.endswith('.ckpt')
        ]

        # 输出所有.ckpt文件的绝对路径
        if ckpt_files:
            print("\nFound .ckpt files:")
            parsed_args['inference_ckpt_path'] = ckpt_files[0]
            for ckpt in ckpt_files:
                print(ckpt)
        else:
            print("\nNo .ckpt files found in the directory.")
    else:
        print("Could not find the log directory in the log file.")


# def run_Bayesian(args):
#     # 读取数据
#     X = np.linspace(0, 20, args.get('num_train')).reshape(-1, 1)
#     y = np.sin(X) / 2 - ((10 - X) ** 2) / 50 + 2
#
#     data = {
#     'X': X,
#     'y': y
#     }
#
#     learner = factory.get_model(args["learner_type"], data, args)
#
#     print(f"\n初始状态:")
#     print(f"  训练集大小: {len(learner.X_training)}")
#     print(f"  当前最优值: {learner.y_training.max():.4f}")
#     print(f"  当前最优点: X = {learner.X_training[learner.y_training.argmax(), 0]:.4f}")
#
#     n_instances = args.get('query_number', 5)
#
#     for idx in range(args["cycles"]):
#         print(f"\n第 {idx + 1} 轮:")
#         query_idx, query_inst = learner.query(X, n_instances=n_instances)
#         learner.teach(X[query_idx], y[query_idx])
#         # print(query_idx,query_inst)
#         # 简洁打印
#
#         # 单行打印所有点
#         x_vals = ", ".join([f"{x[0]:.4f}" for x in query_inst])
#         y_vals = ", ".join([f"{y[idx, 0]:.4f}" for idx in query_idx])
#         indices = ", ".join([str(idx) for idx in query_idx])
#
#         print(f"  选择点索引: [{indices}]")
#         print(f"  对应X值: [{x_vals}]")
#         print(f"  对应Y值: [{y_vals}]")
#
#         print(f"  训练集大小: {len(learner.X_training)} | 最优值: {learner.y_training.max():.4f}")

def run_Bayesian(args):
    """
    贝叶斯优化主动学习流程

    输入参数（通过 args 字典）:
        - initial_data_dir: 包含初始数据zip的目录路径
        - cycles: 主动学习轮数
        - n_instances: 每轮查询的样本数量
        - save_dir: 输出目录（保存待标注数据和状态文件）
        - start: 初始已标注样本数量（可选）
        - learner_type: 学习器类型（默认 "BayesianOptimizer"）
        - model: 模型类型（默认 "BayesianOptimizer"）

    输出:
        - 每轮将待标注样本索引保存到 zip 文件
        - 更新 status.json 状态文件
        - 等待用户上传标注结果并继续训练

    工作流程:
        1. 从 zip 文件加载初始数据（X, 初始索引, 初始标签）
        2. 初始化贝叶斯优化器
        3. 循环每一轮:
           a. 在未标注样本中查询最有价值的样本
           b. 保存查询结果到 zip 文件
           c. 更新状态为 "waiting"
           d. 等待用户上传标注结果
           e. 加载标注结果并更新模型
           f. 更新状态为 "completed"
        4. 输出最终的最优点和最优值
    """
    # ===========================
    # 1. 加载初始数据
    # ===========================
    initial_data_dir = args.get('initial_data_dir', None)

    if not initial_data_dir:
        raise ValueError("必须提供 initial_data_dir 参数（包含initial数据zip的目录）")

    # 从zip文件加载完整数据集X、初始标注索引和标签
    X, initial_indices, initial_y, initial_zip_path = load_initial_data_from_zip(initial_data_dir)
    total_n_samples = X.shape[0]

    print(f"[INFO] 数据维度: {X.shape}")
    print(f"[INFO] 初始标注数据路径: {initial_zip_path}")

    # ===========================
    # 2. 维护标注状态
    # ===========================
    # 已标注样本索引集合
    labeled_indices = set(int(i) for i in initial_indices)
    # 已标注数据字典 {索引: 标签值}
    labeled_data = {int(idx): float(label) for idx, label in zip(initial_indices, initial_y)}
    # 未标注样本索引集合
    unlabeled_indices = set(range(total_n_samples)) - labeled_indices

    # 对初始数据按索引排序（确保数据顺序一致）
    initial_indices_sorted = np.array(sorted(labeled_indices))
    initial_y_sorted = np.array([labeled_data[idx] for idx in initial_indices_sorted])

    # ===========================
    # 3. 初始化贝叶斯优化器
    # ===========================
    # 准备初始训练数据

    data = {
        'X': X[initial_indices_sorted],
        'y': initial_y_sorted
    }

    learner = factory.get_model(
        args.get("learner_type", "Bayesian_optimizer"),
        data,
        args
    )

    # 输出初始状态
    print(f"\n[INFO] 初始状态:")
    print(f"  训练集大小: {len(learner.X_training)}")
    print(f"  当前最优值: {learner.y_max:.4f}")

    # 获取当前最优点
    best_x_str = "[" + ", ".join([f"{v:.4f}" for v in learner.X_max.flatten()]) + "]"
    print(f"  当前最优点: X = {best_x_str}")

    # ===========================
    # 4. 配置主动学习参数
    # ===========================
    n_instances = args.get('query_number', 5)
    cycles = args.get('cycles', 1)

    output_dir = args.get('save_dir', './interaction/output')
    input_dir = './interaction/input'

    # 状态文件路径
    status_file = os.path.join(output_dir, 'status.json')
    os.makedirs(output_dir, exist_ok=True)
    status_data = []

    print(f"\n[INFO] 开始主动学习，共 {cycles} 轮，每轮查询 {n_instances} 个样本。")
    print(f"[INFO] 输出目录: {output_dir}")
    print(f"[INFO] 输入目录: {input_dir}")

    # 已标注样本数量
    inquired_num = args.get('start', len(initial_indices))

    # ===========================
    # 5. 主动学习循环
    # ===========================
    for round_idx in range(cycles):
        # 检查是否还有未标注样本
        if not unlabeled_indices:
            print(f"\n[INFO] 未标注样本已耗尽，在第 {round_idx + 1} 轮前结束。")
            break

        round_id = round_idx + 1
        print(f"\n[ROUND {round_id}]")

        actual_n_instances = min(n_instances, len(unlabeled_indices))
        print(f"[INFO] 实际查询样本数量为 {actual_n_instances} 个")
        unlabeled_indices_array = np.array(sorted(unlabeled_indices))
        X_unlabeled = X[unlabeled_indices_array]

        query_idx_in_unlabeled, query_inst = learner.query(
            X_unlabeled,
            n_instances=actual_n_instances
        )

        if np.isscalar(query_idx_in_unlabeled):
            query_idx_in_unlabeled = np.array([int(query_idx_in_unlabeled)])
        else:
            query_idx_in_unlabeled = np.array(query_idx_in_unlabeled, dtype=int)

        query_idx = unlabeled_indices_array[query_idx_in_unlabeled]

        to_label_zip_path = save_query_to_zip(round_id, query_idx, output_dir)

        print(f"  候选池大小: {len(unlabeled_indices)}")
        print(f"  查询数量: {len(query_idx)}")
        print(f"  查询样本索引: {list(map(int, query_idx))}")

        round_status = {
            "id": round_id,
            "status": "waiting",
            "waiting_label_dataset_path": to_label_zip_path,
            "mark_dataset_path": f"./interaction/input/round_{round_id}/labeled.zip",
            "candidate_pool_size": f"{len(unlabeled_indices)}",
            "inquired_data_number": f"{inquired_num}",
            "round_query_sample_index": f"{list(map(int, query_idx))}"
        }
        status_data.append(round_status)

        safe_write_status(status_data)

        print(f"  [STATUS] 已更新 status.json (status: waiting)")
        print(f"  [提示] 请将标注后的文件上传到: {input_dir}/round_{round_id}/")

        marked_zip_path = wait_for_upload_done(round_id, input_dir, check_interval=5)
        print(f"  检测到标注文件: {marked_zip_path}")

        csv_idx, new_labels = load_labels_from_zip(marked_zip_path)

        # 教学（更新模型）
        learner.teach(X[csv_idx], new_labels)

        # 更新已标注/未标注集合
        inquired_num += actual_n_instances
        for idx_val, label_val in zip(csv_idx, new_labels):
            idx_int = int(idx_val)
            labeled_indices.add(idx_int)
            labeled_data[idx_int] = float(label_val)
            if idx_int in unlabeled_indices:
                unlabeled_indices.remove(idx_int)

        status_data[round_idx]["status"] = "completed"
        status_data[round_idx]["candidate_pool_size"] = len(unlabeled_indices)
        status_data[round_idx]["inquired_data_number"] = inquired_num

        safe_write_status(status_data)

        print(f"  [STATUS] 已更新 status.json (status: completed)")

        print(f"  当前已标注样本数: {len(labeled_indices)} / {total_n_samples}")
        print(f"  当前最优值: {learner.y_max:.4f}")

        best_x_str = "[" + ", ".join([f"{v:.4f}" for v in learner.X_max.flatten()]) + "]"
        print(f"  当前最优点: X = {best_x_str}")

    print("\n[INFO] 贝叶斯优化主动学习完成。")
    print(f"[INFO] 最终最优值: {learner.y_max:.4f}")
    best_x_final = "[" + ", ".join([f"{v:.4f}" for v in learner.X_max.flatten()]) + "]"
    print(f"[INFO] 最终最优点: X = {best_x_final}")
    print(f"[INFO] 总标注样本数: {len(labeled_indices)} / {total_n_samples}")

def run_catalyst(args):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, required=False, default='oracle0', help='Name of the experiment.')
    parser.add_argument('--fintune_data_dir', type=str, required=False, default='catalyst/Dataset/Oracle0',
                        help='Path to the data directory.')
    parser.add_argument('--fintune_output_dir', type=str, required=False, default='catalyst/test_out',
                        help='Path to the output directory.')
    parser.add_argument('--fintune_ckpt_path', type=str, required=False, default='catalyst/jmp-l.pt',
                        help='Path to the checkpoint file.')
    parser.add_argument('--if5fold', type=int, default=0, help='if use 5fold cross validation.')
    parser.add_argument('--batch', type=int, default=2, help='batch size.')
    parser.add_argument("--query_strategy", default='coreset', type=str, help="查询策略")

    parser.add_argument("--inference_ckpt_path", type=Path, required=False,
                        default='/home/wan/PycharmProjects/singlemetal_Cl-main/lightning_logs/gx2x52ro/oracle0/gx2x52ro/checkpoints/epoch=57-step=928.ckpt',
                        help="Path of saved the ckpt")
    parser.add_argument("--inference_src_path", type=Path, required=False,
                        default='catalyst/Dataset/ALL_INF/inference/',
                        help="Path of saved the lmdb dataset")
    parser.add_argument("--inference_out_path", type=Path, required=False, default='catalyst/inf_result/oracle0',
                        help="Path to save the screen result")
    parser.add_argument("--stats", type=Path, required=False, default='catalyst/Dataset/Oracle0/stats.npy',
                        help="Path of saved the stats")
    parser.add_argument("--inference_backbone_out", type=int, default=1, required=False,
                        help="Path of saved the config")

    parser.add_argument('--sample_num', type=int, default=5, help='Number of samples to select')
    parser.add_argument('--last_ids_path', type=str, default='catalyst/SamplePoint',
                        help='Path to selected ids from cycle 0')

    parsed_args = parser.parse_args()

    for key, value in args.items():
        if value is not None:  # 只有在传入的参数不为 None 时，才会更新
            setattr(parsed_args, key, value)
    parsed_args = vars(parsed_args)

    learner = factory.get_model(args["learner_type"], parsed_args)

    for idx in range(args["cycles"]):
        learner.teach(parsed_args)
        save_ckpt(parsed_args)
        parsed_args['features_path'] = f'catalyst/Backbone_output/oracle{idx}/backbone_out.npy'
        parsed_args['save_selected_dir'] = f'catalyst/SamplePoint/test/oracle{idx}'
        learner.query(parsed_args, idx=idx)

    parsed_args['inference_backbone_out'] = 1
    predictions = learner.score(parsed_args)

def run_catalyst(args):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, required=False, default='oracle0', help='Name of the experiment.')
    parser.add_argument('--fintune_data_dir', type=str, required=False, default='catalyst/Dataset/Oracle0',
                        help='Path to the data directory.')
    parser.add_argument('--fintune_output_dir', type=str, required=False, default='catalyst/test_out',
                        help='Path to the output directory.')
    parser.add_argument('--fintune_ckpt_path', type=str, required=False, default='catalyst/jmp-l.pt',
                        help='Path to the checkpoint file.')
    parser.add_argument('--if5fold', type=int, default=0, help='if use 5fold cross validation.')
    parser.add_argument('--batch', type=int, default=2, help='batch size.')
    parser.add_argument("--query_strategy", default='coreset', type=str, help="查询策略")

    parser.add_argument("--inference_ckpt_path", type=Path, required=False,
                        default='/home/wan/PycharmProjects/singlemetal_Cl-main/lightning_logs/gx2x52ro/oracle0/gx2x52ro/checkpoints/epoch=57-step=928.ckpt',
                        help="Path of saved the ckpt")
    parser.add_argument("--inference_src_path", type=Path, required=False, default='catalyst/Dataset/ALL_INF/inference/',
                        help="Path of saved the lmdb dataset")
    parser.add_argument("--inference_out_path", type=Path, required=False, default='catalyst/inf_result/oracle0',
                        help="Path to save the screen result")
    parser.add_argument("--stats", type=Path, required=False, default='catalyst/Dataset/Oracle0/stats.npy',
                        help="Path of saved the stats")
    parser.add_argument("--inference_backbone_out", type=int, default=1, required=False, help="Path of saved the config")

    parser.add_argument('--sample_num', type=int, default=5, help='Number of samples to select')
    parser.add_argument('--last_ids_path', type=str, default='catalyst/SamplePoint', help='Path to selected ids from cycle 0')


    parsed_args = parser.parse_args()

    for key, value in args.items():
        if value is not None:  # 只有在传入的参数不为 None 时，才会更新
            setattr(parsed_args, key, value)
    parsed_args = vars(parsed_args)

    learner = factory.get_model(args["learner_type"], parsed_args)

    for idx in range(args["cycles"]):
        learner.teach(parsed_args)
        save_ckpt(parsed_args)
        parsed_args['features_path']= f'catalyst/Backbone_output/oracle{idx}/backbone_out.npy'
        parsed_args['save_selected_dir'] = f'catalyst/SamplePoint/test/oracle{idx}'
        learner.query(parsed_args, idx=idx)

    parsed_args['inference_backbone_out'] = 1
    predictions = learner.score(parsed_args)


def run(args):
    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args,
    )
    learner = factory.get_model(args["learner_type"], data_manager, args)

    for idx in range(args["cycles"]):
        learner.teach()
        learner.query(None, idx=idx)

        # output accuracy
        model_accuracy = learner.score()
        # the final accuracy score
        print('Accuracy after query {n}: {acc:0.1f}'.format(n=idx + 1, acc=model_accuracy))


def load_initial_X_from_csv(path, dtype=str):
    X = np.genfromtxt(path, delimiter=',', dtype=dtype)
    if X.ndim == 1:
        # 只有一列时，形状可能为 (n_samples,)
        X = X.reshape(-1, 1)
    return X


def load_indices_and_labels_from_csv(path, as_float_label=True):
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if len(rows) < 2:
        raise ValueError("标签 CSV 至少需要两行（第一行 idx，第二行 label）")

    idx_row = [int(v) for v in rows[0] if v.strip() != '']
    raw_labels = [v.strip() for v in rows[1] if v.strip() != '']

    if len(idx_row) != len(raw_labels):
        raise ValueError("标签 CSV 中 idx 数量与标签数量不一致！")

    if as_float_label:
        labels = np.array([float(v) for v in raw_labels])
    else:
        labels = np.array(raw_labels, dtype=object)

    return np.array(idx_row, dtype=int), labels


def save_query_indices_csv(round_idx, indices, save_dir, prefix="query"):
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{prefix}_round_{round_idx}_query_indices.csv"
    filepath = os.path.join(save_dir, filename)

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(list(map(int, indices)))

    return filepath


def load_initial_data_from_zip(zip_dir):
    dataset_dir = Path(zip_dir)
    zip_files = list(dataset_dir.glob('*.zip'))
    if not zip_files:
        raise FileNotFoundError(f"在目录 {dataset_dir} 中未找到zip文件")

    zip_path = zip_files[0]
    print(f"[INFO] 从zip文件加载数据: {zip_path}")

    extract_dir = tempfile.mkdtemp(prefix='initial_data_')

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)

        input_csv_path = os.path.join(extract_dir, 'initial_input.csv')
        if not os.path.exists(input_csv_path):
            raise FileNotFoundError(f"未找到 initial_input.csv")

        df_input = pd.read_csv(input_csv_path, header=None)
        X = df_input.to_numpy()

        label_csv_path = os.path.join(extract_dir, 'initial_label.csv')
        if not os.path.exists(label_csv_path):
            raise FileNotFoundError(f"未找到 initial_label.csv")

        df_label = pd.read_csv(label_csv_path, header=None)

        initial_indices = df_label.iloc[0, :].to_numpy().astype(int)
        initial_y = df_label.iloc[1, :].to_numpy()

        print(f"[INFO] 总样本数: {len(X)}, 初始标注数: {len(initial_indices)}")
        print(f"[INFO] 已标注样本索引: {initial_indices}")
        print(f"[INFO] 对应标签值: {initial_y}")

    finally:
        shutil.rmtree(extract_dir)

    return X, initial_indices, initial_y, str(zip_path)


def save_query_to_zip(round_idx, indices, save_dir):
    output_round_dir = os.path.join(save_dir, f"round_{round_idx}")
    os.makedirs(output_round_dir, exist_ok=True)

    csv_path = os.path.join(output_round_dir, 'to_label.csv')

    with open(csv_path, 'w') as f:
        f.write(','.join(map(str, indices)) + '\n')

    zip_path = os.path.join(output_round_dir, 'to_label.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(csv_path, arcname='to_label.csv')

    os.remove(csv_path)

    print(f"[INFO] 已保存待标注数据到: {zip_path}")
    print(f"[INFO] 待标注样本索引: {indices}")

    return zip_path


def wait_for_upload_done(round_idx, input_dir, check_interval=3):
    input_round_dir = os.path.join(input_dir, f"round_{round_idx}")
    os.makedirs(input_round_dir, exist_ok=True)

    upload_done_file = os.path.join(input_round_dir, '.upload_done')
    print(f"[INFO] 等待上传完成标记: {upload_done_file}")

    while not os.path.exists(upload_done_file):
        time.sleep(check_interval)
        print(".", end="", flush=True)

    print(f"\n[INFO] 检测到上传完成标记")

    labeled_zip_path = os.path.join(input_round_dir, 'labeled.zip')
    if not labeled_zip_path:
        raise FileNotFoundError(f"未在 {input_round_dir} 中找到 labeled.zip 文件")

    return labeled_zip_path


def load_labels_from_zip(marked_zip_path):
    extract_dir = tempfile.mkdtemp(prefix='marked_data_')

    try:
        with zipfile.ZipFile(marked_zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)

        csv_files = list(Path(extract_dir).glob('*.csv'))
        if not csv_files:
            raise FileNotFoundError(f"未在zip中找到CSV文件")

        df = pd.read_csv(csv_files[0], header=None)

        if df.shape[0] < 2:
            raise ValueError(f"标注CSV格式错误，至少需要2行（索引行+标签行）")

        indices = df.iloc[0, :].to_numpy().astype(int)
        labels = df.iloc[1, :].to_numpy()

        print(f"[INFO] 从 {csv_files[0].name} 加载了 {len(labels)} 个标签")
        print(f"[INFO] 标注样本索引: {indices}")
        print(f"[INFO] 标注标签值: {labels}")

    finally:
        shutil.rmtree(extract_dir)

    return indices, labels


def run_Committee(args):
    initial_data_dir = args.get('initial_data_dir', None)

    if not initial_data_dir:
        raise ValueError("必须提供 initial_data_dir 参数（包含initial数据zip的目录）")

    input_dir = './interaction/input'
    # marked_zip_path = wait_for_upload_done(0, input_dir, check_interval=5)
    X, initial_indices, initial_y, initial_zip_path = load_initial_data_from_zip(initial_data_dir)
    total_n_samples = X.shape[0]

    labeled_indices = set(int(i) for i in initial_indices)
    labeled_data = {int(idx): float(label) for idx, label in zip(initial_indices, initial_y)}
    unlabeled_indices = set(range(total_n_samples)) - labeled_indices

    initial_indices_sorted = np.array(sorted(labeled_indices))
    initial_y_sorted = np.array([labeled_data[idx] for idx in initial_indices_sorted])

    data = {
        'X': X[initial_indices_sorted],
        'y': initial_y_sorted
    }

    learner = factory.get_model(
        args.get("learner_type", "Committee"),
        data,
        args
    )

    n_instances = args.get('query_number', 1)
    cycles = args.get('cycles', 1)

    output_dir = args.get('save_dir', './interaction/output')

    status_file = os.path.join(output_dir, 'status.json')
    os.makedirs(output_dir, exist_ok=True)
    status_data = []

    print(f"\n[INFO] 开始主动学习，共 {cycles} 轮，每轮查询 {n_instances} 个样本。")
    print(f"[INFO] 输出目录: {output_dir}")
    print(f"[INFO] 输入目录: {input_dir}")

    inquired_num = args.get('start', None)


    for round_idx in range(cycles):
        if not unlabeled_indices:
            print(f"\n[INFO] 未标注样本已耗尽，在第 {round_idx + 1} 轮前结束。")
            break

        round_id = round_idx + 1
        print(f"\n[ROUND {round_id}]")

        actual_n_instances = min(n_instances, len(unlabeled_indices))
        print(f"[INFO] 实际标注样本数量为 {actual_n_instances} 个")
        unlabeled_indices_array = np.array(sorted(unlabeled_indices))
        X_unlabeled = X[unlabeled_indices_array]

        query_idx_in_unlabeled, query_inst = learner.query(
            X_unlabeled,
            n_instances=actual_n_instances
        )

        if np.isscalar(query_idx_in_unlabeled):
            query_idx_in_unlabeled = np.array([int(query_idx_in_unlabeled)])
        else:
            query_idx_in_unlabeled = np.array(query_idx_in_unlabeled, dtype=int)

        query_idx = unlabeled_indices_array[query_idx_in_unlabeled]

        to_label_zip_path = save_query_to_zip(round_id, query_idx, output_dir)

        print(f"  候选池大小: {len(unlabeled_indices)}")
        print(f"  查询数量: {len(query_idx)}")
        print(f"  查询样本索引: {list(map(int, query_idx))}")

        round_status = {
            "id": round_id,
            "status": "waiting",
            "waiting_label_dataset_path": to_label_zip_path,
            "mark_dataset_path": f"./interaction/input/round_{round_id}/labeled.zip",
            "candidate_pool_size": f"{len(unlabeled_indices)}",
            "inquired_data_number": f"{inquired_num}",
            "round_query_sample_index": f"{list(map(int, query_idx))}"
        }
        status_data.append(round_status)

        with open(status_file, 'w', encoding='utf-8') as f:
            json.dump(status_data, f, ensure_ascii=False, indent=2)

        print(f"  [STATUS] 已更新 status.json (status: waiting)")
        print(f"  [提示] 请将标注后的文件上传到: {input_dir}/round_{round_id}/")

        marked_zip_path = wait_for_upload_done(round_id, input_dir, check_interval=5)
        print(f"  检测到标注文件: {marked_zip_path}")

        csv_idx, new_labels = load_labels_from_zip(marked_zip_path)

        with open(status_file, 'w', encoding='utf-8') as f:
            json.dump(status_data, f, ensure_ascii=False, indent=2)

        print(f"  [STATUS] 已更新 status.json (status: completed)")

        inquired_num = inquired_num + actual_n_instances
        learner.teach(X[csv_idx], new_labels)

        for idx_val, label_val in zip(csv_idx, new_labels):
            idx_int = int(idx_val)
            labeled_indices.add(idx_int)
            labeled_data[idx_int] = float(label_val)
            if idx_int in unlabeled_indices:
                unlabeled_indices.remove(idx_int)

        # status_data[round_idx]["mark_dataset_path"] = marked_zip_path
        status_data[round_idx]["status"] = "completed"
        status_data[round_idx]["candidate_pool_size"] = len(unlabeled_indices)
        status_data[round_idx]["inquired_data_number"] = inquired_num

        labeled_idx_array = np.array(sorted(labeled_indices))
        labeled_y_array = np.array([labeled_data[idx] for idx in labeled_idx_array])
        train_pred = learner.predict(X[labeled_idx_array])
        train_mse = np.mean((train_pred - labeled_y_array) ** 2)

        print(f"  当前已标注样本数: {len(labeled_indices)} / {total_n_samples}")

    print("\n[INFO] 主动学习完成。")

def run_seg(args):
    DATASETS = '0.25'
    IMAGE_PATH = '/home/wan/PycharmProjects/modAL/data/seg/data/{}'.format(DATASETS)
    train_img_list = np.array(glob.glob('{}/{}/*.jpg'.format(IMAGE_PATH, 'train'))).tolist()
    valid_img_list = np.array(glob.glob('{}/{}/*.jpg'.format(IMAGE_PATH, 'valid'))).tolist()

    print('Train nums: {}, Valid nums: {}.'.format(len(train_img_list), len(valid_img_list)))

    train_dataset = CustomDataset(train_img_list, dim=256, data_type='train')
    valid_dataset = CustomDataset(valid_img_list, dim=256, data_type='valid')

    data = train_dataset, valid_dataset
    learner = factory.get_model(args["learner_type"], data, args)

    output_dir = args.get('save_dir', './interaction/seg/output')
    input_dir = './interaction/seg/input'
    status_file = os.path.join(output_dir, 'status.json')
    os.makedirs(output_dir, exist_ok=True)
    status_data = []
    inquired_num = args.get('start', None)
    for round_id in range(args["cycles"]):
        round_idx = round_id + 1
        learner.teach()

        query_idx = learner.query(None, idx=round_idx)
        # output accuracy
        model_accuracy = learner.score()
        print('Accuracy after query {n}: {acc:0.1f}'.format(n=round_idx + 1, acc=model_accuracy))
        query_img_array = np.array(train_img_list)[query_idx]
        to_label_zip_path = save_query_to_zip(round_idx, query_img_array, output_dir)
        unlabeled_num = args["num_train"]-inquired_num
        round_status = {
            "id": round_idx,
            "model_accuracy": model_accuracy,
            "status": "waiting",
            "waiting_label_dataset_path": to_label_zip_path,
            "mark_dataset_path": f"./interaction/input/round_{round_idx}/labeled.zip",
            "candidate_pool_size": f"{unlabeled_num}",
            "inquired_data_number": f"{inquired_num}",
            "round_query_sample_index": f"{list(map(int, query_idx))}"
        }
        status_data.append(round_status)

        with open(status_file, 'w', encoding='utf-8') as f:
            json.dump(status_data, f, ensure_ascii=False, indent=2)
        print(f"  [STATUS] 已更新 status.json (status: waiting)")
        print(f"  [提示] 请将标注后的文件上传到: {input_dir}/round_{round_idx}/")

        marked_zip_path = wait_for_upload_done(round_idx, input_dir, check_interval=5)
        print(f"  检测到标注文件: {marked_zip_path}")
        inquired_num = inquired_num + args["query_number"]
        with open(status_file, 'w', encoding='utf-8') as f:
            json.dump(status_data, f, ensure_ascii=False, indent=2)
        print(f"  [STATUS] 已更新 status.json (status: completed)")
        # the final accuracy score


def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reproduce of multiple active learning algorthms.')
    parser.add_argument("--learner_type", type=str, default='Segment', help="分类算法")
    parser.add_argument("--dataset", type=str, default='cifar10', help="分类算法")

    parser.add_argument("--model", type=str, default='resnet18', help="使用的模型架构")
    parser.add_argument("--class_num", type=int, default=100, help="类别数量")
    parser.add_argument("--num_train", type=int, default=50000, help="训练集总样本数")
    parser.add_argument("--subset", type=int, default=25000, help="子集大小")
    parser.add_argument("--batch_size", type=int, default=128, help="批次大小")
    parser.add_argument("--start", type=int, default=5000, help="初始标记样本数")
    parser.add_argument("--query_number", type=int, default=2500, help="每次查询的样本数")
    parser.add_argument("--cycles", type=int, default=7, help="主动学习循环次数")
    parser.add_argument("--query_strategy", type=str, default='margin',
                        help="查询策略")
    parser.add_argument("--epoch_num", type=int, default=2, help="每个循环的训练epoch数")
    parser.add_argument("--lr", type=float, default=0.1, help="学习率")
    parser.add_argument("--momentum", type=float, default=0.9, help="动量")
    parser.add_argument("--wdecay", type=float, default=5e-4, help="权重衰减")
    parser.add_argument("--milestones", nargs='+', type=int, default=[160],
                        help="学习率调整的里程碑epoch")
    parser.add_argument("--trade_off", type=float, default=0.1, help="平衡系数")
    parser.add_argument("--n_estimators", type=int, default=4, help="委员会数目")

    args = parser.parse_args()
    dataset_configs = {
        "cifar10": "./config/cifar10.json",
        "cifar100": "./config/cifar100.json",
        "caltech101": "./config/caltech101.json",
        "imagenet100": "./config/imagenet100.json",
        "audioset20k": "./config/audioset20k.json",
        "esc50": "./config/esc50.json",
        "urbansound8k": "./config/urbansound8k.json",
        "cityscapes": "./config/cityscapes.json",
        "Bayesian_optimizer": "./config/bayesian_optimizer.json",
        "Committee": "./config_original/committee.json",
        "Segment": "./config/segment.json"
    }
    if args.learner_type in dataset_configs:
        args.config = dataset_configs[args.learner_type]
    elif args.dataset in dataset_configs and args.learner_type == "deepAL":
        args.config = dataset_configs[args.dataset]
    param = load_json(args.config)
    args = vars(args)  # Converting argparse Namespace to a dict.
    args.update(param)

    if args["learner_type"] == "deepAL":
        run(args)
    elif args["learner_type"] == "Bayesian_optimizer":
        run_Bayesian(args)
    elif args["model"] == "GemNet-OC":
        run_catalyst(args)
    elif args["learner_type"] == "Committee":
        run_Committee(args)
    elif args["learner_type"] == "Segment":
        run_seg(args)