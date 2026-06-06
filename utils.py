import csv
import os
import logging
import torch
import random
import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def worker_init(worker_init):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def read_entity(table_paths, skip=True, add_token=True):
    """
    Read entities from tables.
    Args:
        table_paths: 文件路径或路径列表
        skip: 是否跳过空值
        add_token: 是否添加COL/VAL标记
    Returns:
        实体列表
    """

    def read_csv_file(file_path):
        """读取单个CSV文件的辅助函数"""
        try:
            # 尝试UTF-8编码
            with open(file_path, 'r', encoding='utf-8') as f:
                return list(csv.reader(f))
        except UnicodeDecodeError:
            # 如果UTF-8失败，尝试GBK编码
            try:
                with open(file_path, 'r', encoding='gbk') as f:
                    return list(csv.reader(f))
            except UnicodeDecodeError:
                # 如果都失败，尝试忽略错误
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return list(csv.reader(f))

    entity_list = []

    if isinstance(table_paths, list):
        for table_path in table_paths:
            lines = read_csv_file(table_path)
            att = []
            for i, line in enumerate(lines):
                sentence = ''
                for j in range(1, len(line)):
                    if i == 0:
                        att.append(line[j])
                    elif skip and (line[j] == ''):
                        continue
                    elif add_token:
                        sentence += f'COL {att[j - 1]} VAL {line[j]} '
                    else:
                        sentence += f'{att[j - 1]} {line[j]} '
                if i != 0:
                    entity_list.append(sentence.strip())
    else:
        lines = read_csv_file(table_paths)
        att = []
        for i, line in enumerate(lines):
            sentence = ''
            for j in range(1, len(line)):
                if i == 0:
                    att.append(line[j])
                elif skip and (line[j] == ''):
                    continue
                elif add_token:
                    sentence += f'COL {att[j - 1]} VAL {line[j]} '
                else:
                    sentence += f'{att[j - 1]} {line[j]} '
            if i != 0:
                entity_list.append(sentence.strip())

    return entity_list


def evaluate(y_truth, y_pred_or_prob, scan_threshold=True):
    """
    Evaluate model.

    ⚠️ 重要：现在默认 y_pred_or_prob 传入的是“正类概率”(0~1)（来自 softmax[:,1]）。
    - scan_threshold=True：在 [0.10, 0.90] 扫阈值，返回最优F1对应的 P/R/F1（推荐）
    - scan_threshold=False：把 y_pred_or_prob 当作 0/1 标签直接算（兼容旧逻辑）
    """
    y_true = np.asarray(y_truth, dtype=int)

    # 兼容：如果还是传了 0/1 预测，也能跑
    y_arr = np.asarray(y_pred_or_prob)

    # 如果不扫阈值，就按原来方式直接评估
    if not scan_threshold:
        y_hat = y_arr.astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_hat, average='binary', zero_division=0
        )
        return float(p), float(r), float(f1)

    # 扫阈值：把输入当成概率
    y_prob = y_arr.astype(float)

    best_f1 = -1.0
    best_p, best_r, best_t = 0.0, 0.0, 0.5

    # 你也可以把范围加宽到 0.01~0.99；这里用 0.10~0.90 更稳、更常用
    for t in np.arange(0.10, 0.91, 0.01):
        y_hat = (y_prob >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_hat, average='binary', zero_division=0
        )
        if f1 > best_f1:
            best_f1 = float(f1)
            best_p = float(p)
            best_r = float(r)
            best_t = float(t)

    logging.info(f"[BEST] threshold={best_t:.2f} P={best_p:.4f} R={best_r:.4f} F1={best_f1:.4f}")
    return best_p, best_r, best_f1


def set_logger(name):
    """
    Write logs to checkpoint and console.
    """
    # 确保日志目录存在
    log_dir = './log'
    os.makedirs(log_dir, exist_ok=True)

    # 替换文件名中的非法字符（如冒号）
    safe_name = name.replace(':', '_')  # 将冒号替换为下划线
    log_file = os.path.join(log_dir, safe_name)  # 使用安全文件名

    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_file,
        filemode='w'
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)


def get_tokenizer(lm='bert'):
    """Return the tokenizer. Initialize it if not initialized.

    Args:
        lm (string): the name of the language model (bert, albert, or distilbert)
    Returns:
        BertTokenizer or DistilBertTokenizer or AlbertTokenizer
    """
    tokenizer = None
    if lm == 'bert':
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    elif lm == 'roberta':
        from transformers import RobertaTokenizer
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    elif lm == 'xlnet':
        from transformers import XLNetTokenizer
        tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
    return tokenizer
