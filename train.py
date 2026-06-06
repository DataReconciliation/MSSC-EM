print(">>> train.py imported OK")
import logging
logging.basicConfig(level=logging.INFO)
print(">>> logging set to INFO")
import csv
from pathlib import Path
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
from torch.utils.data import DataLoader
from transformers import AdamW
from apex import amp
from dataloader import TrainDataset, TestDataset
from model import LMNet
from utils import *


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description='Training and Testing Models.',
        usage='train.py [<args>] [-h | --help]'
    )

    parser.add_argument('--vis_device', type=str, default='0')

    parser.add_argument('--data_name', type=str, default='Structured/iTunes-Amazon')
    parser.add_argument('--save_model', action='store_true')

    parser.add_argument('--scheduler', default=False)
    parser.add_argument('--no_fp16', action='store_true', help='disable fp16')

    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--n_epoch', type=int, default=40)

    parser.add_argument('--literal', action='store_true')
    parser.add_argument('--digital', action='store_true')
    parser.add_argument('--structure', action='store_true')
    parser.add_argument('--name', action='store_true')

    parser.add_argument('--skip', default=True)
    parser.add_argument('--add_token', default=True)

    parser.add_argument('--seed', default=2021, type=int)

    # RAG增强相关参数
    parser.add_argument('--use_rag', action='store_true', help='启用RAG信息增强')
    parser.add_argument('--knowledge_base_path', type=str, default=None, help='知识库文件路径（可选）')
    parser.add_argument('--rag_top_k', type=int, default=3, help='RAG检索top-k个知识')

    args = parser.parse_args(args)

    return args


def train(model, train_set, optimizer, scheduler=None, fp16=True):
    """
    Perform one epoch of the training process.

    Args:
    model: the current model
    train_set: the training dataset
    optimizer: the optimizer for training (e.g., Adam)
    scheduler: the scheduler for training
    batch_size (int, optional): the batch size
    fp16 (boolean): whether to use fp16

    Returns:
        None
    """
    # 优化：添加pin_memory加速GPU传输，优化num_workers
    iterator = DataLoader(
        dataset=train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # ✅ Windows 下先用 0，最稳
        pin_memory=False,  # ✅ num_workers=0 时关掉也行（避免卡）
        collate_fn=TrainDataset.pad,
        # worker_init_fn=worker_init,  # ✅ 先注释掉，避免子进程/随机种子问题
        # persistent_workers=True      # ✅ num_workers=0 不能开；而且 Windows 下容易出问题
    )
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.5, 1.0], device=device))
    dist_criterion = nn.CosineEmbeddingLoss(margin=0.5)
    model.train()
    for batch in iterator:
        x, y, seqlen, sample, sentencesA, sentencesB = batch
        # 优化：直接在GPU上创建张量，减少CPU-GPU传输
        device = next(model.parameters()).device
        y = torch.tensor(y, device=device)
        x = torch.tensor(x, device=device).view(y.size(0), -1)
        sentencesA = torch.tensor(sentencesA, device=device).view(y.size(0), -1)
        sentencesB = torch.tensor(sentencesB, device=device).view(y.size(0), -1)
        sample = torch.LongTensor(sample).view(y.size(0), -1)

        # forward
        optimizer.zero_grad()
        logits, _, eA, eB = model(x, sample, sentencesA, sentencesB)

        logits = logits.view(-1, logits.size(-1))
        y = y.view(-1)

        bce_loss = criterion(logits, y)

        y_ = 2 * y
        y_ -= 1
        dist_loss = dist_criterion(eA, eB, y_)

        loss = bce_loss + 0.2 * dist_loss

        # back propagation
        if fp16:
            with amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
def collate_test(batch):
    """
    For TestDataset: each sample should be (x, y, seqlen, sample)
    """
    x = [b[0] for b in batch]
    y = [b[1] for b in batch]
    seqlen = [b[2] for b in batch]
    sample = [b[3] for b in batch]
    return x, y, seqlen, sample

import numpy as np
import torch
from torch.utils.data import DataLoader

def _pad_1d_flat(seqs, pad_val=0):
    """
    seqs: list of arrays/lists, any shape -> flatten to 1D
    return: np.ndarray [B, Lmax]
    """
    arrs = [np.asarray(s).ravel() for s in seqs]   # ✅ 全部拉直
    lens = [a.shape[0] for a in arrs]
    Lmax = max(lens)

    out = np.full((len(arrs), Lmax), pad_val, dtype=arrs[0].dtype)
    for i, a in enumerate(arrs):
        out[i, :a.shape[0]] = a
    return out, lens


def collate_eval(batch):
    """
    Universal collate for evaluation.

    - Train style (len >= 6): directly use TrainDataset.pad
    - Test style  (len == 4): flatten x/sample then pad to same length
    """
    if not isinstance(batch[0], (list, tuple)):
        raise TypeError(f"Unexpected sample type: {type(batch[0])}")

    # 训练集格式（含 sentencesA/sentencesB）→ 直接用原来的 pad
    if len(batch[0]) >= 6:
        return TrainDataset.pad(batch)

    # 测试集格式：(x, y, seqlen, sample)
    x_list = [b[0] for b in batch]
    y_list = [b[1] for b in batch]
    seqlen_list = [b[2] for b in batch]
    sample_list = [b[3] for b in batch]

    # ✅ 关键：flatten 成 1D 再 pad
    x_pad, _ = _pad_1d_flat(x_list, pad_val=0)
    sample_pad, _ = _pad_1d_flat(sample_list, pad_val=0)

    return x_pad, y_list, seqlen_list, sample_pad

def init_metrics_writer(log_dir: str, run_name: str):
    """
    Create a CSV writer that appends epoch metrics.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    csv_path = os.path.join(log_dir, f"{run_name}_metrics.csv")
    is_new = not os.path.exists(csv_path)

    f = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)

    if is_new:
        writer.writerow(["epoch", "split", "precision", "recall", "f1"])

    return f, writer, csv_path


def log_epoch_metrics(epoch: int, split: str, p: float, r: float, f1: float,
                      writer=None):
    """
    Print + (optional) write to CSV in a paper-friendly format.
    """
    logging.info(f"[{split}] epoch={epoch:03d}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")
    if writer is not None:
        writer.writerow([epoch, split, f"{p:.6f}", f"{r:.6f}", f"{f1:.6f}"])
def eval_model(model, dataset, eval_batch_size=256):
    iterator = DataLoader(
        dataset=dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_eval,
    )

    model.eval()
    y_truth = []
    y_pre = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for batch in iterator:
            x, y, seqlens, sample = batch[:4]

            x = torch.as_tensor(x, device=device)
            sample = torch.as_tensor(sample, device=device).long()

            x = x.view(x.size(0), -1)
            sample = sample.view(sample.size(0), -1)

            logits, _ = model(x, sample)

            probs = torch.softmax(logits, dim=-1)[:, 1]
            y_pre.extend(probs.detach().cpu().view(-1).tolist())

            if isinstance(y, torch.Tensor):
                y_truth.extend(y.detach().cpu().view(-1).tolist())
            else:
                for item in y:
                    y_truth.append(item[0] if isinstance(item, (list, tuple)) else item)

    precision, recall, F1 = evaluate(y_truth, y_pre)
    return precision, recall, F1


# ============================================================
# ========================== MAIN =============================
# ============================================================
if __name__ == "__main__":
    print(">>> entered __main__")

    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.vis_device

    # ====== 方案A：彻底关闭 FP16 / Apex ======
    fp16_enabled = False

    # ====== Seed ======
    if args.seed != -1:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        os.environ["PYTHONHASHSEED"] = str(args.seed)

    # ====== Load config ======
    configs = json.load(open("configs.json", "r", encoding="utf-8"))
    configs = {conf["name"]: conf for conf in configs}
    config = configs[args.data_name]

    max_length = int(config["max_length"])
    batch_size = int(config["batch_size"])
    n_epoch = int(args.n_epoch)
    model_name = config["fine_tune_model"]
    data_name = args.data_name
    path = config["path"]

    set_logger(data_name.replace("/", "_"))
    logging.info(args)
    logging.info(config)

    # ====== Dataset ======
    train_set = TrainDataset(
        path, model_name, max_length,
        skip=args.skip, add_token=args.add_token,
        use_rag=args.use_rag,
        knowledge_base_path=args.knowledge_base_path,
        rag_top_k=args.rag_top_k,
    )

    test_set = TestDataset(
        path, True, model_name, max_length,
        skip=args.skip, add_token=args.add_token,
        use_rag=args.use_rag,
        knowledge_base_path=args.knowledge_base_path,
        rag_top_k=args.rag_top_k,
    )

    all_set = TestDataset(
        path, False, model_name, max_length,
        skip=args.skip, add_token=args.add_token,
        use_rag=args.use_rag,
        knowledge_base_path=args.knowledge_base_path,
        rag_top_k=args.rag_top_k,
    )

    # ====== Model ======
    model = LMNet(
        finetuning=True,
        lm=model_name,
        data_path=path,
        use_literal_gnn=args.literal,
        use_digital_gnn=args.digital,
        use_structure_gnn=args.structure,
        use_name_gnn=args.name,
    ).cuda()

    optimizer = AdamW(model.parameters(), lr=args.lr)

    print(">>> about to start training loop, n_epoch =", n_epoch)

    for epoch in range(1, n_epoch + 1):
        logging.info(f"Epoch {epoch}/{n_epoch}")

        train(
            model=model,
            train_set=train_set,
            optimizer=optimizer,
            scheduler=None,
            fp16=False,   # ✅ 强制关闭
        )

        test_p, test_r, test_f1 = eval_model(model, test_set)
        logging.info(f"[Test] P={test_p:.4f} R={test_r:.4f} F1={test_f1:.4f}")

        all_p, all_r, all_f1 = eval_model(model, all_set)
        logging.info(f"[All ] P={all_p:.4f} R={all_r:.4f} F1={all_f1:.4f}")

    logging.info("Finish training!")
