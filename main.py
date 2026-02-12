import torch
import random
import argparse
import numpy as np
from copy import deepcopy
from model_utils import Net
from eval_utils import infer_result, save_result
from data_utils import prepare_dataloader, partition_data, adjacency
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main(args):
    (
        source_dataset,
        source_dataloader_train,
        source_dataloader_eval,
        target_dataset,
        target_dataloader_train,
        target_dataloader_eval,
        gene_num,
        type_num,
        label_map,
        source_adata,
        target_adata,
    ) = prepare_dataloader(args)

    source_dataloader_eval_all = deepcopy(source_dataloader_eval)
    target_dataloader_eval_all = deepcopy(target_dataloader_eval)
    if args.novel_type:
        target_adj = adjacency(target_dataset.tensors[0])
    else:
        target_adj = None

    source_label = source_dataset.tensors[1]
    count = torch.unique(source_label, return_counts=True, sorted=True)[1]
    ce_weight = 1.0 / count
    ce_weight = ce_weight / ce_weight.sum() * type_num
    ce_weight = ce_weight.cuda()

    print("======= Training Start =======")

    net = Net(gene_num, type_num, ce_weight, args).cuda()
    preds, prob_feat, prob_logit = net.run(
        source_dataloader_train,
        source_dataloader_eval,
        target_dataloader_train,
        target_dataloader_eval,
        target_adj,
        args,
    )

    for iter in range(args.max_iteration):
        (
            source_dataloader_train,
            source_dataloader_eval,
            target_dataloader_train,
            target_dataloader_eval,
            source_dataset,
            target_dataset,
        ) = partition_data(
            preds,
            prob_feat,
            prob_logit,
            source_dataset,
            target_dataset,
            args,
        )

        # Iteration convergence check
        if target_dataset.__len__() <= args.batch_size:
            break
        print("======= Iteration:", iter, "=======")

        source_label = source_dataset.tensors[1]
        count = torch.unique(source_label, return_counts=True, sorted=True)[1]
        ce_weight = 1.0 / count
        ce_weight = ce_weight / ce_weight.sum() * type_num
        ce_weight = ce_weight.cuda()

        net = Net(gene_num, type_num, ce_weight, args).cuda()
        preds, prob_feat, prob_logit = net.run(
            source_dataloader_train,
            source_dataloader_eval,
            target_dataloader_train,
            target_dataloader_eval,
            target_adj,
            args,
        )
    print("======= Training Done =======")

    features, predictions, reliabilities = infer_result(
        net, source_dataloader_eval_all, target_dataloader_eval_all, args
    )

    # 计算准确率和F1分数
    args.acc, args.f1 = calculate_metrics(target_adata, predictions)

    save_result(
        features,
        predictions,
        reliabilities,
        label_map,
        type_num,
        source_adata,
        target_adata,
        args
    )

    # 添加绘制混淆矩阵的逻辑
    plot_confusion_matrix(target_adata, predictions, label_map, args.acc, args.f1)


def calculate_metrics(target_adata, predictions):
    from sklearn.metrics import accuracy_score, f1_score

    try:
        true_labels = target_adata.obs["celltype"].values
        # 假设predictions是整数标签，需要映射到对应的字符串标签
        unique_labels = np.unique(true_labels)
        pred_labels = np.array(
            [unique_labels[pred] if pred < len(unique_labels) else "Novel (Most Unreliable)" for pred in predictions])

        # 计算准确率和F1分数
        acc = accuracy_score(true_labels, pred_labels)
        f1 = f1_score(true_labels, pred_labels, average='weighted')
    except KeyError:
        print("No ground truth labels found in targetadata, skip metrics calculation.")
        acc, f1 = 0.0, 0.0

    return acc, f1


def plot_confusion_matrix(target_adata, predictions, label_map, acc, f1):
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np

    true_labels = target_adata.obs["celltype"].values
    pred_labels_mapped = np.array([label_map[k] if k != -1 else "Novel (Most Unreliable)" for k in predictions])

    df = pd.DataFrame({"True": true_labels, "Predicted": pred_labels_mapped})
    confusion_matrix = pd.crosstab(df["True"], df["Predicted"], normalize="index")

    # ✅ 彻底去除格线版本
    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(
        confusion_matrix.values,
        cmap="Reds",
        aspect="equal",       # 强制每个方格等宽等高
        interpolation="none"  # 关键：防止插值导致的线
    )

    # ✅ 设置标题与坐标轴
    ax.set_title(f"Confusion Matrix (Accuracy: {acc * 100:.2f}%, F1 Score: {f1 * 100:.2f}%)")
    ax.set_xticks(np.arange(len(confusion_matrix.columns)))
    ax.set_yticks(np.arange(len(confusion_matrix.index)))
    ax.set_xticklabels(confusion_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(confusion_matrix.index)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("True Label")

    # ✅ 关闭所有网格与线条
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(confusion_matrix.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(confusion_matrix.index), 1), minor=True)
    ax.grid(False)                    # 关闭主网格
    ax.tick_params(which="minor", bottom=False, left=False)  # 关闭 minor tick 线

    # ✅ 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.outline.set_visible(False)

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=400, bbox_inches="tight", pad_inches=0)
    plt.close()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Data configs
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--source_data", type=str)
    parser.add_argument("--target_data", type=str)
    parser.add_argument("--source_preprocess", type=str, default="Standard")
    parser.add_argument("--target_preprocess", type=str, default="TFIDF")
    # Model configs
    parser.add_argument("--reliability_threshold", default=0.93, type=float)
    parser.add_argument("--align_loss_epoch", default=1, type=float)
    parser.add_argument("--prototype_momentum", default=0.9, type=float)
    parser.add_argument("--early_stop_acc", default=0.99, type=float)
    parser.add_argument("--max_iteration", default=50, type=int)
    parser.add_argument("--novel_type", action="store_true")
    parser.add_argument("--num_prototypes", type=int, default=50)  # 新增原型数量参数
    parser.add_argument("--contrast_weight", type=float, default=0.3)
    parser.add_argument("--kernel", type=str, default="rbf", choices=["rbf", "poly", "cosine"])
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--contrast_mode", type=str, default="unpaired", choices=["unpaired", "paired"])  # 新增对比模式参数
    # Training configs
    parser.add_argument("--batch_size", default=512, type=int)
    parser.add_argument("--train_epoch", default=50, type=int)
    parser.add_argument("--learning_rate", default=5e-4, type=float)
    parser.add_argument("--random_seed", default=2023, type=int)
    # Evaluation configs
    parser.add_argument("--umap_plot", action="store_true")

    args = parser.parse_args()

    # Randomization
    torch.manual_seed(args.random_seed)
    torch.random.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    np.random.seed(args.random_seed)
    random.seed(args.random_seed)

    main(args)