import torch
import numpy as np
import torch.nn.functional as F
from torch import nn
from sklearn.mixture import GaussianMixture
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from data_utils import adjacency  # 确保正确导入adjacency函数


class Net(nn.Module):
    def __init__(self, gene_num, type_num, ce_weight, args):
        super(Net, self).__init__()
        self.type_num = type_num
        self.ce_weight = ce_weight
        self.align_loss_epoch = args.align_loss_epoch
        self.prototype_momentum = args.prototype_momentum
        self.max_iteration = args.max_iteration
        self.novel_type = args.novel_type
        self.batch_size = args.batch_size
        self.train_epoch = args.train_epoch
        self.learning_rate = args.learning_rate
        self.random_seed = args.random_seed
        self.num_prototypes = args.num_prototypes
        self.contrast_mode = args.contrast_mode  # 新增对比模式参数

        self.shared_encoder = nn.Sequential(
            nn.Linear(gene_num, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(),  # 动态dropout率将在这里应用
            nn.Linear(256, 64),
            nn.InstanceNorm1d(64),
        )
        self.source_encoder = nn.Sequential(
            nn.Linear(gene_num, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(),  # 动态dropout率将在这里应用
            nn.Linear(256, 64),
            nn.InstanceNorm1d(64),
        )
        self.target_encoder = nn.Sequential(
            nn.Linear(gene_num, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(),  # 动态dropout率将在这里应用
            nn.Linear(256, 64),
            nn.InstanceNorm1d(64),
        )
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(64, type_num),
        )
        self.adj_decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
        )
        self.alpha = nn.Parameter(torch.tensor(0.75))
        self.beta = nn.Parameter(torch.tensor(0.25))

        # 添加可学习原型层
        self.prototype_layer = nn.Linear(64, self.num_prototypes, bias=False)
        nn.init.xavier_uniform_(self.prototype_layer.weight)

        # 添加解码器
        self.decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(),  # 动态dropout率将在这里应用
            nn.Linear(256, gene_num),
            nn.Sigmoid()  # 适用于非负数据（如基因表达数据）
        )

    def encoder_source(self, x):
        shared = self.shared_encoder(x)
        private = self.source_encoder(x)
        return self.alpha * shared + self.beta * private

    def encoder_target(self, x):
        shared = self.shared_encoder(x)
        private = self.target_encoder(x)
        return self.alpha * shared + self.beta * private

    def knn_augmentation(self, x):
        """使用解码器重构数据并生成增强特征"""
        shared = self.shared_encoder(x)
        reconstructed_x = self.decoder(shared)
        aug_shared = self.shared_encoder(reconstructed_x)
        return aug_shared

    def contrastive_loss(self, z, negative_samples, temperature=0.1):
        """对比损失函数，支持两种模式"""
        if self.contrast_mode == "unpaired":
            # Unpaired模式：每个查询样本对应多个负样本，来自不同的数据点
            prototypes = self.prototype_layer.weight
            prototypes = prototypes.unsqueeze(0).repeat(z.size(0), 1, 1).to(z.device)  # 确保设备一致
            sim_matrix = F.cosine_similarity(z.unsqueeze(1), prototypes, dim=2)
            targets = torch.arange(z.size(0), device=z.device)
            targets = torch.clamp(targets, max=self.num_prototypes - 1)
            logits = sim_matrix / temperature
            loss = F.cross_entropy(logits, targets)
        else:
            raise ValueError("Unknown contrast mode")
        return loss

    def run(
            self,
            source_dataloader_train,
            source_dataloader_eval,
            target_dataloader_train,
            target_dataloader_eval,
            target_adj,
            args,
    ):
        optim = torch.optim.AdamW(self.parameters(), lr=args.learning_rate)
        wce_loss = nn.CrossEntropyLoss(weight=self.ce_weight)
        align_loss = AlignLoss(type_num=self.type_num, feature_dim=64, args=args)
        epochs = args.train_epoch
        target_iter = iter(target_dataloader_train)
        contrast_weight = args.contrast_weight
        reconstruction_weight = 0.1  # 重构损失权重
        contrast_source_weight = 0.85  # source对比损失权重
        contrast_target_weight = 0.15  # target对比损失权重

        for epoch in range(epochs):
            wce_loss_epoch = align_loss_epoch = stc_loss_epoch = contrast_loss_epoch = recon_loss_epoch = 0.0
            train_acc = train_tot = 0.0
            self.train()
            for (source_x, source_y) in source_dataloader_train:
                source_x = source_x.cuda()
                source_y = source_y.cuda()
                try:
                    (target_x, adj_index), target_index = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_dataloader_train)
                    (target_x, adj_index), target_index = next(target_iter)
                target_x = target_x.cuda()

                # 使用解码器重构数据并生成增强特征
                aug_source_h = self.knn_augmentation(source_x)

                source_h = self.encoder_source(source_x)
                source_pred = self.classifier(source_h)
                target_h = self.encoder_target(target_x)

                # 计算重构损失
                reconstructed_source_x = self.decoder(source_h)
                loss_recon = F.mse_loss(reconstructed_source_x, source_x)
                recon_loss_epoch += loss_recon.item()

                loss_wce = wce_loss(source_pred, source_y)
                loss_epoch = loss_wce + loss_recon * reconstruction_weight

                wce_loss_epoch += loss_wce.item()
                train_acc += (
                        torch.argmax(
                            source_pred,
                            dim=-1,
                        )
                        == source_y
                ).sum()
                train_tot += source_x.shape[0]

                # 对比损失
                if self.contrast_mode == "unpaired":
                    # 为source和target生成负样本
                    negative_source = torch.randn_like(source_h)  # 随机负样本
                    negative_target = torch.randn_like(target_h)  # 随机负样本
                    # source对比损失
                    contrast_source_loss = self.contrastive_loss(source_h, negative_source)
                    # target对比损失
                    contrast_target_loss = self.contrastive_loss(target_h, negative_target)
                elif self.contrast_mode == "paired":
                    # 为每个样本生成配对的负样本（这里简化为随机选择，实际应用中需要根据数据特性生成）
                    negative_source = torch.randn(source_h.size(0), 5, source_h.size(1),
                                                  device=source_h.device)  # 每个样本5个负样本
                    negative_target = torch.randn(target_h.size(0), 5, target_h.size(1),
                                                  device=target_h.device)  # 每个样本5个负样本
                    # source对比损失
                    contrast_source_loss = self.contrastive_loss(source_h, negative_source)
                    # target对比损失
                    contrast_target_loss = self.contrastive_loss(target_h, negative_target)
                else:
                    raise ValueError("Unknown contrast mode")

                # 总对比损失
                contrast_loss = contrast_source_weight * contrast_source_loss + contrast_target_weight * contrast_target_loss
                loss_epoch += contrast_loss * contrast_weight
                contrast_loss_epoch += contrast_loss.item()

                if epoch >= self.align_loss_epoch:
                    loss_align = align_loss(
                        source_h,
                        source_y,
                        target_h,
                        preds[target_index],
                        prob_feature[target_index] * prob_logit[target_index],
                    )
                    loss_epoch += loss_align
                    align_loss_epoch += loss_align.item()

                if args.novel_type:
                    adj = target_adj[adj_index, :][:, adj_index]
                    cos_sim_x = torch.from_numpy(adj).float().cuda()
                    target_h = F.normalize(self.adj_decoder(target_h), dim=-1)
                    cos_sim_h = F.relu(target_h @ target_h.T)
                    stc_loss = (cos_sim_x - cos_sim_h) * (cos_sim_x - cos_sim_h)
                    stc_loss = torch.clamp(stc_loss - 0.01, min=0).mean()
                    loss_epoch += stc_loss
                    stc_loss_epoch += stc_loss.item()

                optim.zero_grad()
                loss_epoch.backward()
                optim.step()

            train_acc /= train_tot
            wce_loss_epoch /= len(source_dataloader_train)
            align_loss_epoch /= len(source_dataloader_train)
            stc_loss_epoch /= len(source_dataloader_train)
            contrast_loss_epoch /= len(source_dataloader_train)
            recon_loss_epoch /= len(source_dataloader_train)

            feature_vec, type_vec, omic_vec, loss_vec = self.inference(
                source_dataloader_eval, target_dataloader_eval
            )
            similarity, preds = feature_prototype_similarity(
                feature_vec[omic_vec == 0],
                type_vec,
                feature_vec[omic_vec == 1],
            )
            if epoch == self.align_loss_epoch - 1:
                align_loss.init_prototypes(
                    feature_vec[omic_vec == 0],
                    type_vec,
                    feature_vec[omic_vec == 1],
                    preds,
                )
            prob_feature = gmm(1 - similarity)
            prob_logit = gmm(loss_vec)

            preds = torch.from_numpy(preds).long().cuda()
            prob_feature = torch.from_numpy(prob_feature).float().cuda()
            prob_logit = torch.from_numpy(prob_logit).float().cuda()

            if args.novel_type:
                print(
                    "Epoch [%d/%d] WCE Loss: %.4f, ALG Loss: %.4f, STC Loss: %.4f, Contrast Loss: %.4f, Recon Loss: %.4f, Train ACC: %.4f"
                    % (
                        epoch,
                        epochs,
                        wce_loss_epoch,
                        align_loss_epoch,
                        stc_loss_epoch,
                        contrast_loss_epoch,
                        recon_loss_epoch,
                        train_acc,
                    )
                )
            else:
                print(
                    "Epoch [%d/%d] WCE Loss: %.4f, ALG Loss: %.4f, Contrast Loss: %.4f, Recon Loss: %.4f, Train ACC: %.4f"
                    % (
                        epoch,
                        epochs,
                        wce_loss_epoch,
                        align_loss_epoch,
                        contrast_loss_epoch,
                        recon_loss_epoch,
                        train_acc,
                    )
                )

            if train_acc > args.early_stop_acc:
                print("Early Stop.")
                break
        return preds.cpu(), prob_feature.cpu(), prob_logit.cpu()

    def inference(self, source_dataloader, target_dataloader):
        self.eval()
        feature_vec, type_vec, omic_vec, loss_vec = [], [], [], []
        for (x, y) in source_dataloader:
            x = x.cuda()
            with torch.no_grad():
                h = self.encoder_source(x)
                logit = self.classifier(h)
            feature_vec.extend(h.cpu().numpy())
            type_vec.extend(y.numpy())
            omic_vec.extend(np.zeros(x.shape[0]))
        ce_loss = nn.CrossEntropyLoss(reduction="none")
        for (x, _), _ in target_dataloader:
            x = x.cuda()
            with torch.no_grad():
                h = self.encoder_target(x)
                logit = self.classifier(h)
                pred = torch.argmax(logit, dim=-1)
                loss = ce_loss(logit, pred)
            feature_vec.extend(h.cpu().numpy())
            omic_vec.extend(np.ones(x.shape[0]))
            loss_vec.extend(loss.cpu().numpy())
        feature_vec, type_vec, omic_vec, loss_vec = (
            np.array(feature_vec),
            np.array(type_vec),
            np.array(omic_vec),
            np.array(loss_vec),
        )
        return feature_vec, type_vec, omic_vec, loss_vec


def gmm(X):
    X = ((X - X.min()) / (X.max() - X.min())).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4).fit(X)
    prob = gmm.predict_proba(X)[:, gmm.means_.argmin()]
    return prob

def _mahalanobis_similarity(target_feature, source_feature, source_label,
                            eps=1e-3, mode="diag", tau=2.0):
    type_num = int(source_label.max()) + 1
    D = source_feature.shape[1]
    mus = np.zeros((type_num, D), dtype=np.float32)


    for k in range(type_num):
        Xk = source_feature[source_label == k]
        if Xk.shape[0] > 0:
            mus[k] = Xk.mean(axis=0)


    invs = []
    for k in range(type_num):
        Xk = source_feature[source_label == k]
        if Xk.shape[0] > 1:
            if mode == "diag":
                var = Xk.var(axis=0) + eps
                invs.append(1.0 / var)
            else:
                cov = np.cov(Xk.T) + eps * np.eye(D)
                invs.append(np.linalg.inv(cov))
        else:

            invs.append(np.ones(D, dtype=np.float32) if mode=="diag" else np.eye(D, dtype=np.float32))


    N = target_feature.shape[0]
    d = np.empty((N, type_num), dtype=np.float32)
    for k in range(type_num):
        diff = target_feature - mus[k]
        if mode == "diag":
            d[:, k] = (diff**2 @ invs[k])
        else:
            d[:, k] = np.einsum('ij,jk,ik->i', diff, invs[k], diff)


    s = np.exp(-d / tau)
    return s

def feature_prototype_similarity(
        source_feature,
        source_label,
        target_feature,
        alpha=0.3,
        beta=0.1,
        gamma=0.60
):
    type_num = source_label.max() + 1
    source_prototypes = np.zeros((type_num, source_feature.shape[1]))
    for k in range(type_num):
        mask = (source_label == k)
        if np.sum(mask) == 0:
            continue
        source_prototypes[k] = np.mean(source_feature[mask], axis=0)


    sim_matrix = cosine_similarity(target_feature, source_prototypes)


    maha_sim = _mahalanobis_similarity(
        target_feature, source_feature, source_label,
        eps=1e-3, mode="diag", tau=2.0
    )


    dist_euclidean = euclidean_distances(target_feature, source_prototypes)

    dist_euclidean_norm = 1 - (dist_euclidean - dist_euclidean.min()) / (
            dist_euclidean.max() - dist_euclidean.min() + 1e-8)


    combined_score = (
            alpha * sim_matrix +
            beta * maha_sim +
            gamma * dist_euclidean_norm
    )


    pred = np.argmax(combined_score, axis=1)
    similarity = np.max(combined_score, axis=1)

    return similarity, pred


class AlignLoss(nn.Module):
    def __init__(self, type_num, feature_dim, args):
        super(AlignLoss, self).__init__()
        self.type_num = type_num
        self.feature_dim = feature_dim
        self.source_prototypes = torch.zeros(self.type_num, self.feature_dim).cuda()
        self.target_prototypes = torch.zeros(self.type_num, self.feature_dim).cuda()
        self.momentum = args.prototype_momentum
        self.criterion = nn.L1Loss()

    def init_prototypes(
            self, source_feature, source_label, target_feature, target_prediction
    ):
        source_feature = torch.from_numpy(source_feature).cuda()
        source_label = torch.from_numpy(source_label).cuda()
        target_feature = torch.from_numpy(target_feature).cuda()
        target_prediction = torch.from_numpy(target_prediction).cuda()
        for k in range(self.type_num):
            self.source_prototypes[k] = source_feature[source_label == k].mean(dim=0)
            target_index = target_prediction == k
            if target_index.sum() != 0:
                self.target_prototypes[k] = target_feature[target_index].mean(dim=0)

    def forward(
            self,
            source_feature,
            source_label,
            target_feature,
            target_prediction,
            target_reliability,
    ):
        self.source_prototypes.detach_()
        self.target_prototypes.detach_()
        for k in range(self.type_num):
            source_index = source_label == k
            if source_index.sum() != 0:
                self.source_prototypes[k] = self.momentum * self.source_prototypes[
                    k
                ] + (1 - self.momentum) * source_feature[source_label == k].mean(dim=0)
            target_index = target_prediction == k
            if target_index.sum() != 0:
                if torch.abs(self.target_prototypes[k]).sum() > 1e-7:
                    self.target_prototypes[k] = self.momentum * self.target_prototypes[
                        k
                    ] + (1 - self.momentum) * (
                                                        target_reliability[target_index].unsqueeze(1)
                                                        * target_feature[target_index]
                                                ).mean(
                        dim=0
                    )
                else:  # Not Initialized
                    self.target_prototypes[k] = (
                            target_reliability[target_index].unsqueeze(1)
                            * target_feature[target_index]
                    ).mean(dim=0)
        loss = self.criterion(
            F.normalize(self.source_prototypes, dim=-1),
            F.normalize(self.target_prototypes, dim=-1),
        )
        # In the absence of some prototypes
        if (torch.abs(self.target_prototypes).sum(dim=1) > 1e-7).sum() < self.type_num:
            loss *= 0
        return loss