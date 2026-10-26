import pandas as pd
import numpy as np
import torch.nn as nn
import torch
import os
from torch.utils.data import Dataset, DataLoader
from torch.nn import functional as F
from EHR分析.repository.model.utils import person_df
from EHR分析.repository.model.GRU import EventGRUClassifier, device, seq_list,keep_labels,num_events
from EHR分析.repository.model.static import MicrobeTransformer, zhong_df, taxon_mean, taxon_std, zhong_vocab, zhong_list, make_multihot

CONTRASTIVE_MODE = "patient"
index = [i for i in zhong_df['id'].values if i in seq_list.index]
static_data = zhong_df.copy()
static_data.set_index("id", inplace=True)
static_data = static_data[~static_data.index.duplicated(keep='first')]
print(static_data.shape)
fix_list = ["性别","ABO血型","RH血型"]
person_df["采样日期"] = pd.to_datetime(person_df["采样日期"])
person_df["BIRTHDAY"] = pd.to_datetime(person_df["BIRTHDAY"])

person_df["age"] = (
    (person_df["采样日期"] - person_df["BIRTHDAY"]).dt.days
    / 365.25
)
index_to_label = {}
label_to_index = {}

# 检查 stable_feature 中是否有 NaN

for i in fix_list:
    # 从合并后的 all_df 获取唯一值，并过滤掉包含 '?' 的
    all_label = person_df[i].unique()
    all_label = [j for j in all_label if pd.notna(j) and '?' not in str(j)]
    
    label_dict = {}
    index_dict = {}
    # 0 专门留给缺失/未知值，真实类别从 1 开始。
    for j, val in enumerate(all_label, start=1):
        label_dict[val] = j
        index_dict[j] = val
    index_to_label[i] = index_dict
    label_to_index[i] = label_dict
    
    person_df[i] = person_df[i].map(label_dict).fillna(0).astype(int)

# 同一住院号存在多条记录时保留第一条
person_feature_map = (
    person_df
    .drop_duplicates("完整住院号")
    .set_index("完整住院号")[fix_list+["age"]]
    .to_dict("index")
)
num_sex_categories = len(label_to_index["性别"]) + 1
num_abo_categories = len(label_to_index["ABO血型"]) + 1
num_rh_categories = len(label_to_index["RH血型"]) + 1
class EHRDataset(Dataset):
    def __init__(self, patient_ids, max_tokens=256, type = "shu", max_visits=50, max_items=200):
        self.max_tokens = max_tokens
        self.max_visits = max_visits
        self.max_items = max_items
        self.patient_ids = patient_ids
    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        row = static_data.loc[pid]
        tokens = []
        for name in zhong_list:
            if name not in zhong_vocab:
                continue

            if name not in row.index:
                continue

            count = row[name]

            if pd.isna(count) or float(count) <= 0:
                continue

            if (
                name not in taxon_mean.index
                or name not in taxon_std.index
            ):
                continue

            mean_value = float(taxon_mean.loc[name])
            std_value = float(taxon_std.loc[name])

            if not np.isfinite(mean_value):
                continue

            if (
                not np.isfinite(std_value)
                or abs(std_value) < 1e-8
            ):
                continue

            log_count = np.log1p(float(count))

            standardized_count = (
                log_count - mean_value
            ) / std_value

            tokens.append(
                (
                    int(zhong_vocab[name]),
                    float(standardized_count),
                    2,
                    float(count),
                )
            )

        tokens = sorted(
            tokens,
            key=lambda item: item[1],
            reverse=True,
        )[:self.max_tokens]
        label = row["label"]
        microbe_ids = []
        counts = []
        type_ids = []

        for microbe_id, count, type_id, raw_count in tokens:
            microbe_ids.append(microbe_id)
            counts.append(count)
            type_ids.append(type_id)
        y = make_multihot(label)
        row = seq_list.loc[pid]
        visits = row["EVENTS"]
        deltas = row["TIME_DELTA"]
        static_feat = row["STATIC"]

        # 背景信息只供最终分类器使用，不参与模态解耦。
        person = person_feature_map.get(pid, {})
        raw_age = person.get("age", np.nan)
        age = age_median if pd.isna(raw_age) else float(raw_age)
        age = (age - age_mean) / age_std
        sex_id = int(person.get("性别", 0))
        abo_id = int(person.get("ABO血型", 0))
        rh_id = int(person.get("RH血型", 0))

        # 只取最近 max_visits 次 visit
        if len(visits) > self.max_visits:
            visits = visits[-self.max_visits:]
            deltas = deltas[-self.max_visits:]

        new_visits = []

        for events in visits:
            if not isinstance(events, list):
                events = []
                raise ValueError("event must be a list")

            events = events[:self.max_items]
            if len(events) == 0:
                events = [0]
            new_visits.append(events)

        return (
            microbe_ids, counts, type_ids, new_visits, deltas, static_feat,
            age, sex_id, abo_id, rh_id, y,
        )

def EHR_collate_fn(batch):
    (
        microbe_list, count_list, type_list, visits_list, deltas_list, static_list,
        age_list, sex_list, abo_list, rh_list, y_list,
    ) = zip(*batch)
    batch_size = len(batch)
    max_tokens_in_batch = max(len(x) for x in microbe_list)
    max_tokens_in_batch = max(max_tokens_in_batch, 1)

    microbe_tensor = torch.zeros(batch_size, max_tokens_in_batch, dtype=torch.long)
    count_tensor = torch.zeros(batch_size, max_tokens_in_batch, dtype=torch.float32)
    type_tensor = torch.zeros(batch_size, max_tokens_in_batch, dtype=torch.long)
    mask = torch.zeros(batch_size, max_tokens_in_batch, dtype=torch.bool)

    for i in range(batch_size):
        n = len(microbe_list[i])

        if n == 0:
            continue

        microbe_tensor[i, :n] = torch.tensor(microbe_list[i], dtype=torch.long)
        count_tensor[i, :n] = torch.tensor(count_list[i], dtype=torch.float32)
        type_tensor[i, :n] = torch.tensor(type_list[i], dtype=torch.long)
        mask[i, :n] = True

    y_tensor = torch.tensor(np.stack(y_list), dtype=torch.float32)
    batch_size = len(visits_list)
    max_t = max(len(visits) for visits in visits_list)
    max_k = max(len(events) for visits in visits_list for events in visits)

    event_ids = torch.zeros(batch_size, max_t, max_k, dtype=torch.long)
    item_mask = torch.zeros(batch_size, max_t, max_k, dtype=torch.float32)
    time_delta = torch.zeros(batch_size, max_t, dtype=torch.float32)
    static_feat = torch.tensor(np.stack(static_list), dtype=torch.float32)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    age_tensor = torch.tensor(age_list, dtype=torch.float32).unsqueeze(-1)
    sex_tensor = torch.tensor(sex_list, dtype=torch.long)
    abo_tensor = torch.tensor(abo_list, dtype=torch.long)
    rh_tensor = torch.tensor(rh_list, dtype=torch.long)

    for b, visits in enumerate(visits_list):
        lengths[b] = len(visits)

        for t, events in enumerate(visits):
            k = len(events)
            event_ids[b, t, :k] = torch.tensor(events, dtype=torch.long)
            valid_k = sum(1 for e in events if int(e) > 0)
            if valid_k > 0:
                item_mask[b, t, :k] = (event_ids[b, t, :k] > 0).float()

        time_delta[b, :len(deltas_list[b])] = torch.tensor(deltas_list[b], dtype=torch.float32)
    
    return (
        microbe_tensor, count_tensor, type_tensor, mask,
        event_ids, item_mask, time_delta, static_feat, lengths,
        age_tensor, sex_tensor, abo_tensor, rh_tensor, y_tensor,
    )
from sklearn.model_selection import train_test_split
train_ids, temp_ids = train_test_split(
    index,
    test_size=0.3,
    random_state=42
)
valid_ids, test_ids = train_test_split(
    temp_ids,
    test_size=0.5,
    random_state=42
)

# 年龄的填补值和标准化参数只由训练集计算，避免验证/测试信息泄漏。
train_ages = np.asarray(
    [person_feature_map.get(pid, {}).get("age", np.nan) for pid in train_ids],
    dtype=np.float32,
)
age_median = float(np.nanmedian(train_ages)) if np.isfinite(train_ages).any() else 0.0
train_ages = np.where(np.isnan(train_ages), age_median, train_ages)
age_mean = float(train_ages.mean())
age_std = max(float(train_ages.std()), 1e-6)
import math
class ProjectionHead(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
class TwoModalDecAlign(nn.Module):
    """DecAlign adapted to two paired modalities.

    Modality 1: longitudinal event sequence encoded by EventGRUEncoder.
    Modality 2: microbiome tokens encoded by MicrobeTransformerEncoder.

    The returned ``losses`` are auxiliary losses.  A training loop can use, e.g.::

        total = task_loss + dec_weight * losses["dec"] \
                + alpha * losses["hete"] + beta * losses["homo"]
    """

    def __init__(
        self,
        num_events: int,
        static_input_dim: int,
        num_microbe_tokens: int,
        tree_dist: torch.Tensor,
        num_classes: int,
        num_sex_categories: int,
        num_abo_categories: int,
        num_rh_categories: int,
        event_dim: int = 64,
        gru_hidden_dim: int = 64,
        gru_static_dim: int = 64,
        microbe_emb_dim: int = 64,
        microbe_nhead: int = 4,
        microbe_layers: int = 2,
        model_dim: int = 128,
        num_prototypes: int = 3,
        gmm_em_iters: int = 5,
        gmm_var_floor: float = 1e-4,
        ot_reg: float = 0.1,
        ot_iters: int = 30,
        mmd_bandwidth: float = 1.0,
        dropout: float = 0.3,
        context_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_prototypes = num_prototypes
        self.gmm_em_iters = gmm_em_iters
        self.gmm_var_floor = gmm_var_floor
        self.ot_reg = ot_reg
        self.ot_iters = ot_iters
        self.mmd_bandwidth = mmd_bandwidth

        self.event_encoder = EventGRUClassifier(
            num_events=num_events,
            num_classes=num_classes,
            static_input_dim=static_input_dim,
            event_dim=event_dim,
            hidden_dim=gru_hidden_dim,
            static_dim=gru_static_dim,
            dropout=dropout,
        )
        self.microbe_encoder = MicrobeTransformer(
            num_microbe_tokens=num_microbe_tokens,
            tree_dist=tree_dist,
            num_labels=num_classes,
            emb_dim=microbe_emb_dim,
            nhead=microbe_nhead,
            num_layers=microbe_layers,
            dropout=dropout,
        )
        
        self.event_adapter = nn.Sequential(
            nn.Linear(128, model_dim),
            nn.LayerNorm(model_dim),
            nn.GELU(),
        )
        self.microbe_adapter = nn.Sequential(
            nn.Linear(64, model_dim),
            nn.LayerNorm(model_dim),
            nn.GELU(),
        )

        # Independent unique heads and one genuinely shared common head.
        self.event_unique = ProjectionHead(model_dim, dropout)
        self.microbe_unique = ProjectionHead(model_dim, dropout)
        self.common_encoder = ProjectionHead(model_dim, dropout)

        # Modality-specific distribution encoders, following the public DecAlign code.
        self.event_pde = ProjectionHead(model_dim, dropout)
        self.microbe_pde = ProjectionHead(model_dim, dropout)

        self.event_unique_refiner = ProjectionHead(model_dim, dropout)
        self.microbe_unique_refiner = ProjectionHead(model_dim, dropout)

        # 年龄是连续变量；性别、ABO、RH 是无序类别，分别使用 embedding。
        category_dim = 8
        self.sex_embedding = nn.Embedding(num_sex_categories, category_dim)
        self.abo_embedding = nn.Embedding(num_abo_categories, category_dim)
        self.rh_embedding = nn.Embedding(num_rh_categories, category_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(1 + category_dim * 3, context_dim),
            nn.LayerNorm(context_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(model_dim * 4 + context_dim),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 4 + context_dim, num_classes),
        )

    @staticmethod
    def _decoupling_loss(unique: torch.Tensor, common: torch.Tensor):
        # Squared cosine has its minimum at zero, i.e. orthogonality.
        return F.cosine_similarity(unique, common, dim=-1).pow(2).mean()

    def _init_gmm(self, x: torch.Tensor):
        batch_size, dim = x.shape
        k = self.num_prototypes
        if batch_size >= k:
            indices = torch.linspace(0, batch_size - 1, k, device=x.device).round().long()
            mu = x.index_select(0, indices)
        else:
            mu = x.repeat(math.ceil(k / batch_size), 1)[:k]
        var = x.var(dim=0, unbiased=False).clamp_min(self.gmm_var_floor)
        var = var.unsqueeze(0).expand(k, dim).clone()
        pi = x.new_full((k,), 1.0 / k)
        return pi, mu, var

    def _gmm_log_prob(
        self, x: torch.Tensor, pi: torch.Tensor, mu: torch.Tensor, var: torch.Tensor
    ):
        diff = x.unsqueeze(1) - mu.unsqueeze(0)
        mahalanobis = (diff.square() / var.unsqueeze(0)).sum(dim=-1)
        log_det = var.log().sum(dim=-1).unsqueeze(0)
        log_norm = x.size(-1) * math.log(2.0 * math.pi)
        return pi.clamp_min(1e-8).log().unsqueeze(0) - 0.5 * (
            mahalanobis + log_det + log_norm
        )

    def _fit_gmm(self, x: torch.Tensor):
        pi, mu, var = self._init_gmm(x)
        for _ in range(self.gmm_em_iters):
            posterior = torch.softmax(self._gmm_log_prob(x, pi, mu, var), dim=1)
            nk = posterior.sum(dim=0).clamp_min(1e-6)
            pi = nk / x.size(0)
            mu = posterior.transpose(0, 1).matmul(x) / nk.unsqueeze(1)
            second = posterior.transpose(0, 1).matmul(x.square()) / nk.unsqueeze(1)
            var = (second - mu.square()).clamp_min(self.gmm_var_floor)
        posterior = torch.softmax(self._gmm_log_prob(x, pi, mu, var), dim=1)
        return {"pi": pi, "mu": mu, "var": var, "posterior": posterior}

    @staticmethod
    def _gaussian_cost(
        mu1: torch.Tensor,
        var1: torch.Tensor,
        mu2: torch.Tensor,
        var2: torch.Tensor,
    ) -> torch.Tensor:
        mean_cost = (mu1[:, None, :] - mu2[None, :, :]).square().mean(dim=-1)
        # Diagonal-covariance squared 2-Wasserstein/Bures term.
        cov_cost = (
            var1[:, None, :]
            + var2[None, :, :]
            - 2.0 * torch.sqrt(var1[:, None, :] * var2[None, :, :] + 1e-8)
        ).mean(dim=-1)
        return mean_cost + cov_cost

    def _sinkhorn(
        self, cost: torch.Tensor, nu1: torch.Tensor, nu2: torch.Tensor
    ):
        kernel = torch.exp(-cost / max(self.ot_reg, 1e-6)).clamp_min(1e-30) #Gibbis
        u = torch.ones_like(nu1)
        v = torch.ones_like(nu2)
        for _ in range(self.ot_iters):
            u = nu1 / (kernel.matmul(v) + 1e-8)
            v = nu2 / (kernel.transpose(0, 1).matmul(u) + 1e-8)
        plan = u[:, None] * kernel * v[None, :]
        entropy = (plan * (plan.clamp_min(1e-8).log() - 1.0)).sum()
        loss = (plan * cost).sum() + self.ot_reg * entropy
        return loss, plan

    @staticmethod
    def _sample_proto_cost(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return (x[:, None, :] - mu[None, :, :]).square().mean(dim=-1)

    def _heterogeneity_loss(
        self, unique1: torch.Tensor, unique2: torch.Tensor
    ):
        g1 = self._fit_gmm(unique1)
        g2 = self._fit_gmm(unique2)
        nu1 = g1["posterior"].mean(dim=0)
        nu2 = g2["posterior"].mean(dim=0)
        nu1 = nu1 / nu1.sum().clamp_min(1e-8)
        nu2 = nu2 / nu2.sum().clamp_min(1e-8)

        cost = self._gaussian_cost(g1["mu"], g1["var"], g2["mu"], g2["var"])
        ot_loss, plan = self._sinkhorn(cost, nu1, nu2)

        # For paired subjects, target posterior weights target prototypes.  This
        # avoids assuming that independently fitted GMM component indices match.
        local_1_to_2 = (
            g2["posterior"] * self._sample_proto_cost(unique1, g2["mu"])
        ).sum(dim=1).mean()
        local_2_to_1 = (
            g1["posterior"] * self._sample_proto_cost(unique2, g1["mu"])
        ).sum(dim=1).mean()
        local_loss = 0.5 * (local_1_to_2 + local_2_to_1)
        return ot_loss + local_loss, {
            "ot": ot_loss,
            "local_proto": local_loss,
            "transport_plan": plan,
            "event_gmm_mu": g1["mu"],
            "microbe_gmm_mu": g2["mu"],
        }

    @staticmethod
    def _distribution_stats(
        z: torch.Tensor,
    ):
        mu = z.mean(dim=0)
        centered = z - mu
        cov = centered.transpose(0, 1).matmul(centered) / max(z.size(0) - 1, 1)
        var = centered.square().mean(dim=0).clamp_min(1e-6)
        skew = centered.pow(3).mean(dim=0) / var.pow(1.5)
        return mu, cov, skew

    @staticmethod
    def _stats_loss(x,y):
        return sum(F.mse_loss(a, b) for a, b in zip(x, y))

    def _mmd(self, x: torch.Tensor, y: torch.Tensor):
        dist_xx = torch.cdist(x, x).square()
        dist_yy = torch.cdist(y, y).square()
        dist_xy = torch.cdist(x, y).square()
        gamma = 1.0 / (2.0 * self.mmd_bandwidth**2)
        return (
            torch.exp(-gamma * dist_xx).mean()
            + torch.exp(-gamma * dist_yy).mean()
            - 2.0 * torch.exp(-gamma * dist_xy).mean()
        )

    def _homogeneity_loss(
        self, common1: torch.Tensor, common2: torch.Tensor
    ):
        z1 = self.event_pde(common1)
        z2 = self.microbe_pde(common2)
        semantic = self._stats_loss(
            self._distribution_stats(z1), self._distribution_stats(z2)
        )
        mmd = self._mmd(z1, z2)
        return semantic + mmd, {"semantic": semantic, "mmd": mmd, "z1": z1, "z2": z2}

    def forward(
        self,
        event_ids: torch.Tensor,
        item_mask: torch.Tensor,
        time_delta: torch.Tensor,
        static_feat: torch.Tensor,
        lengths: torch.Tensor,
        microbe_ids: torch.Tensor,
        counts: torch.Tensor,
        type_ids: torch.Tensor,
        microbe_mask: torch.Tensor,
        age: torch.Tensor,
        sex_id: torch.Tensor,
        abo_id: torch.Tensor,
        rh_id: torch.Tensor,
    ):
        _, event_feature = self.event_encoder(event_ids, item_mask, time_delta, static_feat, lengths)
        event_base = self.event_adapter(event_feature)
        _, micro_feature = self.microbe_encoder(microbe_ids, counts, type_ids, microbe_mask)
        microbe_base = self.microbe_adapter(micro_feature)
        event_unique = self.event_unique(event_base)
        microbe_unique = self.microbe_unique(microbe_base)
        event_common = self.common_encoder(event_base)
        microbe_common = self.common_encoder(microbe_base)

        dec_loss = 0.5 * (
            self._decoupling_loss(event_unique, event_common)
            + self._decoupling_loss(microbe_unique, microbe_common)
        )
        hete_loss, hete_parts = self._heterogeneity_loss(event_unique, microbe_unique)
        homo_loss, homo_parts = self._homogeneity_loss(event_common, microbe_common)

        event_unique_refined = self.event_unique_refiner(event_unique)
        microbe_unique_refined = self.microbe_unique_refiner(microbe_unique)
        context_feature = self.context_encoder(torch.cat([
            age,
            self.sex_embedding(sex_id),
            self.abo_embedding(abo_id),
            self.rh_embedding(rh_id),
        ], dim=-1))
        final_rep = torch.cat(
            [
                event_unique_refined, microbe_unique_refined,
                event_common, microbe_common, context_feature,
            ],
            dim=-1,
        )
        logits = self.classifier(final_rep)
        return {
            "logits": logits,
            "final_rep": final_rep,
            "context_feature": context_feature,
            "features": {
                "event_unique": event_unique,
                "microbe_unique": microbe_unique,
                "event_common": event_common,
                "microbe_common": microbe_common,
            },
            "losses": {"dec": dec_loss, "hete": hete_loss, "homo": homo_loss},
            "heterogeneity": hete_parts,
            "homogeneity": homo_parts,
        }

class TwoModalContrastiveModel(nn.Module):
    def __init__(
        self,
        num_events,
        static_input_dim,
        num_microbe_tokens,
        tree_dist,
        num_classes,
        num_sex_categories,
        num_abo_categories,
        num_rh_categories,
        event_dim=64,
        gru_hidden_dim=64,
        gru_static_dim=64,
        microbe_emb_dim=64,
        microbe_nhead=4,
        microbe_layers=2,
        model_dim=128,
        dropout=0.3,
        context_dim=32,
    ):
        super().__init__()
        self.event_encoder = EventGRUClassifier(
            num_events=num_events,
            num_classes=num_classes,
            static_input_dim=static_input_dim,
            event_dim=event_dim,
            hidden_dim=gru_hidden_dim,
            static_dim=gru_static_dim,
            dropout=dropout,
        )
        self.microbe_encoder = MicrobeTransformer(
            num_microbe_tokens=num_microbe_tokens,
            tree_dist=tree_dist,
            num_labels=num_classes,
            emb_dim=microbe_emb_dim,
            nhead=microbe_nhead,
            num_layers=microbe_layers,
            dropout=dropout,
        )
        self.event_adapter = nn.Sequential(
            nn.Linear(128, model_dim), nn.LayerNorm(model_dim), nn.GELU()
        )
        self.microbe_adapter = nn.Sequential(
            nn.Linear(64, model_dim), nn.LayerNorm(model_dim), nn.GELU()
        )
        self.event_contrastive_head = ProjectionHead(model_dim, dropout)
        self.microbe_contrastive_head = ProjectionHead(model_dim, dropout)

        category_dim = 8
        self.sex_embedding = nn.Embedding(num_sex_categories, category_dim)
        self.abo_embedding = nn.Embedding(num_abo_categories, category_dim)
        self.rh_embedding = nn.Embedding(num_rh_categories, category_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(1 + category_dim * 3, context_dim),
            nn.LayerNorm(context_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(model_dim * 2 + context_dim),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2 + context_dim, num_classes),
        )

    def forward(
        self, event_ids, item_mask, time_delta, static_feat, lengths,
        microbe_ids, counts, type_ids, microbe_mask,
        age, sex_id, abo_id, rh_id,
    ):
        _, event_feature = self.event_encoder(
            event_ids, item_mask, time_delta, static_feat, lengths
        )
        _, microbe_feature = self.microbe_encoder(
            microbe_ids, counts, type_ids, microbe_mask
        )
        event_base = self.event_adapter(event_feature)
        microbe_base = self.microbe_adapter(microbe_feature)
        event_z = F.normalize(self.event_contrastive_head(event_base), dim=-1)
        microbe_z = F.normalize(self.microbe_contrastive_head(microbe_base), dim=-1)
        context_feature = self.context_encoder(torch.cat([
            age,
            self.sex_embedding(sex_id),
            self.abo_embedding(abo_id),
            self.rh_embedding(rh_id),
        ], dim=-1))
        final_rep = torch.cat([event_base, microbe_base, context_feature], dim=-1)
        return {
            "logits": self.classifier(final_rep),
            "final_rep": final_rep,
            "event_z": event_z,
            "microbe_z": microbe_z,
        }


def cross_modal_contrastive_loss(event_z, microbe_z, labels, mode, temperature=0.1):
    similarity = event_z @ microbe_z.transpose(0, 1) / temperature
    if mode == "patient":
        targets = torch.arange(similarity.size(0), device=similarity.device)
        return 0.5 * (
            F.cross_entropy(similarity, targets)
            + F.cross_entropy(similarity.transpose(0, 1), targets)
        )

    positive_mask = (labels @ labels.transpose(0, 1) > 0).float()

    def multi_positive_nce(logits, mask):
        log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        positive_count = mask.sum(dim=1).clamp_min(1.0)
        return -((log_probability * mask).sum(dim=1) / positive_count).mean()

    return 0.5 * (
        multi_positive_nce(similarity, positive_mask)
        + multi_positive_nce(similarity.transpose(0, 1), positive_mask.transpose(0, 1))
    )


from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
)
from torch.optim.lr_scheduler import ReduceLROnPlateau
from EHR分析.repository.model.static import tree_dist_tensor
import copy
import random

seed = 44

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

num_classes = len(keep_labels)
static_input_dim = len(seq_list.iloc[0]["STATIC"])
num_microbe_tokens = max(zhong_vocab.values()) + 1

print("num_classes:", num_classes)
print("static_input_dim:", static_input_dim)
print("num_microbe_tokens:", num_microbe_tokens)
print("num_events:", num_events)
print("train/valid/test:", len(train_ids), len(valid_ids), len(test_ids))


batch_size = 32
all_loader = DataLoader(
    EHRDataset(index),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=EHR_collate_fn,
        drop_last=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
)
train_loader = DataLoader(
    EHRDataset(train_ids),
    batch_size=batch_size,
    shuffle=True,
    collate_fn=EHR_collate_fn,
    drop_last=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

valid_loader = DataLoader(
    EHRDataset(valid_ids),
    batch_size=batch_size,
    shuffle=False,
    collate_fn=EHR_collate_fn,
    drop_last=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

test_loader = DataLoader(
    EHRDataset(test_ids),
    batch_size=batch_size,
    shuffle=False,
    collate_fn=EHR_collate_fn,
    drop_last=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)


# -------------------- 4. 计算多标签 pos_weight --------------------

train_targets = np.stack(
    [
        make_multihot(static_data.loc[pid]["label"])
        for pid in train_ids
    ]
).astype(np.float32)

positive_count = train_targets.sum(axis=0)
negative_count = len(train_targets) - positive_count

pos_weight = negative_count / np.maximum(positive_count, 1.0)
pos_weight = np.clip(pos_weight, 1.0, 30.0)

pos_weight = torch.tensor(
    pos_weight,
    dtype=torch.float32,
    device=device,
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight,
)


# -------------------- 5. 创建双模态 DecAlign --------------------

model = TwoModalContrastiveModel(
    num_events=num_events,
    static_input_dim=static_input_dim,
    num_microbe_tokens=num_microbe_tokens,
    tree_dist=tree_dist_tensor,
    num_classes=num_classes,
    num_sex_categories=num_sex_categories,
    num_abo_categories=num_abo_categories,
    num_rh_categories=num_rh_categories,

    event_dim=64,
    gru_hidden_dim=64,
    gru_static_dim=64,

    microbe_emb_dim=64,
    microbe_nhead=4,
    microbe_layers=2,

    model_dim=128,
    dropout=0.3,
).to(device)


# -------------------- 6. 优化参数 --------------------

learning_rate = 3e-4
weight_decay = 1e-4

contrastive_weight = 0.05
contrastive_temperature = 0.1

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay,
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
)


# -------------------- 7. 将 batch 放到设备 --------------------

def move_batch_to_device(batch):
    (
        microbe_ids,
        counts,
        type_ids,
        microbe_mask,
        event_ids,
        item_mask,
        time_delta,
        static_feat,
        lengths,
        age,
        sex_id,
        abo_id,
        rh_id,
        labels,
    ) = batch

    return {
        "microbe_ids": microbe_ids.to(
            device,
            non_blocking=True,
        ),
        "counts": counts.to(
            device,
            non_blocking=True,
        ),
        "type_ids": type_ids.to(
            device,
            non_blocking=True,
        ),
        "microbe_mask": microbe_mask.to(
            device,
            non_blocking=True,
        ),
        "event_ids": event_ids.to(
            device,
            non_blocking=True,
        ),
        "item_mask": item_mask.to(
            device,
            non_blocking=True,
        ),
        "time_delta": time_delta.to(
            device,
            non_blocking=True,
        ),
        "static_feat": static_feat.to(
            device,
            non_blocking=True,
        ),
        "lengths": lengths.to(
            device,
            non_blocking=True,
        ),
        "age": age.to(device, non_blocking=True),
        "sex_id": sex_id.to(device, non_blocking=True),
        "abo_id": abo_id.to(device, non_blocking=True),
        "rh_id": rh_id.to(device, non_blocking=True),
        "labels": labels.to(
            device,
            non_blocking=True,
        ),
    }

def compute_total_loss(outputs, labels):
    task_loss = criterion(
        outputs["logits"],
        labels,
    )

    contrastive_loss = cross_modal_contrastive_loss(
        outputs["event_z"],
        outputs["microbe_z"],
        labels,
        mode=CONTRASTIVE_MODE,
        temperature=contrastive_temperature,
    )
    total_loss = task_loss

    return total_loss, {
        "task": task_loss,
        "contrastive": contrastive_loss,
    }


# -------------------- 9. 多标签评价指标 --------------------

def calculate_metrics(labels, probabilities, threshold=0.5):
    predictions = (
        probabilities >= threshold
    ).astype(np.int32)

    labels = labels.astype(np.int32)

    metrics = {
        # 严格准确率：一个患者的所有标签都正确才算正确
        "subset_accuracy": accuracy_score(
            labels,
            predictions,
        ),

        # 对所有标签元素计算的平均正确率
        "label_accuracy": (
            predictions == labels
        ).mean(),

        "micro_f1": f1_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),

        "weighted_f1": f1_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0,
        ),

        "micro_precision": precision_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),

        "micro_recall": recall_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),
    }

    try:
        metrics["micro_ap"] = average_precision_score(
            labels,
            probabilities,
            average="micro",
        )

        metrics["macro_ap"] = average_precision_score(
            labels,
            probabilities,
            average="macro",
        )
    except ValueError:
        metrics["micro_ap"] = 0.0
        metrics["macro_ap"] = 0.0

    return metrics


# -------------------- 10. 单轮训练 --------------------

def train_one_epoch(model, loader):
    model.train()

    loss_sum = {
        "total": 0.0,
        "task": 0.0,
        "contrastive": 0.0,
    }

    all_probabilities = []
    all_labels = []

    for batch in loader:
        data = move_batch_to_device(batch)
        labels = data.pop("labels")

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            event_ids=data["event_ids"],
            item_mask=data["item_mask"],
            time_delta=data["time_delta"],
            static_feat=data["static_feat"],
            lengths=data["lengths"],
            microbe_ids=data["microbe_ids"],
            counts=data["counts"],
            type_ids=data["type_ids"],
            microbe_mask=data["microbe_mask"],
            age=data["age"],
            sex_id=data["sex_id"],
            abo_id=data["abo_id"],
            rh_id=data["rh_id"],
        )

        total_loss, loss_parts = compute_total_loss(
            outputs,
            labels,
        )

        if not torch.isfinite(total_loss):
            print(
                "跳过非有限损失 batch:",
                {
                    key: float(value.detach().cpu())
                    for key, value in loss_parts.items()
                },
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        loss_sum["total"] += total_loss.item()

        for name in ("task", "contrastive"):
            loss_sum[name] += loss_parts[name].item()

        probabilities = torch.sigmoid(
            outputs["logits"]
        )

        all_probabilities.append(
            probabilities.detach().cpu()
        )

        all_labels.append(
            labels.detach().cpu()
        )

    num_batches = max(len(all_probabilities), 1)

    for name in loss_sum:
        loss_sum[name] /= num_batches

    probabilities = torch.cat(
        all_probabilities,
        dim=0,
    ).numpy()

    labels = torch.cat(
        all_labels,
        dim=0,
    ).numpy()

    metrics = calculate_metrics(
        labels,
        probabilities,
        threshold=0.5,
    )

    return loss_sum, metrics


# -------------------- 11. 验证和测试 --------------------

@torch.no_grad()
def evaluate(model, loader, threshold=0.5):
    model.eval()

    loss_sum = {
        "total": 0.0,
        "task": 0.0,
        "contrastive": 0.0,
    }

    all_probabilities = []
    all_labels = []

    for batch in loader:
        data = move_batch_to_device(batch)
        labels = data.pop("labels")

        outputs = model(
            event_ids=data["event_ids"],
            item_mask=data["item_mask"],
            time_delta=data["time_delta"],
            static_feat=data["static_feat"],
            lengths=data["lengths"],
            microbe_ids=data["microbe_ids"],
            counts=data["counts"],
            type_ids=data["type_ids"],
            microbe_mask=data["microbe_mask"],
            age=data["age"],
            sex_id=data["sex_id"],
            abo_id=data["abo_id"],
            rh_id=data["rh_id"],
        )

        total_loss, loss_parts = compute_total_loss(
            outputs,
            labels,
        )

        loss_sum["total"] += total_loss.item()

        for name in ("task", "contrastive"):
            loss_sum[name] += loss_parts[name].item()

        all_probabilities.append(
            torch.sigmoid(outputs["logits"]).cpu()
        )

        all_labels.append(
            labels.cpu()
        )

    num_batches = max(len(loader), 1)

    for name in loss_sum:
        loss_sum[name] /= num_batches

    probabilities = torch.cat(
        all_probabilities,
        dim=0,
    ).numpy()

    labels = torch.cat(
        all_labels,
        dim=0,
    ).numpy()

    metrics = calculate_metrics(
        labels,
        probabilities,
        threshold=threshold,
    )

    return loss_sum, metrics, probabilities, labels


# -------------------- 12. 在验证集搜索统一阈值 --------------------

def find_best_threshold(labels, probabilities):
    best_threshold = 0.5
    best_micro_f1 = -1.0

    for threshold in np.arange(
        0.10,
        0.91,
        0.05,
    ):
        predictions = (
            probabilities >= threshold
        ).astype(np.int32)

        score = f1_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        )

        if score > best_micro_f1:
            best_micro_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_micro_f1


# -------------------- 13. 日志输出 --------------------

def print_epoch_result(
    epoch,
    train_loss,
    train_metrics,
    valid_loss,
    valid_metrics,
):
    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch:03d} | "
        f"lr={current_lr:.2e} | "
        f"train_total={train_loss['total']:.4f} | "
        f"train_task={train_loss['task']:.4f} | "
        f"train_contrastive={train_loss['contrastive']:.4f} | "
        f"train_micro_f1={train_metrics['micro_f1']:.4f} | "
        f"valid_total={valid_loss['total']:.4f} | "
        f"valid_micro_f1={valid_metrics['micro_f1']:.4f} | "
        f"valid_macro_f1={valid_metrics['macro_f1']:.4f} | "
        f"valid_micro_ap={valid_metrics['micro_ap']:.4f}"
    )

'''
# ============================================================
# 15. 加载已经保存的最佳模型，不重新训练
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

model_save_path = f"best_two_modal_contrastive_{CONTRASTIVE_MODE}.pt"
output_csv_path = "disease_accuracy_above_0.6.csv"

if not os.path.exists(model_save_path):
    raise FileNotFoundError(
        f"找不到模型文件：{os.path.abspath(model_save_path)}"
    )

checkpoint = torch.load(
    model_save_path,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

saved_epoch = checkpoint.get("epoch", "unknown")
saved_valid_micro_f1 = checkpoint.get(
    "valid_micro_f1",
    float("nan"),
)

print("\n========== Loaded Checkpoint ==========")
print("model_path:", os.path.abspath(model_save_path))
print("saved_epoch:", saved_epoch)
print(
    "saved_valid_micro_f1:",
    f"{saved_valid_micro_f1:.4f}"
    if isinstance(saved_valid_micro_f1, (int, float))
    else saved_valid_micro_f1,
)


# ============================================================
# 16. 在验证集上重新确定统一阈值
# ============================================================

(
    valid_loss,
    valid_metrics,
    valid_probabilities,
    valid_labels,
) = evaluate(
    model,
    valid_loader,
    threshold=0.5,
)

best_threshold, threshold_valid_f1 = find_best_threshold(
    valid_labels,
    valid_probabilities,
)

print("\n========== Validation Threshold ==========")
print(f"best_threshold: {best_threshold:.2f}")
print(
    f"validation_micro_f1_at_best_threshold: "
    f"{threshold_valid_f1:.4f}"
)

all_features = []
all_label = []

with torch.no_grad():
    for batch in all_loader:
        data = move_batch_to_device(batch)
        labels = data.pop("labels")
        outputs = model(
                    event_ids=data["event_ids"],
                    item_mask=data["item_mask"],
                    time_delta=data["time_delta"],
                    static_feat=data["static_feat"],
                    lengths=data["lengths"],
                    microbe_ids=data["microbe_ids"],
                    counts=data["counts"],
                    type_ids=data["type_ids"],
                    microbe_mask=data["microbe_mask"],
                    age=data["age"],
                    sex_id=data["sex_id"],
                    abo_id=data["abo_id"],
                    rh_id=data["rh_id"],
                )

        all_features.append(outputs['final_rep'].cpu())
        all_label.append(labels.cpu())

all_features = torch.cat(all_features, dim=0).numpy()
all_label = torch.cat(all_label, dim=0).numpy()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap.umap_ as umap
from sklearn.preprocessing import StandardScaler

all_features = np.asarray(all_features)
all_label = np.asarray(all_label)

label_names = [
    "Sepsis",
    "Septic shock",
    "Acute respiratory distress syndrome",
    "Multiple organ failure",
    "Pulmonary insufficiency",
    "Acute liver failure",
    "Cardiorespiratory arrest",
    "Bacterial pneumonia",
    "Viral encephalitis",
    "Intracranial infection"
]

features_scaled = StandardScaler().fit_transform(all_features)

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42
)

embedding = reducer.fit_transform(features_scaled)

positive_count = all_label.sum(axis=1)
plot_labels = np.full(len(all_label), "Multiple labels", dtype=object)

plot_labels[positive_count == 0] = "No positive label"

single_mask = positive_count == 1
single_label_index = all_label[single_mask].argmax(axis=1)

plot_labels[single_mask] = [
    label_names[i] for i in single_label_index
]

unique_labels = [
    name for name in label_names if name in plot_labels
]

if "Multiple labels" in  plot_labels:
    unique_labels.append("Multiple labels")
    i = unique_labels.index("Multiple labels")
    unique_labels[0], unique_labels[i] = unique_labels[i], unique_labels[0]

if "No positive label" in plot_labels:
    unique_labels.append("No positive label")

colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
plt.figure(figsize=(12, 9))

for color, label in zip(colors, unique_labels):
    mask = plot_labels == label

    plt.scatter(
        embedding[mask, 0],
        embedding[mask, 1],
        s=35,
        alpha=0.75,
        color=color,
        label=f"{label} (n={mask.sum()})",
        edgecolors="none"
    )

plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.title("UMAP Visualization of Patient Representations")

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    frameon=False
)

plt.tight_layout()
plt.savefig(
    "patient_representation_umap.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

umap_df = pd.DataFrame({
    "UMAP_1": embedding[:, 0],
    "UMAP_2": embedding[:, 1],
    "label": plot_labels
})

umap_df.to_csv(
    "patient_representation_umap.csv",
    index=False
)

# ============================================================
# 17. 在测试集上进行预测
# ============================================================

(
    test_loss,
    test_metrics,
    test_probabilities,
    test_labels,
) = evaluate(
    model,
    test_loader,
    threshold=best_threshold,
)

test_labels = np.asarray(
    test_labels,
    dtype=np.int32,
)

test_probabilities = np.asarray(
    test_probabilities,
    dtype=np.float32,
)

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

# evaluate()返回的测试集结果
test_labels = np.asarray(
    test_labels,
    dtype=np.int32,
)

test_probabilities = np.asarray(
    test_probabilities,
    dtype=np.float32,
)

test_predictions = (
    test_probabilities >= best_threshold
).astype(np.int32)

if test_labels.ndim != 2:
    raise ValueError(
        f"test_labels必须是二维矩阵，"
        f"当前形状为{test_labels.shape}"
    )

if test_predictions.shape != test_labels.shape:
    raise ValueError(
        f"预测与标签形状不同："
        f"{test_predictions.shape}和{test_labels.shape}"
    )

num_test_samples, num_diseases = test_labels.shape

if len(keep_labels) != num_diseases:
    raise ValueError(
        f"keep_labels包含{len(keep_labels)}个疾病，"
        f"但模型输出{num_diseases}个疾病"
    )

disease_results = []

for disease_index in range(num_diseases):
    disease_name = str(
        keep_labels[disease_index]
    )

    y_true = test_labels[:, disease_index]
    y_pred = test_predictions[:, disease_index]
    y_probability = test_probabilities[:, disease_index]

    tp = int(
        ((y_true == 1) & (y_pred == 1)).sum()
    )
    tn = int(
        ((y_true == 0) & (y_pred == 0)).sum()
    )
    fp = int(
        ((y_true == 0) & (y_pred == 1)).sum()
    )
    fn = int(
        ((y_true == 1) & (y_pred == 0)).sum()
    )

    positive_samples = int(
        (y_true == 1).sum()
    )
    negative_samples = int(
        (y_true == 0).sum()
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    if positive_samples > 0:
        average_precision = average_precision_score(
            y_true,
            y_probability,
        )
    else:
        average_precision = np.nan

    disease_results.append(
        {
            "disease_index": disease_index,
            "disease": disease_name,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "average_precision": float(average_precision),
            "positive_samples": positive_samples,
            "negative_samples": negative_samples,
            "predicted_positive": int(y_pred.sum()),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "threshold": float(best_threshold),
        }
    )

# 这里正式创建DataFrame
disease_metrics_df = pd.DataFrame(
    disease_results
)


# ============================================================
# 筛选accuracy和recall同时大于0.6的疾病
# ============================================================

qualified_diseases_df = (
    disease_metrics_df[
        (disease_metrics_df["accuracy"] > 0)
        &
        (disease_metrics_df["recall"] > 0)
    ]
    .sort_values(
        by=["accuracy", "recall", "f1"],
        ascending=[False, False, False],
    )
    .reset_index(drop=True)
)

print(
    "\n========== Accuracy > 0.6 "
    "and Recall > 0.6 =========="
)

if qualified_diseases_df.empty:
    print("没有同时满足条件的疾病。")
else:
    for row in qualified_diseases_df.itertuples(
        index=False
    ):
        print(
            f"{row.disease} | "
            f"accuracy={row.accuracy:.4f} | "
            f"recall={row.recall:.4f} | "
            f"precision={row.precision:.4f} | "
            f"F1={row.f1:.4f} | "
            f"positive_samples={row.positive_samples}"
        )

print(
    f"\n符合条件的疾病数量："
    f"{len(qualified_diseases_df)}/{num_diseases}"
)

output_path = (
    "diseases_accuracy_and_recall_above_0.6.csv"
)

qualified_diseases_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig",
)

print(
    "结果已保存到：",
    os.path.abspath(output_path),
)

'''
# -------------------- 14. 正式训练 --------------------

num_epochs = 100
early_stop_patience = 12
model_save_path = f"best_two_modal_contrastive_{CONTRASTIVE_MODE}.pt"

best_valid_score = -float("inf")
best_epoch = 0
best_state = None
epochs_without_improvement = 0

for epoch in range(1, num_epochs + 1):
    train_loss, train_metrics = train_one_epoch(
        model,
        train_loader,
    )

    (
        valid_loss,
        valid_metrics,
        valid_probabilities,
        valid_labels,
    ) = evaluate(
        model,
        valid_loader,
        threshold=0.5,
    )

    # 使用 micro-F1 选择最佳模型
    valid_score = valid_metrics["micro_f1"]

    scheduler.step(valid_score)

    print_epoch_result(
        epoch,
        train_loss,
        train_metrics,
        valid_loss,
        valid_metrics,
    )

    if valid_score > best_valid_score:
        best_valid_score = valid_score
        best_epoch = epoch
        epochs_without_improvement = 0

        best_state = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": best_state,
                "optimizer_state_dict": optimizer.state_dict(),
                "valid_micro_f1": best_valid_score,
                "num_events": num_events,
                "num_microbe_tokens": num_microbe_tokens,
                "static_input_dim": static_input_dim,
                "num_classes": num_classes,
                "num_sex_categories": num_sex_categories,
                "num_abo_categories": num_abo_categories,
                "num_rh_categories": num_rh_categories,
                "age_mean": age_mean,
                "age_std": age_std,
                "age_median": age_median,
            },
            model_save_path,
        )

        print(
            f"保存最佳模型：epoch={epoch}, "
            f"valid_micro_f1={best_valid_score:.4f}"
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= early_stop_patience:
        print(
            f"Early stopping：连续 "
            f"{early_stop_patience} 轮没有提升"
        )
        break


# -------------------- 15. 加载最佳模型 --------------------

if best_state is not None:
    model.load_state_dict(best_state)
else:
    checkpoint = torch.load(
        model_save_path,
        map_location=device,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

print(
    f"最佳 epoch={best_epoch}, "
    f"验证集 micro-F1={best_valid_score:.4f}"
)


# -------------------- 16. 用最佳模型确定阈值 --------------------

(
    _,
    _,
    valid_probabilities,
    valid_labels,
) = evaluate(
    model,
    valid_loader,
    threshold=0.5,
)

best_threshold, threshold_valid_f1 = find_best_threshold(
    valid_labels,
    valid_probabilities,
)

print(
    f"最佳统一阈值={best_threshold:.2f}, "
    f"对应验证集 micro-F1={threshold_valid_f1:.4f}"
)


# 在测试集上评估
test_loss, test_metrics, test_probabilities, test_labels = evaluate(
    model, test_loader, threshold=best_threshold
)

test_labels = np.asarray(test_labels, dtype=np.int32)
test_probabilities = np.asarray(test_probabilities, dtype=np.float32)
test_predictions = (test_probabilities >= best_threshold).astype(np.int32)

# 计算每个label的指标
disease_results = []
for disease_index in range(10):
    y_true = test_labels[:, disease_index]
    y_pred = test_predictions[:, disease_index]
    y_prob = test_probabilities[:, disease_index]
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    ap = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else np.nan
    disease_results.append({
        "disease_index": disease_index,
        "disease": str(keep_labels[disease_index]),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "average_precision": ap,
        "positive_samples": int(y_true.sum()),
        "negative_samples": int((y_true == 0).sum()),
        "predicted_positive": int(y_pred.sum()),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "threshold": best_threshold,
        "seed": seed
    })
disease_metrics_df = pd.DataFrame(disease_results)

# 保存到文件，文件名包含种子和时间戳，避免重复实验覆盖
import datetime
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = f"label_exam/per_label_metrics_seed{seed}_{timestamp}.csv"
disease_metrics_df.to_csv(save_path, index=False, encoding="utf-8-sig")
print(f"每个label的指标已保存至: {os.path.abspath(save_path)}")