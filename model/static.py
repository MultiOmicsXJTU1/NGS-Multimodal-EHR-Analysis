import pandas as pd
from EHR分析.repository.model.utils import person_df,id_to_label,int_to_lable,device,keep_labels
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
import copy

nodes = {}
with open("nodes.dmp") as f:
    for line in f:
        parts = [x.strip() for x in line.split("|") if x.strip()]
        tax_id, parent_tax_id, rank = parts[0], parts[1], parts[2]
        nodes[tax_id] = {"parent": parent_tax_id, "rank": rank}
name_to_taxids = {}
taxid_to_names = {}
with open("names.dmp") as f:
    for line in f:
        parts = [x.strip() for x in line.split("|") if x.strip()]
        tax_id, name_txt,  name_class = parts[0], parts[1], parts[2]
        name_to_taxids[name_txt] = tax_id
        taxid_to_names[tax_id] = name_txt

zhong_df = pd.read_excel("NGS病例菌属菌种序列数汇总.xlsx", sheet_name="菌种矩阵")
shu_df = pd.read_excel("NGS病例菌属菌种序列数汇总.xlsx", sheet_name="菌属矩阵")
shu_list = shu_df.columns[3:]
zhong_list = zhong_df.columns[3:]
valid_zhong = [col for col in zhong_list if col in name_to_taxids.keys()]
valid_shu = [col for col in shu_list if col in name_to_taxids.keys()]
zhong_df = zhong_df[zhong_df.columns[:3].tolist() + valid_zhong]
shu_df = shu_df[shu_df.columns[:3].tolist() + valid_shu]
zhong_list = zhong_df.columns[3:]
shu_list = shu_df.columns[3:]

id_to_id = {person_df["样本编号"][i]:person_df["完整住院号"][i] for i in range(len(person_df))}
shu_df['id'] = shu_df['病例编号'].map(id_to_id)
zhong_df['id'] = zhong_df['病例编号'].map(id_to_id)

shu_df['label'] = shu_df['id'].map(id_to_label)
zhong_df['label'] = zhong_df['id'].map(id_to_label)
shu_df.dropna(subset=["id", "label"], inplace=True)
zhong_df.dropna(subset=['id', "label"], inplace=True)
shu_df.to_csv("NGS菌属.csv",index=False, encoding="utf-8-sig")
zhong_df.to_csv("NGS菌种.csv",index=False, encoding="utf-8-sig")
print("保存完毕")
print(len(zhong_df))
def make_multihot(label_list):
    y = np.zeros(num_labels, dtype=np.float32)
    for i in label_list:y[i] = 1.0
    return y

shu_df['label'] = shu_df['id'].map(id_to_label)
zhong_df['label'] = zhong_df['id'].map(id_to_label)
num_labels = len(keep_labels)
all_microbes = sorted(set(shu_list).union(set(zhong_list)))
microbe_to_idx = {name: idx + 1 for idx, name in enumerate(all_microbes)}
num_microbe_tokens = len(microbe_to_idx) + 1

shu_vocab = {name: microbe_to_idx[name] for name in shu_list}
zhong_vocab = {name: microbe_to_idx[name] for name in zhong_list}

# 预计算菌之间的进化树距离，用作 attention logits 的先验偏置。
idx_to_microbe = {idx: name for name, idx in microbe_to_idx.items()}

def get_ancestor_depths(tax_id):
    tax_id = str(tax_id)
    depths = {}
    depth = 0
    while tax_id in nodes:
        depths[tax_id] = depth
        parent = nodes[tax_id]["parent"]
        if parent == tax_id:
            break
        tax_id = parent
        depth += 1
    return depths

ancestor_cache = {
    idx: get_ancestor_depths(name_to_taxids[name])
    for idx, name in idx_to_microbe.items()
}

tree_dist_np = np.zeros((num_microbe_tokens, num_microbe_tokens), dtype=np.float32)

for i in range(1, num_microbe_tokens):
    anc_i = ancestor_cache[i]
    for j in range(1, num_microbe_tokens):
        anc_j = ancestor_cache[j]
        common = set(anc_i.keys()) & set(anc_j.keys())
        if common:
            tree_dist_np[i, j] = min(anc_i[x] + anc_j[x] for x in common)
        else:
            tree_dist_np[i, j] = 20.0

tree_dist_np = tree_dist_np / (tree_dist_np.max() + 1e-6)
tree_dist_tensor = torch.tensor(tree_dist_np, dtype=torch.float32)

class MicrobeTaxonomyDataset(Dataset):
    def __init__(self, max_tokens=256, type = "shu"):
        self.max_tokens = max_tokens
        self.type = type

    def __len__(self):
        if self.type == "shu":
            return len(shu_df)
        elif self.type == "zhong":
            return len(zhong_df)
        else:
            raise KeyError("错误的输入数据类别")

    def __getitem__(self, idx):
        tokens = []
        if(self.type == "shu"):
            row = shu_df.iloc[idx]
            for name in shu_list:
                count = row[name]
                if count > 0:
                    log_count = np.log1p(float(count))
                    standardized_count = (log_count - taxon_mean[name]) / taxon_std[name]
                    tokens.append((shu_vocab[name], float(standardized_count), 1, float(count)))
            label = row["label"]
        elif(self.type == "zhong"):
            row = zhong_df.iloc[idx]
            for name in zhong_list:
                count = row[name]
                if count > 0:
                    log_count = np.log1p(float(count))
                    standardized_count = (log_count - taxon_mean[name]) / taxon_std[name]
                    tokens.append((zhong_vocab[name], float(standardized_count), 2, float(count)))
            label = row["label"]
        else:
            raise KeyError("错误的输入数据类别")
        tokens = sorted(tokens, key=lambda x: x[1], reverse=True)[:self.max_tokens]

        microbe_ids = []
        counts = []
        type_ids = []

        for microbe_id, count, type_id, raw_count in tokens:
            microbe_ids.append(microbe_id)
            counts.append(count)
            type_ids.append(type_id)
        y = make_multihot(label)

        return microbe_ids, counts, type_ids, y

def microbe_collate_fn(batch):
    microbe_list, count_list, type_list, y_list = zip(*batch)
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

    return microbe_tensor, count_tensor, type_tensor, mask, y_tensor

class TreeBiasedSelfAttention(nn.Module):
    def __init__(self, emb_dim, nhead, dropout=0.2):
        super().__init__()
        assert emb_dim % nhead == 0
        self.nhead = nhead
        self.head_dim = emb_dim // nhead
        self.qkv = nn.Linear(emb_dim, emb_dim * 3)
        self.out = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        # lambda 控制进化树距离对注意力分数的惩罚强度，训练中自动学习。
        self.tree_lambda = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, mask, tree_dist):
        B, K, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, K, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, K, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, K, self.nhead, self.head_dim).transpose(1, 2)

        score = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # 在 attention logits 中加入 -lambda * tree_distance，让远缘 token 的注意力自然衰减。
        # tree_bias = -F.softplus(self.tree_lambda) * tree_dist.unsqueeze(1)
        # score = score + tree_bias
        score = score.masked_fill((~mask)[:, None, None, :], -1e9)

        attn = torch.softmax(score, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, K, D)
        return self.out(out)

class TreeBiasedEncoderLayer(nn.Module):
    def __init__(self, emb_dim, nhead, dropout=0.2):
        super().__init__()
        self.attn = TreeBiasedSelfAttention(emb_dim, nhead, dropout)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 4, emb_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask, tree_dist):
        x = x + self.attn(self.norm1(x), mask, tree_dist)
        x = x + self.ffn(self.norm2(x))
        return x

class MicrobeTransformer(nn.Module):
    def __init__(
        self,
        num_microbe_tokens,
        num_labels,
        tree_dist,
        emb_dim=64,
        nhead=4,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.microbe_emb = nn.Embedding(
            num_embeddings=num_microbe_tokens,
            embedding_dim=emb_dim,
            padding_idx=0
        )

        self.type_emb = nn.Embedding(
            num_embeddings=3,
            embedding_dim=emb_dim,
            padding_idx=0
        )

        self.count_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))

        # 使用自定义 encoder，把进化树距离作为 attention bias 注入每一层。
        self.layers = nn.ModuleList([
            TreeBiasedEncoderLayer(emb_dim, nhead, dropout)
            for _ in range(num_layers)
        ])
        self.register_buffer("tree_dist", tree_dist)

        self.classifier = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, num_labels)
        )

    def forward(self, microbe_ids, counts, type_ids, mask):
        B, K = microbe_ids.shape

        x = self.microbe_emb(microbe_ids)
        x = x + self.type_emb(type_ids)
        x = x + self.count_proj(counts.unsqueeze(-1))

        cls = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)

        cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([cls_mask, mask], dim=1)

        # 根据 batch 中的菌 ID 取出 pairwise tree distance；CLS 与所有 token 的距离偏置设为 0。
        pair_dist = self.tree_dist[microbe_ids[:, :, None], microbe_ids[:, None, :]]
        full_dist = x.new_zeros(B, K + 1, K + 1)
        full_dist[:, 1:, 1:] = pair_dist

        h = x
        for layer in self.layers:
            h = layer(h, full_mask, full_dist)

        logits = self.classifier(h[:, 0])
        # print(h[:,0].shape)
        return logits,h[:,0]

dataset_type = "shu"
full_dataset = MicrobeTaxonomyDataset(
    max_tokens=256,
    type = dataset_type
)

indices = np.arange(len(full_dataset))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.3,
    random_state=42
)
valid_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.5,
    random_state=42
)

if dataset_type == "zhong":
    train_counts = zhong_df.iloc[train_idx][zhong_list]
elif dataset_type == "shu":
    train_counts = shu_df.iloc[train_idx][shu_list]
train_counts = (
    train_counts
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0.0)
    .clip(lower=0.0)
)
train_log_counts = np.log1p(train_counts)
taxon_mean = train_log_counts.mean(axis=0).fillna(0.0)
taxon_std = (
    train_log_counts.std(axis=0, ddof=0)
    .replace([np.inf, -np.inf], np.nan)
    .fillna(1.0)
    .clip(lower=1e-6)
)

train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
valid_dataset = torch.utils.data.Subset(full_dataset, valid_idx)
test_dataset = torch.utils.data.Subset(full_dataset, test_idx)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=microbe_collate_fn
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=32,
    shuffle=False,
    collate_fn=microbe_collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    collate_fn=microbe_collate_fn
)

model = MicrobeTransformer(
    num_microbe_tokens=num_microbe_tokens,
    num_labels=num_labels,
    tree_dist=tree_dist_tensor,
    emb_dim=128,
    nhead=4,
    num_layers=2,
    dropout=0.2
).to(device)

def collect_y_from_subset(subset):
    ys = []
    for idx in subset.indices:
        _, _, _, y = subset.dataset[idx]
        ys.append(y)
    return np.stack(ys)

train_y = collect_y_from_subset(train_dataset)

pos_counts = train_y.sum(axis=0)
neg_counts = train_y.shape[0] - pos_counts

pos_weight = neg_counts / np.maximum(pos_counts, 1)
pos_weight = np.clip(pos_weight, 1.0, 50.0)

pos_weight = torch.tensor(pos_weight, dtype=torch.float32).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-4,
    weight_decay=1e-3
)

def evaluate(model, loader, threshold=0.5):
    model.eval()

    total_loss = 0
    all_y = []
    all_prob = []

    with torch.no_grad():
        for microbe_ids, counts, type_ids, mask, y in loader:
            microbe_ids = microbe_ids.to(device)
            counts = counts.to(device)
            type_ids = type_ids.to(device)
            mask = mask.to(device)
            y = y.to(device)

            logits, _ = model(microbe_ids, counts, type_ids, mask)
            loss = criterion(logits, y)

            prob = torch.sigmoid(logits)

            total_loss += loss.item() * y.size(0)
            all_y.append(y.cpu().numpy())
            all_prob.append(prob.cpu().numpy())

    all_y = np.concatenate(all_y, axis=0)
    all_prob = np.concatenate(all_prob, axis=0)
    pred = (all_prob >= threshold).astype(int)

    return {
        "loss": total_loss / len(loader.dataset),
        "subset_accuracy": accuracy_score(all_y, pred),
        "label_accuracy": (all_y == pred).mean(),
        "micro_f1": f1_score(all_y, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(all_y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(all_y, pred, average="weighted", zero_division=0),
        "micro_precision": precision_score(
            all_y, pred, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            all_y, pred, average="micro", zero_division=0
        ),
        "micro_ap": average_precision_score(all_y, all_prob, average="micro"),
        "macro_ap": average_precision_score(all_y, all_prob, average="macro"),
        "y": all_y,
        "prob": all_prob,
        "pred": pred
    }

def find_best_threshold(y_true, probability):
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.arange(0.10, 0.91, 0.05):
        prediction = (probability >= threshold).astype(int)
        score = f1_score(y_true, prediction, average="micro", zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score

best_macro_f1 = -1
best_state = None
patience = 10
bad_epochs = 0
num_epochs = 50

if __name__ == "__main__":
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0

        for microbe_ids, counts, type_ids, mask, y in train_loader:
            microbe_ids = microbe_ids.to(device)
            counts = counts.to(device)
            type_ids = type_ids.to(device)
            mask = mask.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits, _ = model(microbe_ids, counts, type_ids, mask)
            loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * y.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        valid_result = evaluate(model, valid_loader, threshold=0.5)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss {train_loss:.4f} | "
            f"valid_loss {valid_result['loss']:.4f} | "
            f"valid_micro_f1 {valid_result['micro_f1']:.4f} | "
            f"valid_macro_f1 {valid_result['macro_f1']:.4f}"
        )

        if valid_result["macro_f1"] > best_macro_f1:
            best_macro_f1 = valid_result["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print("Early stopping")
            break

    model.load_state_dict(best_state)
    valid_result = evaluate(model, valid_loader, threshold=0.5)

    best_threshold, best_f1 = find_best_threshold(
        valid_result["y"],
        valid_result["prob"]
    )

    print(f"best_threshold: {best_threshold:.2f}")
    print(f"valid_micro_f1_at_best_threshold: {best_f1:.6f}")

    test_result = evaluate(model, test_loader, threshold=best_threshold)

    for metric_name in [
        "subset_accuracy",
        "label_accuracy",
        "micro_f1",
        "macro_f1",
        "weighted_f1",
        "micro_precision",
        "micro_recall",
        "micro_ap",
        "macro_ap",
    ]:
        print(f"test_{metric_name}: {test_result[metric_name]:.6f}")

    print(classification_report(
        test_result["y"],
        test_result["pred"],
        target_names=[int_to_lable[i] for i in range(num_labels)],
        zero_division=0
    ))