import pandas as pd
import numpy as np
import torch.nn as nn
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
import torch.nn.functional as F
import copy
from sklearn.model_selection import train_test_split
import pandas as pd
from collections import defaultdict
import re
import time
from collections import Counter
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from EHR分析.repository.model.utils import label_df, examine_df, id_to_label, label_to_int, keep_labels

if torch.cuda.is_available():
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
else:
    device = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

examine_df['检验时间'] = pd.to_datetime(examine_df['检验时间'])
examine_df = examine_df.sort_values('检验时间').reset_index(drop=True)
rows_dict = defaultdict(lambda: {"IDS":0, "EVENTS":[], "TIME_DELTA":0})
last_time = {}
order = []
name = examine_df['CHINESE_NAME'].unique()
feature_to_list = {name[i]:i for i in range(len(name))}

max_dict = np.zeros(len(name) + 1, dtype=np.int64)

np.maximum.at(
    max_dict,
    examine_df['CHINESE_NAME'].map(feature_to_list).to_numpy() + 1,
    examine_df['QR'].astype(int).to_numpy()
)
column_name = [f"{i}_{j}" for i in name for j in range(max_dict[feature_to_list[i]+1]+1)]

max_dict[1:] += (
    np.cumsum(max_dict[:-1])
    + np.arange(1, len(name) + 1)
)
for i in range(len(examine_df)):
    id = examine_df["???\"住院号\""][i]
    n = examine_df['CHINESE_NAME'][i]
    time = examine_df['检验时间'][i]
    result = examine_df['QR'][i] if 'QR' in examine_df.columns else None
    if pd.isna(time):
        continue
    time_key = time.strftime('%Y-%m-%d')
    key = (id, time_key)
    if key not in rows_dict:
        row = rows_dict[key]
        row["IDS"] = id
        if id not in last_time:
            row["TIME_DELTA"] = 0
        else:
            row["TIME_DELTA"] = (time - last_time[id]).days
        last_time[id] = time
        order.append(key)
    if n in name:
        idx = feature_to_list[n]
        rows_dict[key]['EVENTS'].append(max_dict[idx] + result + 1)
time_input = pd.DataFrame([rows_dict[k] for k in order],
                          columns=["IDS","EVENTS","TIME_DELTA"])
time_input['LABEL'] = time_input['IDS'].map(id_to_label)
time_input.dropna(subset=['LABEL'], inplace=True)
'''
print("样本个数",len(time_input['IDS'].unique()))
print("标签个数",len(time_input['LABEL'].unique()))
print("原本标签个数",len(label_df["ICD_NAME"].unique()))
'''
seq_list = time_input.groupby("IDS").agg({
    "EVENTS": list,
    "TIME_DELTA": list,
    "LABEL": "first"
})

patient_label = seq_list["LABEL"]
print(patient_label.index)
train_ids, temp_ids = train_test_split(
    patient_label.index,
    test_size=0.3,
    random_state=42
)

valid_ids, test_ids = train_test_split(
    temp_ids,
    test_size=0.5,
    random_state=42
)

num_events = max_dict.max().astype(int) + 1
num_classes = len(keep_labels)
print(len(column_name), num_classes)
print("num_events", num_events)
print("num_classes", num_classes)

def build_static_feature(events_list, deltas, num_events):
    feat = np.zeros(num_events + 3, dtype=np.float32)
    for visit_events in events_list:
        if isinstance(visit_events, list):
            for eid in visit_events:
                eid = int(eid)
                if 0 < eid < num_events:
                    feat[eid] += 1.0

    deltas = np.array(deltas, dtype=np.float32)
    feat[num_events] = len(events_list) #event数量
    feat[num_events + 1] = deltas.mean() if len(deltas) > 0 else 0.0 #平均时间间隔
    feat[num_events + 2] = deltas.max() if len(deltas) > 0 else 0.0 #最大时间间隔
    return feat

# Patient-level 统计分支：保留 LightGBM 擅长的全局计数信息，再与 GRU 时序表示融合。
static_features = []
for pid in seq_list.index:
    row = seq_list.loc[pid]
    static_features.append(build_static_feature(row["EVENTS"], row["TIME_DELTA"], num_events))

static_features = np.stack(static_features)
static_features = np.log1p(static_features)

static_scaler = StandardScaler()
static_scaler.fit(static_features[seq_list.index.isin(train_ids)])
static_features = static_scaler.transform(static_features).astype(np.float32)

seq_list["STATIC"] = list(static_features)
static_input_dim = static_features.shape[1]

print("static_input_dim", static_input_dim)

class EventSeqDataset(Dataset):
    def __init__(self, seq_list, patient_ids, max_visits=50, max_items=200):
        self.seq_list = seq_list
        self.patient_ids = list(patient_ids)
        self.max_visits = max_visits
        self.max_items = max_items

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        row = self.seq_list.loc[pid]
        # print(pid)
        visits = row["EVENTS"]
        deltas = row["TIME_DELTA"]
        static_feat = row["STATIC"]
        y = np.zeros(len(keep_labels), dtype=np.float32)

        for label_id in row["LABEL"]:
            y[int(label_id)] = 1.0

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

        return new_visits, deltas, static_feat, y


def event_collate_fn(batch):
    visits_list, deltas_list, static_list, labels = zip(*batch)

    batch_size = len(visits_list)
    max_t = max(len(visits) for visits in visits_list)
    max_k = max(len(events) for visits in visits_list for events in visits)

    event_ids = torch.zeros(batch_size, max_t, max_k, dtype=torch.long)
    item_mask = torch.zeros(batch_size, max_t, max_k, dtype=torch.float32)
    time_delta = torch.zeros(batch_size, max_t, dtype=torch.float32)
    static_feat = torch.tensor(np.stack(static_list), dtype=torch.float32)
    lengths = torch.zeros(batch_size, dtype=torch.long)

    for b, visits in enumerate(visits_list):
        lengths[b] = len(visits)

        for t, events in enumerate(visits):
            k = len(events)
            event_ids[b, t, :k] = torch.tensor([int(e) for e in events], dtype=torch.long)
            valid_k = sum(1 for e in events if int(e) > 0)
            if valid_k > 0:
                item_mask[b, t, :k] = (event_ids[b, t, :k] > 0).float()

        time_delta[b, :len(deltas_list[b])] = torch.tensor(deltas_list[b], dtype=torch.float32)

    labels = torch.tensor(labels, dtype=torch.float32)

    return event_ids, item_mask, time_delta, static_feat, lengths, labels

train_loader = DataLoader(
    EventSeqDataset(seq_list, train_ids, max_visits=50, max_items=200),
    batch_size=32,
    shuffle=True,
    collate_fn=event_collate_fn
)

valid_loader = DataLoader(
    EventSeqDataset(seq_list, valid_ids, max_visits=50, max_items=200),
    batch_size=32,
    shuffle=False,
    collate_fn=event_collate_fn
)

test_loader = DataLoader(
    EventSeqDataset(seq_list, test_ids, max_visits=50, max_items=200),
    batch_size=32,
    shuffle=False,
    collate_fn=event_collate_fn
)


class EventGRUClassifier(nn.Module):
    def __init__(
        self,
        num_events,
        num_classes,
        static_input_dim,
        event_dim=64,
        hidden_dim=64,
        static_dim=128,
        dropout=0.3
    ):
        super().__init__()

        self.event_emb = nn.Embedding(
            num_embeddings=num_events,
            embedding_dim=event_dim,
            padding_idx=0
        )

        self.item_attn = nn.Linear(event_dim, 1)

        # attention、mean和max分别保留重要性、总体组成及强响应信息。
        self.item_fusion = nn.Sequential(
            nn.Linear(event_dim * 3 + 1, event_dim),
            nn.LayerNorm(event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.time_proj = nn.Sequential(
            nn.Linear(2, event_dim),
            nn.LayerNorm(event_dim),
            nn.GELU(),
        )

        self.visit_input_proj = nn.Sequential(
            nn.Linear(event_dim * 2, event_dim),
            nn.LayerNorm(event_dim),
            nn.GELU(),
        )

        self.gru = nn.GRU(
            input_size=event_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.visit_attn = nn.Linear(hidden_dim * 2, 1)

        self.static_proj = nn.Sequential(
            nn.Linear(static_input_dim, static_dim * 2),
            nn.LayerNorm(static_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(static_dim * 2, static_dim),
            nn.LayerNorm(static_dim),
            nn.GELU(),
        )

        self.sequence_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, static_dim),
            nn.LayerNorm(static_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.sequence_classifier = nn.Linear(static_dim, num_classes)
        self.static_classifier = nn.Linear(static_dim, num_classes)
        self.fusion_gate = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(static_dim * 2, num_classes),
            nn.Sigmoid(),
        )

    def forward(self, event_ids, item_mask, time_delta, static_feat, lengths):
        emb = self.event_emb(event_ids)       # [B, T, K, D]

        # Visit 内部不用简单平均，改成 attention pooling，让模型自己挑关键检验项。
        item_scores = self.item_attn(emb).squeeze(-1)  # [B, T, K]
        item_scores = item_scores.masked_fill(item_mask == 0, -1e9)
        item_weights = torch.softmax(item_scores, dim=-1).unsqueeze(-1)
        attention_pool = (emb * item_weights).sum(dim=2)

        mask = item_mask.unsqueeze(-1)
        item_count = mask.sum(dim=2).clamp_min(1.0)
        mean_pool = (emb * mask).sum(dim=2) / item_count

        max_input = emb.masked_fill(mask == 0, -1e4)
        max_pool = max_input.max(dim=2).values
        empty_visit = item_mask.sum(dim=2) == 0
        max_pool = max_pool.masked_fill(empty_visit.unsqueeze(-1), 0.0)

        log_item_count = torch.log1p(item_count)
        visit_emb = self.item_fusion(torch.cat(
            [attention_pool, mean_pool, max_pool, log_item_count], dim=-1
        ))

        log_delta = torch.log1p(time_delta)
        cumulative_time = torch.cumsum(time_delta, dim=1)
        log_cumulative_time = torch.log1p(cumulative_time)
        time_feature = self.time_proj(torch.stack(
            [log_delta, log_cumulative_time], dim=-1
        ))
        visit_emb = self.visit_input_proj(torch.cat(
            [visit_emb, time_feature], dim=-1
        ))

        packed = nn.utils.rnn.pack_padded_sequence(
            visit_emb,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=visit_emb.size(1)
        )  # [B, T, 2H]
        batch_size, max_t, _ = output.shape
        visit_mask = (
            torch.arange(max_t, device=output.device)
            .unsqueeze(0)
            .expand(batch_size, max_t)
            < lengths.unsqueeze(1)
        )

        # 患者层面也做 attention pooling，不只依赖最后一次 visit。
        visit_scores = self.visit_attn(output).squeeze(-1)
        visit_scores = visit_scores.masked_fill(~visit_mask, -1e9)
        visit_weights = torch.softmax(visit_scores, dim=1).unsqueeze(-1)
        attention_h = (output * visit_weights).sum(dim=1)
        masked_output = output.masked_fill(~visit_mask.unsqueeze(-1), -1e4)
        max_h = masked_output.max(dim=1).values
        h = torch.cat([attention_h, max_h], dim=1)
        sequence_h = self.sequence_proj(h)
        static_h = self.static_proj(static_feat)
        gate = self.fusion_gate(torch.cat([sequence_h, static_h], dim=1))
        sequence_logits = self.sequence_classifier(sequence_h)
        static_logits = self.static_classifier(static_h)
        logits = gate * sequence_logits + (1.0 - gate) * static_logits
        fused_feature = torch.cat([sequence_h, static_h], dim=1)
        return logits, fused_feature

model = EventGRUClassifier(
    num_events=num_events,
    num_classes=num_classes,
    static_input_dim=static_input_dim,
    event_dim=64,
    hidden_dim=64,
    static_dim=128,
    dropout=0.3
).to(device)

class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, samples_per_class, beta=0.99, gamma=1.5):
        super().__init__()
        samples_per_class = np.asarray(samples_per_class, dtype=np.float32)
        effective_num = 1.0 - np.power(beta, samples_per_class)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
        weights = weights / weights.mean()
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        sample_weights = self.weights[targets]
        loss = sample_weights * ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()

class_counts = np.zeros(num_classes, dtype=np.float32)

for label_list in patient_label.loc[train_ids]:
    for label_id in label_list:
        class_counts[int(label_id)] += 1

num_train_samples = len(train_ids)

pos_weight = (
    num_train_samples - class_counts
) / np.maximum(class_counts, 1.0)

pos_weight = torch.tensor(
    pos_weight,
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
)

def evaluate(model, loader, threshold=0.5):
    model.eval()

    total_loss = 0
    all_y = []
    all_pred = []
    all_proba = []

    with torch.no_grad():
        for event_ids, item_mask, time_delta, static_feat, lengths, labels in loader:
            event_ids = event_ids.to(device)
            item_mask = item_mask.to(device)
            time_delta = time_delta.to(device)
            static_feat = static_feat.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            logits, _ = model(
                event_ids,
                item_mask,
                time_delta,
                static_feat,
                lengths
            )

            loss = criterion(logits, labels)

            # 多标签使用sigmoid
            proba = torch.sigmoid(logits)

            # 每个标签独立判断
            pred = (proba >= threshold).int()

            total_loss += loss.item() * labels.size(0)

            all_y.append(labels.cpu().numpy().astype(int))
            all_pred.append(pred.cpu().numpy())
            all_proba.append(proba.cpu().numpy())

    all_y = np.concatenate(all_y, axis=0)
    all_pred = np.concatenate(all_pred, axis=0)
    all_proba = np.concatenate(all_proba, axis=0)

    return {
        "loss": total_loss / len(loader.dataset),

        # 多标签accuracy要求一个样本的所有标签全部正确
        "acc": accuracy_score(all_y, all_pred),

        "micro_f1": f1_score(
            all_y,
            all_pred,
            average="micro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            all_y,
            all_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            all_y,
            all_pred,
            average="weighted",
            zero_division=0
        ),

        "label_accuracy": (all_y == all_pred).mean(),

        "micro_precision": precision_score(
            all_y,
            all_pred,
            average="micro",
            zero_division=0
        ),

        "micro_recall": recall_score(
            all_y,
            all_pred,
            average="micro",
            zero_division=0
        ),

        "micro_ap": average_precision_score(
            all_y,
            all_proba,
            average="micro"
        ),

        "macro_ap": average_precision_score(
            all_y,
            all_proba,
            average="macro"
        ),

        "y": all_y,
        "pred": all_pred,
        "proba": all_proba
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
best_f1 = -1
best_state = None
patience = 10
bad_epochs = 0
num_epochs = 50

if __name__ == "__main__":
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0

        for event_ids, item_mask, time_delta, static_feat, lengths, labels in train_loader:
            event_ids = event_ids.to(device)
            item_mask = item_mask.to(device)
            time_delta = time_delta.to(device)
            static_feat = static_feat.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits, _ = model(event_ids, item_mask, time_delta, static_feat, lengths)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
        train_loss = total_loss / len(train_loader.dataset)
        valid_result = evaluate(model, valid_loader)
        scheduler.step(valid_result["macro_f1"])

        print(
            f"Epoch {epoch:03d} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e} | "
            f"train_loss {train_loss:.4f} | "
            f"valid_loss {valid_result['loss']:.4f} | "
            f"valid_acc {valid_result['acc']:.4f} | "
            f"valid_micro_f1 {valid_result['micro_f1']:.4f} | "
            f"valid_macro_f1 {valid_result['macro_f1']:.4f} | "
            f"valid_weighted_f1 {valid_result['weighted_f1']:.4f}"
        )

        if valid_result["macro_f1"] > best_f1:
            best_f1 = valid_result["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print("Early stopping")
            break

    model.load_state_dict(best_state)
    # =========================
    # 6. 测试集结果
    # =========================

    valid_for_threshold = evaluate(model, valid_loader, threshold=0.5)
    best_threshold, valid_threshold_f1 = find_best_threshold(
        valid_for_threshold["y"],
        valid_for_threshold["proba"]
    )

    test_result = evaluate(model, test_loader, threshold=best_threshold)

    y_true = test_result["y"]
    y_pred = test_result["pred"]
    proba = test_result["proba"]

    print(f"best_threshold: {best_threshold:.2f}")
    print(f"valid_micro_f1_at_best_threshold: {valid_threshold_f1:.6f}")
    output_metrics = {
        "subset_accuracy": "acc",
        "label_accuracy": "label_accuracy",
        "micro_f1": "micro_f1",
        "macro_f1": "macro_f1",
        "weighted_f1": "weighted_f1",
        "micro_precision": "micro_precision",
        "micro_recall": "micro_recall",
        "micro_ap": "micro_ap",
        "macro_ap": "macro_ap",
    }
    for output_name, result_key in output_metrics.items():
        print(f"test_{output_name}: {test_result[result_key]:.6f}")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[str(label) for label in keep_labels],
            zero_division=0
        )
    )
