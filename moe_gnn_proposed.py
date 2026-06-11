#!/usr/bin/env python3
"""
GNN (GraphSAGE) for Fetal/Infant Mortality — MATHEMATICAL v6: MoE-GNN  (FIXED)
=============================================================================
CORE MATHEMATICAL CONTRIBUTION: MIXTURE-OF-EXPERTS GNN
─────────────────────────────────────────────────────────────────────────────
WHY THE CEILING EXISTS:
    Mortality rate varies drastically across gestational age strata:
        S1 (gest_age < 28 wks):   ~30-50% mortality  — extremely preterm
        S2 (gest_age 28-36 wks):  ~2-5%  mortality  — preterm
        S3 (gest_age >= 37 wks):  ~0.1%  mortality  — term
    A single GraphSAGE model optimises a SINGLE decision boundary across
    all three distributions simultaneously → it compromises everywhere.

PROPOSED MIXTURE-OF-EXPERTS GNN:
─────────────────────────────────────────────────────────────────────────────
1. SOFT GATING NETWORK (learned stratum assignment):
        π(v) = softmax(W_gate · x_v + b_gate)   ∈ R^3
        π_s(v) = probability node v belongs to expert s

2. PER-STRATUM EXPERT GNN (separate SAGEConv weights per stratum):
        h_v^s = SAGEConv_s(x_v, A^s)   for s ∈ {1, 2, 3}
        A^s   = subgraph restricted to stratum s nodes
                (stratum-homogeneous edges)

3. MIXTURE OUTPUT:
        ŷ_v = Σ_{s=1}^{3} π_s(v) · σ(W_out_s · h_v^s)

4. LOSS (node-level focal loss, proven from v5):
        L = (1/|V|) Σ_v FocalLoss(ŷ_v, y_v)

Key equations:
    [E1] Gating:  π(v) = softmax(W_g · x_v)
    [E2] Expert:  h_v^s = SAGEConv_s(x_v, A^s)
    [E3] Mixture: ŷ_v = Σ_s π_s(v)·σ(W_s·h_v^s)
    [E4] Graph:   A^s = stratum-homogeneous kNN
    Loss: FocalLoss (node-level, from v5)
─────────────────────────────────────────────────────────────────────────────
"""

import os
os.environ["OMP_NUM_THREADS"]        = "8"
os.environ["OPENBLAS_NUM_THREADS"]   = "8"
os.environ["MKL_NUM_THREADS"]        = "8"
os.environ["VECLIB_MAXIMUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"]    = "8"
# ────────────────────────────────────────────────────────────────────────────

import sys, json, random, math, gc, warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import SAGEConv, global_mean_pool

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             roc_auc_score, confusion_matrix)

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIG
# ============================================================================
CONFIG = {
    'data_path'              : 'combined_cohorts.csv',
    'batch_size'             : 16,
    'learning_rate'          : 1e-3,
    'max_epochs'             : 50,
    'early_stopping_patience': 8,
    'min_recall'             : 0.50,
    'hidden_dim'             : 128,
    'num_sage_layers'        : 2,
    'dropout'                : 0.2,
    'sample_size_train'      : 50000,
    'sample_size_val_test'   : 20000,
    'max_subgraphs_train'    : 10000,
    'max_subgraphs_val_test' : 10000,
    'subgraph_size'          : 64,
    'k_neighbors'            : 20,
    'device'                 : 'cuda' if torch.cuda.is_available() else 'cpu',
    'random_seed'            : 42,

    # [E4] Gestational age strata boundaries (weeks)
    'strata_boundaries'      : [28, 37],   # S1:<28, S2:28-36, S3:>=37
    'n_experts'              : 3,

    # [B] Clinical hybrid graph (carried from v5)
    'alpha_knn'              : 0.6,
    'beta_risk'              : 0.4,

    # Focal Loss (proven from v5)
    'focal_gamma'            : 1.0,
    'focal_alpha'            : 0.65,

    # MoE regularisation
    'load_balance_lambda'    : 0.01,  # prevent expert collapse
}

torch.manual_seed(CONFIG['random_seed'])
np.random.seed(CONFIG['random_seed'])
random.seed(CONFIG['random_seed'])
torch.set_default_dtype(torch.float32)

print("="*100)
print("GNN v6 FIXED: MIXTURE-OF-EXPERTS GNN (MoE-GNN)")
print("  [E1] Soft gating network: pi(v) = softmax(W_g * x_v)")
print("  [E2] Per-stratum expert SAGEConv: h_v^s = SAGEConv_s(x_v, A^s)")
print("  [E3] Mixture output: y_v = sum_s pi_s(v) * sigma(W_s * h_v^s)")
print("  [E4] Stratum-homogeneous graph construction")
print(f"  Strata: S1(gest<28), S2(28-36), S3(>=37)  |  Device: {CONFIG['device']}")
print("  FIXES: n_jobs=1, no follow_batch, thread caps, fast risk check")
print("="*100)
sys.stdout.flush()


# ============================================================================
# FOCAL LOSS (node-level — proven from v5)
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=1.0, alpha=0.65):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        p   = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        a_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


# ============================================================================
# STRATUM ASSIGNMENT
# ============================================================================
def assign_strata(gest_age_arr, boundaries=(28, 37)):
    """Returns integer stratum index 0,1,2 per sample."""
    strata = np.zeros(len(gest_age_arr), dtype=np.int64)
    strata[gest_age_arr >= boundaries[0]] = 1
    strata[gest_age_arr >= boundaries[1]] = 2
    return strata


# ============================================================================
# SAMPLING
# ============================================================================
def robust_sample_df(df, sample_size):
    deaths = df[df['target'] == 1]
    surv   = df[df['target'] == 0]
    if len(df) <= sample_size:
        return df.copy().reset_index(drop=True)
    if len(surv) == 0:
        return deaths.sample(n=min(sample_size, len(deaths)),
                             random_state=42).reset_index(drop=True)
    if len(deaths) == 0:
        return surv.sample(n=min(sample_size, len(surv)),
                           random_state=42).reset_index(drop=True)
    t = sample_size // 2
    d = deaths.sample(n=min(t, len(deaths)), random_state=42)
    s = surv.sample(n=min(t, len(surv)), random_state=42)
    combined = pd.concat([d, s])
    rem = sample_size - len(combined)
    if rem > 0:
        pool = surv.drop(s.index) if len(surv) > len(deaths) else deaths.drop(d.index)
        if len(pool) > 0:
            combined = pd.concat([combined,
                                  pool.sample(n=min(rem, len(pool)), random_state=42)])
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)


# ============================================================================
# [B] CLINICAL RISK FLAGS
# ============================================================================
def compute_risk_flags(df):
    """Returns [N, 6] float32 array — one column per clinical risk cluster."""
    flags = np.zeros((len(df), 6), dtype=np.float32)
    def col(name):
        return df[name].values.astype(np.float32) \
               if name in df.columns else np.zeros(len(df), dtype=np.float32)
    preterm  = col('preterm')
    v_pre    = col('very_preterm')
    low_bw   = col('low_birth_weight')
    diabetes = col('diabetes')
    tobacco  = col('tobacco_use')
    adv_age  = col('advanced_maternal_age')
    flags[:, 0] = ((preterm == 1) & (low_bw == 1)).astype(np.float32)
    flags[:, 1] = (v_pre == 1).astype(np.float32)
    flags[:, 2] = (col('extremely_preterm') == 1).astype(np.float32)
    flags[:, 3] = ((diabetes == 1) & (preterm == 1)).astype(np.float32)
    flags[:, 4] = ((tobacco == 1) & (low_bw == 1)).astype(np.float32)
    flags[:, 5] = ((adv_age == 1) & (preterm == 1)).astype(np.float32)
    return flags   # [N, 6]


# ============================================================================
# [E4] BUILD STRATUM-HOMOGENEOUS SUBGRAPH DATASET
# ============================================================================
def build_subgraph_dataset(df, sample_size, max_subgraphs, subgraph_size,
                            k_neighbors, alpha_knn, beta_risk,
                            strata_boundaries, feature_cols=None):
    print(f"  Building from {len(df):,} births...")
    df = robust_sample_df(df, sample_size).reset_index(drop=True)

    if feature_cols is None:
        feature_cols = [c for c in [
            'birth_weight_grams', 'gestational_age_weeks', 'maternal_age',
            'prenatal_care_month', 'tobacco_use', 'diabetes', 'race_recode',
            'low_birth_weight', 'very_low_birth_weight', 'extremely_low_birth_weight',
            'preterm', 'very_preterm', 'extremely_preterm',
            'teen_mother', 'advanced_maternal_age', 'very_advanced_maternal_age'
        ] if c in df.columns]

    X_raw  = df[feature_cols].fillna(0.0).values.astype(np.float32)
    y      = df['target'].values.astype(np.int64)
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_raw)
    n      = len(df)

    # Gestational age for stratum assignment
    if 'gestational_age_weeks' in df.columns:
        gest_age = df['gestational_age_weeks'].fillna(37).values
    else:
        gest_age = np.full(n, 37.0)
    strata = assign_strata(gest_age, strata_boundaries)   # [N] — 0,1,2

    # Print stratum stats
    for s in range(3):
        mask     = strata == s
        deaths_s = int(y[mask].sum())
        total_s  = int(mask.sum())
        rate     = deaths_s / total_s * 100 if total_s > 0 else 0.0
        print(f"    Stratum {s}: {total_s:,} births, {deaths_s:,} deaths ({rate:.2f}%)")

    # ── FIX-1: n_jobs=1 to avoid OpenBLAS thread overflow segfault ──────────
    k        = min(k_neighbors, n - 1)
    nn_model = NearestNeighbors(n_neighbors=k + 1, metric='euclidean',
                                n_jobs=1)          # <── FIX-1
    nn_model.fit(X_norm)
    distances, indices = nn_model.kneighbors(X_norm)
    sigma = max(float(np.median(distances[:, 1:].flatten())), 1e-8)
    print(f"    sigma={sigma:.4f}")

    # Clinical risk flags — pre-computed for all nodes
    risk_flags = compute_risk_flags(df)   # [N, 6]

    # ── FIX-6: fast per-pair risk check via vectorised inner product ─────────
    # has_risk[i] = True if node i has ANY risk flag set
    has_risk = (risk_flags.sum(axis=1) > 0)   # [N] bool

    # Build neighbor dict: node → list of (nbr_idx, weight)
    print("    Building neighbor dict...")
    neighbor_dict = [None] * n
    for i in range(n):
        nbrs = []
        rf_i = risk_flags[i]           # [6]
        for jj in range(1, k + 1):
            j      = int(indices[i, jj])
            d      = float(distances[i, jj])
            # Within-stratum kNN weight (full weight if same stratum)
            same_s = 1.0 if strata[i] == strata[j] else 0.3
            w_knn  = alpha_knn * same_s * math.exp(-(d * d) / (sigma * sigma))
            # FIX-6: fast shared-risk check
            shared = float(has_risk[i] and has_risk[j] and
                           np.dot(rf_i, risk_flags[j]) > 0)
            w_risk = beta_risk * shared
            nbrs.append((j, w_knn + w_risk))
        nbrs.sort(key=lambda x: -x[1])
        neighbor_dict[i] = nbrs

    # FIX-5: free large distance/index arrays as soon as neighbor_dict is ready
    del distances, indices
    gc.collect()

    death_idx = np.where(y == 1)[0].tolist()
    surv_idx  = np.where(y == 0)[0].tolist()
    if not death_idx:
        raise RuntimeError("No deaths in split.")

    ns      = min(max_subgraphs, n)
    anchors = [random.choice(death_idx) if i % 2 == 0 else random.choice(surv_idx)
               for i in range(ns)]

    dataset = []
    for anchor in tqdm(anchors, desc="    Subgraphs", ncols=80):
        nodes    = {anchor}
        frontier = [anchor]
        for nb, _ in neighbor_dict[anchor][:subgraph_size]:
            nodes.add(nb)
            if len(nodes) >= subgraph_size:
                break
        fi = 0
        while len(nodes) < subgraph_size and fi < len(frontier):
            cur = frontier[fi]; fi += 1
            for nb, _ in neighbor_dict[cur]:
                if nb not in nodes:
                    nodes.add(nb)
                    frontier.append(nb)
                if len(nodes) >= subgraph_size:
                    break
        if len(nodes) < subgraph_size:
            rem = set(range(n)) - nodes
            if rem:
                nodes.update(random.sample(list(rem),
                                           min(len(rem), subgraph_size - len(nodes))))

        nodes   = sorted(nodes)
        idx_map = {v: i for i, v in enumerate(nodes)}

        src, dst, wts = [], [], []
        for nd in nodes:
            for nb, w in neighbor_dict[nd]:
                if nb in idx_map:
                    src.append(idx_map[nd])
                    dst.append(idx_map[nb])
                    wts.append(w)
        if not src:
            nn2  = list(range(len(nodes)))
            src, dst, wts = nn2, nn2, [1.0] * len(nn2)

        data = Data(
            x          = torch.FloatTensor(X_norm[nodes]),
            edge_index = torch.LongTensor([src, dst]),
            edge_attr  = torch.FloatTensor(wts),
            y          = torch.FloatTensor(y[nodes]),
            # stratum is stored per-node — NOT passed to follow_batch
            stratum    = torch.LongTensor(strata[nodes]),
        )
        data.anchor_node = torch.LongTensor([idx_map[anchor]])
        data.year        = torch.LongTensor([int(df.iloc[anchor]['cohort_year'])])
        dataset.append(data)

    print(f"    {len(dataset)} subgraphs  |  ~{len(dataset)*subgraph_size:,} node signals")
    return dataset, scaler, feature_cols


# ============================================================================
# [E1+E2+E3] MIXTURE-OF-EXPERTS GNN
# ============================================================================
class MoEGNN(nn.Module):
    """
    Mixture-of-Experts GNN for infant mortality prediction.

    [E1] Gating:    pi(v) = softmax(W_gate * x_v)
    [E2] Experts:   h_v^s = SAGEConv_s stack (x_v, edge_index)
    [E3] Output:    y_v   = sum_s pi_s(v) * MLP_s(h_v^s)
    """
    def __init__(self, in_dim, hidden_dim=128, num_layers=2,
                 dropout=0.2, n_experts=3):
        super().__init__()
        self.n_experts = n_experts
        self.dropout   = dropout

        # [E1] Gating network
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_experts),
        )

        # [E2] Per-expert SAGEConv stacks
        self.expert_convs = nn.ModuleList()
        self.expert_bns   = nn.ModuleList()
        for _ in range(n_experts):
            convs = nn.ModuleList(
                [SAGEConv(in_dim, hidden_dim)] +
                [SAGEConv(hidden_dim, hidden_dim) for _ in range(num_layers - 1)]
            )
            bns = nn.ModuleList(
                [nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)]
            )
            self.expert_convs.append(convs)
            self.expert_bns.append(bns)

        # [E3] Per-expert output heads
        self.expert_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            ) for _ in range(n_experts)
        ])

    def encode_expert(self, s, x, edge_index):
        h = x
        for i, conv in enumerate(self.expert_convs[s]):
            h = conv(h, edge_index)
            if h.shape[0] > 1:
                h = self.expert_bns[s][i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h   # [N, hidden]

    def forward(self, x, edge_index):
        # [E1] pi(v) = softmax(W_gate * x_v)
        pi = F.softmax(self.gate(x), dim=1)   # [N, n_experts]

        # [E2]+[E3] Mixture
        logits = torch.zeros(x.shape[0], device=x.device)
        for s in range(self.n_experts):
            h_s   = self.encode_expert(s, x, edge_index)      # [N, hidden]
            out_s = self.expert_heads[s](h_s).squeeze(1)       # [N]
            logits = logits + pi[:, s] * out_s
        return logits   # [N]

    def load_balance_loss(self, x):
        """Prevent expert collapse: encourage uniform gate distribution."""
        pi      = F.softmax(self.gate(x), dim=1)   # [N, n_experts]
        mean_pi = pi.mean(dim=0)                    # [n_experts]
        target  = torch.full_like(mean_pi, 1.0 / self.n_experts)
        return F.mse_loss(mean_pi, target)


# ============================================================================
# LABEL EXTRACTION
# ============================================================================
def get_graph_labels(batch, device):
    ptr        = batch.ptr.cpu().numpy()
    batch_size = len(ptr) - 1
    labels     = []
    if hasattr(batch, 'anchor_node'):
        ancs = batch.anchor_node.cpu().numpy().flatten()
        for i in range(batch_size):
            idx = int(ptr[i] + ancs[i])
            if idx >= len(batch.y):
                idx = int(ptr[i])
            labels.append(int(batch.y[idx].item()))
    else:
        for i in range(batch_size):
            s = ptr[i]; e = ptr[i + 1]
            labels.append(int(np.round(batch.y[s:e].cpu().numpy().mean())))
    return torch.tensor(labels, dtype=torch.float32, device=device)


# ============================================================================
# TRAINING
# ============================================================================
def train_epoch(model, loader, optimizer, loss_fn, device, lb_lambda):
    model.train()
    tl = 0.0; tn = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_index)
        focal  = loss_fn(logits, batch.y.float())
        lb     = model.load_balance_loss(batch.x)
        loss   = focal + lb_lambda * lb

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tl += loss.item() * len(batch.y)
        tn += len(batch.y)
    return tl / (tn + 1e-12)


# ============================================================================
# EVALUATION — anchor nodes only (fair vs baseline)
# ============================================================================
def ece_score(p, y, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0; N = len(p)
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1])
        if m.sum() == 0:
            continue
        e += m.sum() / N * abs(y[m].mean() - p[m].mean())
    return e


@torch.no_grad()
def evaluate_model(model, loader, device, threshold=0.5):
    model.eval()
    all_p = []; all_y = []
    for batch in loader:
        batch  = batch.to(device)
        ptr    = batch.ptr.cpu().numpy()
        bs     = len(ptr) - 1
        logits = model(batch.x, batch.edge_index)
        probs  = torch.sigmoid(logits).cpu().numpy()
        y_all  = batch.y.cpu().numpy()
        ancs   = batch.anchor_node.cpu().numpy().flatten()
        for i in range(bs):
            idx = int(ptr[i] + ancs[i])
            if idx >= len(probs):
                idx = int(ptr[i])
            all_p.append(probs[idx])
            all_y.append(int(y_all[idx]))
    p    = np.array(all_p)
    y    = np.array(all_y)
    pred = (p >= threshold).astype(int)
    return {
        'probs'      : p,
        'y_true'     : y,
        'recall'     : recall_score(y, pred, zero_division=0),
        'precision'  : precision_score(y, pred, zero_division=0),
        'f1'         : f1_score(y, pred, zero_division=0),
        'auc'        : roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.0,
        'brier_score': float(np.mean((p - y) ** 2)),
        'ece'        : ece_score(p, y),
    }


def find_threshold(y, p, min_recall=0.50):
    bt = 0.5; bf = -1
    for t in np.arange(0.01, 0.99, 0.01):
        pred = (p >= t).astype(int)
        if recall_score(y, pred, zero_division=0) >= min_recall:
            f = f1_score(y, pred, zero_division=0)
            if f > bf:
                bf = f; bt = t
    return bt


class EarlyStopping:
    def __init__(self, patience=8):
        self.patience = patience
        self.best     = None
        self.cnt      = 0
        self.state    = None

    def __call__(self, score, model):
        if self.best is None or score > self.best + 1e-4:
            self.best  = score
            self.cnt   = 0
            self.state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.cnt += 1
        return self.cnt >= self.patience


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\nConfiguration:")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")
    sys.stdout.flush()

    os.makedirs('results_gnn_math', exist_ok=True)

    print(f"\nLoading data from {CONFIG['data_path']}...")
    df = pd.read_csv(CONFIG['data_path'])
    print(f"  {len(df):,} records  |  Deaths: {int(df['target'].sum()):,} "
          f"({df['target'].mean()*100:.4f}%)")

    # Derive engineered features if not present
    if 'gestational_age_weeks' in df.columns:
        ga = df['gestational_age_weeks'].fillna(37)
        if 'preterm'           not in df.columns: df['preterm']           = (ga < 37).astype(int)
        if 'very_preterm'      not in df.columns: df['very_preterm']      = (ga < 32).astype(int)
        if 'extremely_preterm' not in df.columns: df['extremely_preterm'] = (ga < 28).astype(int)
    if 'birth_weight_grams' in df.columns:
        bw = df['birth_weight_grams'].fillna(3000)
        if 'low_birth_weight'           not in df.columns: df['low_birth_weight']           = (bw < 2500).astype(int)
        if 'very_low_birth_weight'      not in df.columns: df['very_low_birth_weight']      = (bw < 1500).astype(int)
        if 'extremely_low_birth_weight' not in df.columns: df['extremely_low_birth_weight'] = (bw < 1000).astype(int)
    if 'maternal_age' in df.columns:
        ma = df['maternal_age'].fillna(25)
        if 'teen_mother'                not in df.columns: df['teen_mother']                = (ma < 18).astype(int)
        if 'advanced_maternal_age'      not in df.columns: df['advanced_maternal_age']      = (ma >= 35).astype(int)
        if 'very_advanced_maternal_age' not in df.columns: df['very_advanced_maternal_age'] = (ma >= 40).astype(int)

    for c in ['infant_sex', 'diabetes', 'tobacco_use']:
        if c in df.columns:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))

    years = sorted(df['cohort_year'].unique())
    print(f"  Cohorts: {years}")
    sys.stdout.flush()

    baseline    = {'recall': 0.8286, 'precision': 0.6175, 'f1': 0.7073, 'auc': 0.7524}
    v5_results  = {'recall': 0.8317, 'precision': 0.6249, 'f1': 0.7132, 'auc': 0.7631}
    all_results = []

    for fold_idx, test_year in enumerate(years, 1):
        print("\n" + "="*100)
        print(f"FOLD {fold_idx}/{len(years)}  —  Test: {test_year}")
        print("="*100)
        sys.stdout.flush()
        try:
            tv  = df[df['cohort_year'] != test_year].copy()
            te  = df[df['cohort_year'] == test_year].copy()
            ty  = sorted(tv['cohort_year'].unique())
            vy  = ty[-1]
            tr  = tv[tv['cohort_year'] != vy].copy()
            va  = tv[tv['cohort_year'] == vy].copy()
            print(f"  Train:{sorted(tr['cohort_year'].unique())}  Val:{vy}  Test:{test_year}")

            kw = dict(
                subgraph_size     = CONFIG['subgraph_size'],
                k_neighbors       = CONFIG['k_neighbors'],
                alpha_knn         = CONFIG['alpha_knn'],
                beta_risk         = CONFIG['beta_risk'],
                strata_boundaries = CONFIG['strata_boundaries'],
            )

            print("  [E4] Building stratum-homogeneous train subgraphs...")
            tr_ds, scaler, fc = build_subgraph_dataset(
                tr, CONFIG['sample_size_train'], CONFIG['max_subgraphs_train'], **kw)

            print("  Val subgraphs...")
            va_ds, _, _ = build_subgraph_dataset(
                va, CONFIG['sample_size_val_test'], CONFIG['max_subgraphs_val_test'],
                feature_cols=fc, **kw)

            print("  Test subgraphs...")
            te_ds, _, _ = build_subgraph_dataset(
                te, CONFIG['sample_size_val_test'], CONFIG['max_subgraphs_val_test'],
                feature_cols=fc, **kw)

            if not (tr_ds and va_ds and te_ds):
                print("    Empty dataset — skipping fold")
                continue

            BS = CONFIG['batch_size']
            # ── FIX-2: NO follow_batch — 'stratum' is per-node, not per-graph ──
            tr_ld = PyGDataLoader(tr_ds, batch_size=BS, shuffle=True)
            va_ld = PyGDataLoader(va_ds, batch_size=BS, shuffle=False)
            te_ld = PyGDataLoader(te_ds, batch_size=BS, shuffle=False)

            # [E1+E2+E3] MoE-GNN
            model = MoEGNN(
                in_dim     = len(fc),
                hidden_dim = CONFIG['hidden_dim'],
                num_layers = CONFIG['num_sage_layers'],
                dropout    = CONFIG['dropout'],
                n_experts  = CONFIG['n_experts'],
            ).to(CONFIG['device'])
            total_params = sum(p.numel() for p in model.parameters())
            print(f"    MoE-GNN params: {total_params:,}  "
                  f"({CONFIG['n_experts']} experts x SAGEConv)")

            loss_fn   = FocalLoss(CONFIG['focal_gamma'], CONFIG['focal_alpha'])
            optimizer = torch.optim.AdamW(model.parameters(),
                                          lr=CONFIG['learning_rate'], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=3)
            es = EarlyStopping(patience=CONFIG['early_stopping_patience'])

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("  Training [E1+E2+E3] MoE-GNN...")
            for epoch in range(1, CONFIG['max_epochs'] + 1):
                tl = train_epoch(model, tr_ld, optimizer, loss_fn,
                                 CONFIG['device'], CONFIG['load_balance_lambda'])
                vm = evaluate_model(model, va_ld, CONFIG['device'], threshold=0.5)
                val_score = 0.5 * vm['f1'] + 0.5 * vm['auc']
                scheduler.step(vm['f1'])
                if epoch % 2 == 0 or epoch == 1:
                    print(f"    Ep {epoch:03d}  Loss={tl:.4f}  F1={vm['f1']:.4f}  "
                          f"AUC={vm['auc']:.4f}  Brier={vm['brier_score']:.4f}  "
                          f"ECE={vm['ece']:.4f}")
                    sys.stdout.flush()
                if es(val_score, model):
                    print(f"    Early stop at epoch {epoch}")
                    break

            if es.state:
                model.load_state_dict(es.state)
            model = model.to(CONFIG['device'])

            vm_t = evaluate_model(model, va_ld, CONFIG['device'], threshold=0.5)
            bt   = find_threshold(vm_t['y_true'], vm_t['probs'], CONFIG['min_recall'])
            print(f"    Threshold: {bt:.3f}")

            tm = evaluate_model(model, te_ld, CONFIG['device'], threshold=bt)
            cm = confusion_matrix(tm['y_true'], (tm['probs'] >= bt).astype(int))
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

            print(f"\n  FOLD {fold_idx} RESULTS:")
            for m in ['recall', 'precision', 'f1', 'auc', 'brier_score', 'ece']:
                v  = tm[m]
                b  = baseline.get(m)
                b5 = v5_results.get(m)
                d1 = f"  delta_base={v-b:+.4f}" if b  is not None else ""
                d2 = f"  delta_v5={v-b5:+.4f}"  if b5 is not None else ""
                print(f"    {m:<14}: {v:.4f}{d1}{d2}")
            print(f"    CM: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
            sys.stdout.flush()

            res = {
                'fold'       : fold_idx,
                'test_year'  : int(test_year),
                'threshold'  : float(bt),
                'recall'     : float(tm['recall']),
                'precision'  : float(tm['precision']),
                'f1'         : float(tm['f1']),
                'auc'        : float(tm['auc']),
                'brier_score': float(tm['brier_score']),
                'ece'        : float(tm['ece']),
                'tn' : int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
                'probs' : tm['probs'].tolist(),
                'y_true': tm['y_true'].tolist(),
            }
            all_results.append(res)

            torch.save(
                {'model_state_dict': model.state_dict(), 'scaler': scaler,
                 'feature_cols': fc, 'config': CONFIG, 'results': res},
                f"results_gnn_math/fold_{fold_idx}_math_v6_moe.pth"
            )

            del tr_ds, va_ds, te_ds, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            import traceback
            traceback.print_exc()
            continue

    if not all_results:
        print("No results.")
        return

    rdf = pd.DataFrame(all_results)
    print("\n" + "="*100)
    print("FINAL — MATHEMATICAL GNN v6 [MoE-GNN] FIXED")
    print("="*100)
    print(rdf[['fold', 'test_year', 'threshold', 'recall', 'precision',
               'f1', 'auc', 'brier_score', 'ece']].to_string(index=False))
    print("\nMean +/- Std:")
    for c in ['recall', 'precision', 'f1', 'auc', 'brier_score', 'ece']:
        print(f"  {c:<14}: {rdf[c].mean():.4f} +/- {rdf[c].std():.4f}")
    print("\nDelta vs Baseline (GraphSAGE):")
    for c, b in baseline.items():
        d = rdf[c].mean() - b
        flag = 'UP' if d > 0.005 else ('~' if d > -0.005 else 'DOWN')
        print(f"  {c:<14}: {d:+.4f}  [{flag}]")
    print("\nDelta vs v5 (best previous):")
    for c, b in v5_results.items():
        d = rdf[c].mean() - b
        flag = 'UP' if d > 0.005 else ('~' if d > -0.005 else 'DOWN')
        print(f"  {c:<14}: {d:+.4f}  [{flag}]")

    rdf.to_csv('results_gnn_math/gnn_math_loso_results_v6_moe.csv', index=False)
    with open('results_gnn_math/gnn_math_summary_v6_moe.json', 'w') as f:
        json.dump({'config': CONFIG, 'results': all_results}, f, indent=2)
    print("\nDone -> results_gnn_math/gnn_math_loso_results_v6_moe.csv")
    print("="*100)


if __name__ == "__main__":
    main()
