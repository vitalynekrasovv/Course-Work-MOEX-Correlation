import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import numpy as np
from typing import Optional

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=200, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class TemporalEncoder(nn.Module):

    def __init__(self, f_node, d_model=64, n_heads=4, n_layers=2, d_ff=256, dropout=0.1, max_len=200):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(f_node, d_model), nn.LayerNorm(d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len + 1, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, norm=nn.LayerNorm(d_model))

    def forward(self, x):
        N = x.size(0)
        x = self.input_proj(x)
        cls = self.cls_token.expand(N, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return x[:, 0, :]

class EdgeAwareGATLayer(nn.Module):

    def __init__(self, d_in, d_out, f_edge=4, n_heads=4, dropout=0.1):
        super().__init__()
        assert d_out % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_out // n_heads
        self.dropout = dropout
        self.W_v = nn.Linear(d_in, d_out, bias=False)
        self.W_e = nn.Linear(f_edge, n_heads * self.d_head, bias=False)
        self.attn_vec = nn.Parameter(torch.randn(n_heads, 3 * self.d_head) * 0.02)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.layer_norm = nn.LayerNorm(d_out)
        self.res_proj = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()

    def forward(self, h, edge_feat):
        N = h.size(0)
        Wh = self.W_v(h).view(N, self.n_heads, self.d_head)
        We = self.W_e(edge_feat).view(N, N, self.n_heads, self.d_head)
        h_i = Wh.unsqueeze(1).expand(N, N, self.n_heads, self.d_head)
        h_j = Wh.unsqueeze(0).expand(N, N, self.n_heads, self.d_head)
        concat = torch.cat([h_i, h_j, We], dim=-1)
        e = (concat * self.attn_vec.unsqueeze(0).unsqueeze(0)).sum(-1)
        e = self.leaky_relu(e)
        mask = torch.eye(N, dtype=torch.bool, device=h.device)
        e = e.masked_fill(mask.unsqueeze(-1), float('-inf'))
        alpha = F.softmax(e, dim=1)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = (alpha.unsqueeze(-1) * h_j).sum(dim=1)
        out = out.reshape(N, self.n_heads * self.d_head)
        return self.layer_norm(out + self.res_proj(h))

class EdgeAwareGAT(nn.Module):

    def __init__(self, d_in, d_out, f_edge=4, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(n_layers):
            layers.append(EdgeAwareGATLayer(d_in if i == 0 else d_out, d_out, f_edge, n_heads, dropout))
        self.layers = nn.ModuleList(layers)

    def forward(self, h, edge_feat):
        for layer in self.layers:
            h = F.elu(layer(h, edge_feat))
        return h

class CorrelationHead(nn.Module):

    def __init__(self, d_emb, d_hidden=64, dropout=0.1, n_relations=3):
        super().__init__()
        self.n_relations = n_relations
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d_emb * 3, d_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_hidden // 2), nn.GELU(), nn.Linear(d_hidden // 2, 1)) for _ in range(n_relations)])

    def forward(self, emb, relation_labels=None):
        N = emb.size(0)
        e_i = emb.unsqueeze(1).expand(N, N, -1)
        e_j = emb.unsqueeze(0).expand(N, N, -1)
        e_ij = e_i * e_j
        pair = torch.cat([e_i, e_j, e_ij], dim=-1)
        if relation_labels is None:
            relation_labels = torch.ones(N, N, dtype=torch.long, device=emb.device)
        else:
            relation_labels = relation_labels.to(device=emb.device, dtype=torch.long)
            relation_labels = torch.clamp(relation_labels, 0, self.n_relations - 1)
        expert_outs = torch.stack([expert(pair).squeeze(-1) for expert in self.experts], dim=-1)
        out = torch.gather(expert_outs, dim=-1, index=relation_labels.unsqueeze(-1)).squeeze(-1)
        out = (out + out.t()) / 2.0
        out = out * (1 - torch.eye(N, device=emb.device))
        return out

def relation_labels_from_edge_features(edge_feat):
    N = edge_feat.size(0)
    device = edge_feat.device
    labels = torch.ones(N, N, dtype=torch.long, device=device)
    if edge_feat.size(-1) < 2 or N < 3:
        return labels
    mask = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
    corr = torch.tanh(edge_feat[..., 1])
    vals = corr[mask]
    if vals.numel() < 3:
        return labels
    q1 = torch.quantile(vals, 1.0 / 3.0)
    q2 = torch.quantile(vals, 2.0 / 3.0)
    labels = torch.where(corr <= q1, torch.zeros_like(labels), labels)
    labels = torch.where(corr >= q2, torch.full_like(labels, 2), labels)
    labels = torch.maximum(labels, labels.t())
    labels.fill_diagonal_(1)
    return labels

class THGNNMfaz(nn.Module):
    F_NODE = 8
    CLUSTER_EMB_DIM = 8
    NUM_CLUSTERS = 20

    def __init__(self, f_node=8, f_edge=2, d_model=64, n_heads_tf=4, n_layers_tf=2, d_ff=256, d_gat=64, n_heads_gat=4, n_layers_gat=2, d_head=64, dropout=0.1, lookback=30, num_clusters=10, cluster_emb_dim=8):
        super().__init__()
        self.cluster_emb_dim = cluster_emb_dim
        self.cluster_emb = nn.Embedding(num_clusters + 1, cluster_emb_dim)
        nn.init.normal_(self.cluster_emb.weight, std=0.1)
        f_edge_total = f_edge + cluster_emb_dim
        self.temporal_encoder = TemporalEncoder(f_node=f_node, d_model=d_model, n_heads=n_heads_tf, n_layers=n_layers_tf, d_ff=d_ff, dropout=dropout, max_len=lookback + 1)
        self.gat = EdgeAwareGAT(d_in=d_model, d_out=d_gat, f_edge=f_edge_total, n_heads=n_heads_gat, n_layers=n_layers_gat, dropout=dropout)
        self.head = CorrelationHead(d_emb=d_gat, d_hidden=d_head, dropout=dropout)

    def forward(self, node_feat, edge_feat, z_star_bl, C_market, cluster_ids=None):
        N = node_feat.size(0)
        if cluster_ids is None:
            cluster_ids = torch.zeros(N, dtype=torch.long, device=node_feat.device)
        else:
            max_id = self.cluster_emb.num_embeddings - 1
            cluster_ids = cluster_ids.to(device=node_feat.device, dtype=torch.long)
            cluster_ids = torch.clamp(cluster_ids, 0, max_id)
        emb = self.cluster_emb(cluster_ids)
        emb_i = emb.unsqueeze(1).expand(N, N, -1)
        emb_j = emb.unsqueeze(0).expand(N, N, -1)
        cluster_edge = emb_i * emb_j
        edge_feat_full = torch.cat([edge_feat, cluster_edge], dim=-1)
        node_emb = self.temporal_encoder(node_feat)
        node_emb = self.gat(node_emb, edge_feat_full)
        relation_labels = relation_labels_from_edge_features(edge_feat)
        delta_z_star = self.head(node_emb, relation_labels)
        z_star_pred = z_star_bl + delta_z_star
        C_idio_pred = torch.tanh(z_star_pred)
        N = C_idio_pred.size(0)
        eye = torch.eye(N, device=C_idio_pred.device)
        C_idio_pred = C_idio_pred * (1 - eye)
        C_pred = C_idio_pred + C_market
        C_pred = torch.clamp(C_pred, -0.995, 0.995)
        C_pred = (C_pred + C_pred.t()) / 2.0
        C_pred = C_pred * (1 - eye) + eye
        return {'delta_z_star': delta_z_star, 'z_star_pred': z_star_pred, 'C_idio_pred': C_idio_pred, 'C_pred': C_pred, 'node_emb': node_emb, 'relation_labels': relation_labels}

    def predict_numpy(self, node_feat, edge_feat, z_star_bl, C_market, device='cpu'):
        self.eval()
        with torch.no_grad():
            nf = torch.tensor(node_feat, dtype=torch.float32, device=device)
            ef = torch.tensor(edge_feat, dtype=torch.float32, device=device)
            zb = torch.tensor(z_star_bl, dtype=torch.float32, device=device)
            cm = torch.tensor(C_market, dtype=torch.float32, device=device)
            return self.forward(nf, ef, zb, cm)['C_pred'].cpu().numpy()

    def count_params(self):

        def n(m):
            return sum((p.numel() for p in m.parameters() if p.requires_grad))
        return {'temporal_encoder': n(self.temporal_encoder), 'gat': n(self.gat), 'head': n(self.head), 'total': n(self)}

def mfaz_mse_loss(delta_z_star_pred, delta_z_star_true, target_clip=2.5, huber_beta=1.0):
    N = delta_z_star_pred.size(0)
    mask = torch.triu(torch.ones(N, N, device=delta_z_star_pred.device), diagonal=1).bool()
    pred = delta_z_star_pred[mask]
    true = delta_z_star_true[mask]
    if target_clip and target_clip > 0:
        true = torch.clamp(true, -target_clip, target_clip)
    if huber_beta and huber_beta > 0:
        return F.smooth_l1_loss(pred, true, beta=huber_beta)
    return F.mse_loss(pred, true)

def mfaz_sign_penalty(delta_z_star_pred, delta_z_star_true, weight=0.1):
    N = delta_z_star_pred.size(0)
    mask = torch.triu(torch.ones(N, N, device=delta_z_star_pred.device), diagonal=1).bool()
    pred = delta_z_star_pred[mask]
    true = delta_z_star_true[mask]
    penalty = torch.clamp(1.0 - true.sign() * (pred / (pred.abs() + 1e-06)), min=0).mean()
    return weight * penalty

def mfaz_correlation_loss(C_pred, C_true, weight=0.05):
    N = C_pred.size(0)
    mask = torch.triu(torch.ones(N, N, device=C_pred.device), diagonal=1).bool()
    return weight * F.mse_loss(C_pred[mask], C_true[mask])

def _soft_histogram(values, centers, sigma):
    weights = torch.exp(-0.5 * ((values.unsqueeze(-1) - centers) / sigma).pow(2))
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-08)
    hist = weights.mean(dim=0)
    return hist / hist.sum().clamp(min=1e-08)

def mfaz_histogram_loss(C_pred, C_true, relation_labels=None, weight=0.25, n_bins_global=15, n_bins_relation=6, scale=7.0):
    if weight <= 0:
        return C_pred.new_tensor(0.0)
    N = C_pred.size(0)
    mask = torch.triu(torch.ones(N, N, device=C_pred.device, dtype=torch.bool), diagonal=1)

    def one_hist_loss(pred_vals, true_vals, n_bins):
        if pred_vals.numel() < max(3, n_bins // 2):
            return C_pred.new_tensor(0.0)
        lo = torch.minimum(pred_vals.detach().min(), true_vals.detach().min())
        hi = torch.maximum(pred_vals.detach().max(), true_vals.detach().max())
        width = (hi - lo).clamp(min=0.1)
        center = (hi + lo) / 2.0
        lo = center - width / 2.0
        hi = center + width / 2.0
        grid = torch.linspace(0.0, 1.0, n_bins, device=C_pred.device)
        centers = lo + grid * (hi - lo)
        sigma = (width / max(n_bins - 1, 1)).clamp(min=0.001)
        h_pred = _soft_histogram(pred_vals, centers, sigma)
        h_true = _soft_histogram(true_vals.detach(), centers, sigma)
        return F.mse_loss(h_pred, h_true)
    losses = [one_hist_loss(C_pred[mask], C_true[mask], n_bins_global)]
    if relation_labels is not None:
        rel = relation_labels.to(device=C_pred.device, dtype=torch.long)
        for rel_id in range(3):
            rel_mask = mask & (rel == rel_id)
            if rel_mask.any():
                losses.append(one_hist_loss(C_pred[rel_mask], C_true[rel_mask], n_bins_relation))
    return weight * scale * torch.stack(losses).mean()

def total_mfaz_loss(out, delta_z_star_true, C_true, sign_weight=0.1, corr_weight=0.05, hist_weight=0.25, target_clip=2.5, huber_beta=1.0):
    l_mse = mfaz_mse_loss(out['delta_z_star'], delta_z_star_true, target_clip=target_clip, huber_beta=huber_beta)
    l_sign = mfaz_sign_penalty(out['delta_z_star'], delta_z_star_true, sign_weight)
    l_corr = mfaz_correlation_loss(out['C_pred'], C_true, corr_weight)
    l_hist = mfaz_histogram_loss(out['C_pred'], C_true, relation_labels=out.get('relation_labels'), weight=hist_weight)
    return l_mse + l_sign + l_corr + l_hist
