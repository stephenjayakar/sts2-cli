#!/usr/bin/env python3
"""Train a Set-Transformer Counterfactual Macro Q-Network (`SetTransformerMacroQNet`).

Trains on CRN-paired counterfactual macro decision groups produced by
`collect_counterfactual_macro.py` (default `data/counterfactual_macro_r7.npz`),
optionally pretrained or jointly co-trained with observational real macro datasets
(`data/real_macro_v2_r6a.npz`, `data/real_macro_v2_r6b.npz`).

Architecture (`SetTransformerMacroQNet`):
  - Per-card token embeddings: `card_id` + `upgraded` + `enchantment` + `copy_index`
    (+ optional projected 384-dim BGE card embedding) + `token_type=CARD`
  - Relic tokens: `relic_id` + `token_type=RELIC`
  - Potion tokens: `potion_id` + `copy_index` + `token_type=POTION`
  - `[CLS]` context token: MLP projection of `(act, floor, hp, max_hp, gold, max_potions,
    orb_slots, boss_id, deck_len, upg_frac, ench_frac, strikes, defends, curse_count,
    scaling_cnt, frost_cnt, num_relics, num_potions, decision_kind)` + learnable CLS
  - 2-layer Pre-LN Transformer Encoder (`d_model=192, nhead=4, ff=384, dropout=0.15`)
  - Dual pooled `[CLS || masked_mean]` -> 3 heads `[p_win, p_beat_boss, p_reach_a3]`

Causal Counterfactual Losses (on same-state sibling groups `group_id`):
  1. Pairwise Bradley-Terry ranking loss weighted by `|cf_win_rate_i - cf_win_rate_j|`
     + group Soft-Q KL ranking loss (ZERO observational confounding!)
  2. Paired Huber Delta-Q loss on `(p_win_i - p_win_j)` vs `(cf_win_rate_i - cf_win_rate_j)`
  3. Calibrated BCE anchor loss on `[cf_win_rate, cf_beat_boss_rate, cf_reach_a3_rate]`

Exports `CounterfactualMacroQScorer` with the EXACT SAME `.load()`, `.score_states(states)`,
and `.score_states_full(states)` interface as `RealMacroValueScorer`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
import os
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SOLVER_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.dirname(SOLVER_DIR)
REPO_ROOT = os.path.dirname(PYTHON_DIR)
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from solver.train_real_macro_value_v2 import (
    BGE_DIM,
    BOSS_TO_IDX,
    BOSS_VOCAB,
    DEFAULT_EMBEDDINGS_PATH,
    _CURSE_CARDS,
    _DEFEND_CARDS,
    _FROST_CARDS,
    _SCALING_CARDS,
    _STRIKE_CARDS,
    canonicalize_boss,
    compute_roc_auc,
    load_card_bge_lookup,
    load_macro_npz,
    normalize_card_entry,
    normalize_item_key,
)

DEFAULT_CF_DATA_PATH = os.path.join(REPO_ROOT, "data", "counterfactual_macro_r7.npz")
DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "models", "counterfactual_macro_q.pt")

CF_DECISION_VOCAB: tuple[str, ...] = (
    "card_reward",
    "shop",
    "rest_site",
    "event_choice",
    "card_select",
    "neow",
)
CF_DECISION_TO_IDX: dict[str, int] = {d: i for i, d in enumerate(CF_DECISION_VOCAB)}

# 15 core scalars + 3 act_onehot + 1 floor + 13 boss_onehot + 6 decision_onehot = 38
CTX_SCALAR_DIM = 15 + 3 + 1 + len(BOSS_VOCAB) + len(CF_DECISION_VOCAB)

# Token types: 0 = CLS, 1 = CARD, 2 = RELIC, 3 = POTION
TOK_CLS = 0
TOK_CARD = 1
TOK_RELIC = 2
TOK_POTION = 3
MAX_COPY_IDX = 7  # clamp copy index to 0..7
MAX_CARDS_TOKENS = 64
MAX_RELIC_TOKENS = 24
MAX_POTION_TOKENS = 6


# ---------------------------------------------------------------------------
# Counterfactual `.npz` Loader
# ---------------------------------------------------------------------------


def load_counterfactual_npz(paths: Sequence[str]) -> list[dict[str, Any]]:
    """Load one or more counterfactual CSR `.npz` files into record dicts with globally unique `group_id`."""
    records: list[dict[str, Any]] = []
    next_gid_offset = 0

    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Counterfactual dataset not found: {path}")
        with np.load(path, allow_pickle=False) as d:
            n = int(len(d["hp"]))
            if n == 0:
                continue
            card_names = d["card_names"].tolist()
            ench_names = d["ench_names"].tolist()
            relic_names = d["relic_names"].tolist()
            potion_names = d["potion_names"].tolist()
            boss_names = d["boss_names"].tolist()
            dec_kinds = d["decision_kinds"].tolist()
            unique_seeds = d["unique_seeds"].tolist()

            d_off = d["deck_offsets"]
            r_off = d["relic_offsets"]
            p_off = d["potion_offsets"]
            dc = d["deck_card_ids"]
            du = d["deck_upgraded"]
            de = d["deck_ench_ids"]
            ri = d["relic_ids"]
            pi = d["potion_ids"]

            has_cf = "group_id" in d and "cf_win_rate" in d
            max_local_gid = -1

            for i in range(n):
                deck_cards = [
                    (str(card_names[int(dc[j])]), int(du[j]), str(ench_names[int(de[j])]))
                    for j in range(int(d_off[i]), int(d_off[i + 1]))
                ]
                relics = [str(relic_names[int(ri[j])]) for j in range(int(r_off[i]), int(r_off[i + 1]))]
                potions = [str(potion_names[int(pi[j])]) for j in range(int(p_off[i]), int(p_off[i + 1]))]

                act = int(d["act"][i])
                if has_cf:
                    local_gid = int(d["group_id"][i])
                    if local_gid > max_local_gid:
                        max_local_gid = local_gid
                    gid = next_gid_offset + local_gid
                    cf_win = float(d["cf_win_rate"][i])
                    cf_boss = float(d["cf_beat_boss_rate"][i])
                    cf_a3 = float(d["cf_reach_a3_rate"][i])
                    cf_fl = float(d["cf_avg_floor"][i]) if "cf_avg_floor" in d else float(
                        ((int(d["final_act"][i]) - 1) * 8 + int(d["final_floor"][i]))
                    )
                    n_roll = int(d["n_rollouts"][i]) if "n_rollouts" in d else 1
                else:
                    gid = -1
                    cf_win = float(d["run_won"][i])
                    if act == 1:
                        cf_boss = float(d["beat_act1"][i])
                    elif act == 2:
                        cf_boss = float(d["beat_act2"][i])
                    else:
                        cf_boss = float(d["beat_act3"][i])
                    cf_a3 = 1.0 if int(d["final_act"][i]) >= 3 else 0.0
                    cf_fl = float((int(d["final_act"][i]) - 1) * 8 + int(d["final_floor"][i]))
                    n_roll = 1

                records.append(
                    {
                        "seed": str(unique_seeds[int(d["seed_idx"][i])]),
                        "deck_cards": deck_cards,
                        "relics": relics,
                        "potions": potions,
                        "max_potions": int(d["max_potions"][i]),
                        "orb_slots": int(d["orb_slots"][i]) if "orb_slots" in d else 3,
                        "hp": int(d["hp"][i]),
                        "max_hp": int(d["max_hp"][i]),
                        "gold": int(d["gold"][i]),
                        "act": act,
                        "floor": int(d["floor"][i]),
                        "boss_name": str(boss_names[int(d["boss_idx"][i])]),
                        "decision_kind": str(dec_kinds[int(d["decision_idx"][i])]),
                        "group_id": gid,
                        "n_rollouts": n_roll,
                        "cf_win_rate": cf_win,
                        "cf_beat_boss_rate": cf_boss,
                        "cf_reach_a3_rate": cf_a3,
                        "cf_avg_floor": cf_fl,
                    }
                )
            if max_local_gid >= 0:
                next_gid_offset += max_local_gid + 1

    return records


# ---------------------------------------------------------------------------
# Tokenized Vocabulary & Batch Encoder for SetTransformerMacroQNet
# ---------------------------------------------------------------------------


class SetMacroVocab:
    """Token vocabulary & fast batch encoder for `SetTransformerMacroQNet`.

    Index 0 is reserved for PAD/UNK on `card`, `ench`, `relic`, and `potion` tables.
    """

    def __init__(
        self,
        card_vocab: list[str],
        ench_vocab: list[str],
        relic_vocab: list[str],
        potion_vocab: list[str],
        title_to_bge_row: dict[str, int] | None = None,
        bge_matrix: np.ndarray | None = None,
    ) -> None:
        self.card_vocab = list(card_vocab)
        self.ench_vocab = list(ench_vocab)
        self.relic_vocab = list(relic_vocab)
        self.potion_vocab = list(potion_vocab)

        # 1-based IDs; 0 = PAD/UNK
        self.card_to_id: dict[str, int] = {k: i + 1 for i, k in enumerate(self.card_vocab)}
        self.ench_to_id: dict[str, int] = {k: i + 1 for i, k in enumerate(self.ench_vocab)}
        self.relic_to_id: dict[str, int] = {k: i + 1 for i, k in enumerate(self.relic_vocab)}
        self.potion_to_id: dict[str, int] = {k: i + 1 for i, k in enumerate(self.potion_vocab)}

        self.num_cards = len(self.card_vocab)
        self.num_enchs = len(self.ench_vocab)
        self.num_relics = len(self.relic_vocab)
        self.num_potions = len(self.potion_vocab)

        self.title_to_bge_row = dict(title_to_bge_row or {})
        if bge_matrix is not None and bge_matrix.size > 0:
            self.bge_matrix = bge_matrix.astype(np.float32, copy=False)
            self.bge_dim = int(self.bge_matrix.shape[1])
        else:
            self.bge_matrix = np.zeros((1, BGE_DIM), dtype=np.float32)
            self.bge_dim = BGE_DIM

        # Precompute (num_cards + 1, bge_dim) lookup aligned with card_id!
        self.card_bge_table = np.zeros((self.num_cards + 1, self.bge_dim), dtype=np.float32)
        for cname, cid in self.card_to_id.items():
            row = self.title_to_bge_row.get(cname, 0)
            if 0 < row < self.bge_matrix.shape[0]:
                self.card_bge_table[cid] = self.bge_matrix[row]

    def encode_states_to_tokens(self, states: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Encode a batch of state dicts into padded token arrays for `SetTransformerMacroQNet`."""
        n = len(states)
        ctx_scalars = np.zeros((n, CTX_SCALAR_DIM), dtype=np.float32)

        # First pass: collect per-state token tuples to determine compact batch max_len
        per_state_tokens: list[list[tuple[int, int, int, int, int]]] = []
        # tuple = (tok_type, entity_id, upgraded, ench_id, copy_idx)
        max_non_cls = 1

        for i, state in enumerate(states):
            raw_deck = state.get("deck_cards")
            if raw_deck is None:
                raw_deck = state.get("deck") or []

            deck_sz = len(raw_deck)
            n_upg = 0
            n_ench = 0
            n_strikes = 0
            n_defends = 0
            n_curses = 0
            n_scaling = 0
            n_frost = 0

            card_copy_counter: dict[tuple[str, int, str], int] = {}
            toks: list[tuple[int, int, int, int, int]] = []

            for item in raw_deck:
                base, upg, ench = normalize_card_entry(item)
                if upg:
                    n_upg += 1
                if ench:
                    n_ench += 1
                if base in _STRIKE_CARDS:
                    n_strikes += 1
                elif base in _DEFEND_CARDS:
                    n_defends += 1
                elif base in _CURSE_CARDS:
                    n_curses += 1
                if base in _SCALING_CARDS:
                    n_scaling += 1
                if base in _FROST_CARDS:
                    n_frost += 1

                if len(toks) < MAX_CARDS_TOKENS:
                    key = (base, upg, ench)
                    c_idx = card_copy_counter.get(key, 0)
                    card_copy_counter[key] = c_idx + 1
                    cid = self.card_to_id.get(base, 0)
                    eid = self.ench_to_id.get(ench, 0) if ench else 0
                    toks.append((TOK_CARD, cid, 1 if upg else 0, eid, min(MAX_COPY_IDX, c_idx)))

            raw_relics = state.get("relics") or []
            num_relics = 0
            relic_added = 0
            for r in raw_relics:
                rk = normalize_item_key(r)
                if not rk:
                    continue
                num_relics += 1
                if relic_added < MAX_RELIC_TOKENS:
                    rid = self.relic_to_id.get(rk, 0)
                    toks.append((TOK_RELIC, rid, 0, 0, 0))
                    relic_added += 1

            raw_potions = state.get("potions") or []
            num_potions = 0
            pot_counter: dict[str, int] = {}
            pot_added = 0
            for p in raw_potions:
                pk = normalize_item_key(p)
                if not pk:
                    continue
                num_potions += 1
                if pot_added < MAX_POTION_TOKENS:
                    p_cidx = pot_counter.get(pk, 0)
                    pot_counter[pk] = p_cidx + 1
                    pid = self.potion_to_id.get(pk, 0)
                    toks.append((TOK_POTION, pid, 0, 0, min(MAX_COPY_IDX, p_cidx)))
                    pot_added += 1

            per_state_tokens.append(toks)
            if len(toks) > max_non_cls:
                max_non_cls = len(toks)

            # Context scalars (38 floats)
            max_hp = max(1.0, float(state.get("max_hp") or 75.0))
            hp = float(state.get("hp") if state.get("hp") is not None else max_hp)
            gold = float(state.get("gold") or 0.0)
            orb_slots = float(state.get("orb_slots") or 3.0)
            pot_slots = float(state.get("max_potions") or state.get("potion_slots") or 2.0)
            act = int(state.get("act") or 1)
            floor = float(state.get("floor") or 0.0)
            boss_raw = state.get("boss_name") if state.get("boss_name") is not None else state.get("boss")
            dec_raw = str(state.get("decision_kind") or state.get("decision") or "")

            sc = ctx_scalars[i]
            sc[0] = float(np.clip(hp / max_hp, 0.0, 1.0))
            sc[1] = float(np.clip(max_hp / 100.0, 0.0, 2.5))
            sc[2] = float(np.clip(gold / 400.0, 0.0, 4.0))
            sc[3] = float(np.clip(deck_sz / 30.0, 0.0, 2.5))
            sc[4] = float(n_upg) / float(max(1, deck_sz))
            sc[5] = float(n_ench) / float(max(1, deck_sz))
            sc[6] = float(n_strikes) / 5.0
            sc[7] = float(n_defends) / 5.0
            sc[8] = float(n_curses) / 4.0
            sc[9] = float(n_scaling) / 6.0
            sc[10] = float(n_frost) / 6.0
            sc[11] = float(np.clip(orb_slots / 10.0, 0.0, 1.5))
            sc[12] = float(np.clip(pot_slots / 5.0, 0.0, 1.5))
            sc[13] = float(np.clip(num_potions / 5.0, 0.0, 1.5))
            sc[14] = float(np.clip(num_relics / 15.0, 0.0, 3.0))

            act_idx = min(2, max(0, act - 1))
            sc[15 + act_idx] = 1.0
            sc[18] = float(np.clip(floor / 8.0, 0.0, 3.0))

            bkey = canonicalize_boss(boss_raw)
            sc[19 + BOSS_TO_IDX.get(bkey, 0)] = 1.0

            didx = CF_DECISION_TO_IDX.get(dec_raw)
            if didx is not None:
                sc[19 + len(BOSS_VOCAB) + didx] = 1.0

        # Allocate padded token tensors (slot 0 is [CLS], slots 1..L are entity tokens)
        seq_len = 1 + max_non_cls
        tok_type = np.zeros((n, seq_len), dtype=np.int64)
        entity_id = np.zeros((n, seq_len), dtype=np.int64)
        upgraded = np.zeros((n, seq_len), dtype=np.int64)
        ench_id = np.zeros((n, seq_len), dtype=np.int64)
        copy_idx = np.zeros((n, seq_len), dtype=np.int64)
        pad_mask = np.ones((n, seq_len), dtype=np.bool_)  # True = padded/ignored

        for i, toks in enumerate(per_state_tokens):
            tok_type[i, 0] = TOK_CLS
            pad_mask[i, 0] = False
            for j, (tt, eid, upg, en_id, cidx) in enumerate(toks, start=1):
                tok_type[i, j] = tt
                entity_id[i, j] = eid
                upgraded[i, j] = upg
                ench_id[i, j] = en_id
                copy_idx[i, j] = cidx
                pad_mask[i, j] = False

        return {
            "ctx_scalars": ctx_scalars,
            "tok_type": tok_type,
            "entity_id": entity_id,
            "upgraded": upgraded,
            "ench_id": ench_id,
            "copy_idx": copy_idx,
            "pad_mask": pad_mask,
        }


# ---------------------------------------------------------------------------
# SetTransformerMacroQNet Architecture
# ---------------------------------------------------------------------------


class SetTransformerMacroQNet(nn.Module):
    """2-layer Pre-LN Set-Transformer Macro Q-Network (`[p_win, p_beat_boss, p_reach_a3]`)."""

    def __init__(
        self,
        num_cards: int,
        num_enchs: int,
        num_relics: int,
        num_potions: int,
        card_bge_table: np.ndarray | None = None,
        ctx_dim: int = CTX_SCALAR_DIM,
        d_model: int = 192,
        nhead: int = 4,
        dim_feedforward: int = 384,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_cards = int(num_cards)
        self.num_enchs = int(num_enchs)
        self.num_relics = int(num_relics)
        self.num_potions = int(num_potions)
        self.ctx_dim = int(ctx_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.dim_feedforward = int(dim_feedforward)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        # Token embeddings
        self.tok_type_emb = nn.Embedding(4, d_model)
        self.card_emb = nn.Embedding(self.num_cards + 1, d_model, padding_idx=0)
        self.upg_emb = nn.Embedding(2, d_model)
        self.ench_emb = nn.Embedding(self.num_enchs + 1, d_model, padding_idx=0)
        self.copy_emb = nn.Embedding(MAX_COPY_IDX + 1, d_model)
        self.relic_emb = nn.Embedding(self.num_relics + 1, d_model, padding_idx=0)
        self.potion_emb = nn.Embedding(self.num_potions + 1, d_model, padding_idx=0)

        # Optional frozen BGE card embedding table + learned projection -> d_model
        if card_bge_table is not None and card_bge_table.size > 0:
            bge_t = torch.from_numpy(np.asarray(card_bge_table, dtype=np.float32))
            self.register_buffer("card_bge_table", bge_t, persistent=True)
            self.bge_dim = int(bge_t.shape[1])
            self.card_bge_proj = nn.Sequential(
                nn.LayerNorm(self.bge_dim),
                nn.Linear(self.bge_dim, d_model),
            )
            self.use_bge = True
        else:
            self.register_buffer("card_bge_table", torch.zeros(1, 1, dtype=torch.float32), persistent=True)
            self.bge_dim = 0
            self.card_bge_proj = None
            self.use_bge = False

        # [CLS] context token encoder
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        self.ctx_proj = nn.Sequential(
            nn.Linear(self.ctx_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.in_norm = nn.LayerNorm(d_model)

        # 2-layer Pre-LN Transformer Encoder (norm_first=True)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Dual pooled ([CLS] || masked entity mean) -> 3 heads [p_win, p_beat_boss, p_reach_a3]
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def forward(
        self,
        ctx_scalars: torch.Tensor,
        tok_type: torch.Tensor,
        entity_id: torch.Tensor,
        upgraded: torch.Tensor,
        ench_id: torch.Tensor,
        copy_idx: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = tok_type.shape
        x = self.tok_type_emb(tok_type)

        # Masks per token type
        is_card = tok_type == TOK_CARD
        is_relic = tok_type == TOK_RELIC
        is_potion = tok_type == TOK_POTION

        card_ids = entity_id.clamp(0, self.num_cards) * is_card.long()
        relic_ids = entity_id.clamp(0, self.num_relics) * is_relic.long()
        potion_ids = entity_id.clamp(0, self.num_potions) * is_potion.long()

        # Add card embeddings (id + upgraded + enchantment + copy_idx + optional BGE)
        card_vec = (
            self.card_emb(card_ids)
            + self.upg_emb(upgraded.clamp(0, 1))
            + self.ench_emb(ench_id.clamp(0, self.num_enchs))
            + self.copy_emb(copy_idx.clamp(0, MAX_COPY_IDX))
        )
        if self.use_bge and self.card_bge_proj is not None:
            bge_raw = F.embedding(card_ids, self.card_bge_table)
            card_vec = card_vec + 0.35 * self.card_bge_proj(bge_raw)
        x = x + card_vec * is_card.unsqueeze(-1).to(x.dtype)

        # Add relic embeddings
        x = x + self.relic_emb(relic_ids) * is_relic.unsqueeze(-1).to(x.dtype)

        # Add potion embeddings (+ copy_idx for duplicate potions)
        pot_vec = self.potion_emb(potion_ids) + self.copy_emb(copy_idx.clamp(0, MAX_COPY_IDX))
        x = x + pot_vec * is_potion.unsqueeze(-1).to(x.dtype)

        # Set slot 0 as [CLS] + projected run context scalars
        cls_vec = self.cls_token.expand(bsz, 1, -1) + self.ctx_proj(ctx_scalars).unsqueeze(1)
        x = torch.cat([cls_vec + self.tok_type_emb(tok_type[:, :1]), x[:, 1:, :]], dim=1)
        x = self.in_norm(x)

        # Pre-LN Transformer Encoder
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        h = self.out_norm(h)

        # Pool [CLS] and masked mean of entity tokens
        cls_out = h[:, 0, :]
        if seq_len > 1:
            valid_ent = (~pad_mask[:, 1:]).unsqueeze(-1).to(h.dtype)
            ent_sum = (h[:, 1:, :] * valid_ent).sum(dim=1)
            ent_cnt = valid_ent.sum(dim=1).clamp_min(1.0)
            ent_mean = ent_sum / ent_cnt
        else:
            ent_mean = torch.zeros_like(cls_out)

        return self.head(torch.cat([cls_out, ent_mean], dim=-1))


# ---------------------------------------------------------------------------
# Fast Batched CPU Inference Scorer (Drop-in Compatible with RealMacroValueScorer)
# ---------------------------------------------------------------------------


class CounterfactualMacroQScorer:
    """Fast batched CPU inference wrapper matching `RealMacroValueScorer` interface."""

    def __init__(
        self,
        models: list[SetTransformerMacroQNet],
        vocab: SetMacroVocab,
        device: str = "cpu",
        metrics: dict[str, Any] | None = None,
    ) -> None:
        self.models = models
        self.vocab = vocab
        self.device = torch.device(device)
        self.metrics = metrics or {}

    @classmethod
    def load(cls, ckpt_path: str, device: str = "cpu") -> "CounterfactualMacroQScorer":
        if str(device) == "cpu":
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        card_vocab = list(payload["card_vocab"])
        ench_vocab = list(payload["ench_vocab"])
        relic_vocab = list(payload["relic_vocab"])
        potion_vocab = list(payload["potion_vocab"])
        title_to_bge_row = dict(payload.get("title_to_bge_row") or {})
        bge_tensor = payload.get("bge_matrix")
        bge_matrix = bge_tensor.float().cpu().numpy() if bge_tensor is not None else None

        vocab = SetMacroVocab(
            card_vocab=card_vocab,
            ench_vocab=ench_vocab,
            relic_vocab=relic_vocab,
            potion_vocab=potion_vocab,
            title_to_bge_row=title_to_bge_row,
            bge_matrix=bge_matrix,
        )

        use_bge = bool(payload.get("use_bge", False))
        models: list[SetTransformerMacroQNet] = []
        for sd in payload["ensemble_state_dicts"]:
            m = SetTransformerMacroQNet(
                num_cards=vocab.num_cards,
                num_enchs=vocab.num_enchs,
                num_relics=vocab.num_relics,
                num_potions=vocab.num_potions,
                card_bge_table=vocab.card_bge_table if use_bge else None,
                ctx_dim=int(payload.get("ctx_dim", CTX_SCALAR_DIM)),
                d_model=int(payload.get("d_model", 192)),
                nhead=int(payload.get("nhead", 4)),
                dim_feedforward=int(payload.get("dim_feedforward", 384)),
                num_layers=int(payload.get("num_layers", 2)),
                dropout=float(payload.get("dropout", 0.15)),
            ).to(device)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)

        return cls(models=models, vocab=vocab, device=device, metrics=payload.get("metrics"))

    def _forward_ensemble(self, states_list: Sequence[dict[str, Any]]) -> torch.Tensor:
        enc = self.vocab.encode_states_to_tokens(states_list)
        ctx = torch.from_numpy(enc["ctx_scalars"]).to(self.device)
        tt = torch.from_numpy(enc["tok_type"]).to(self.device)
        eid = torch.from_numpy(enc["entity_id"]).to(self.device)
        upg = torch.from_numpy(enc["upgraded"]).to(self.device)
        en = torch.from_numpy(enc["ench_id"]).to(self.device)
        ci = torch.from_numpy(enc["copy_idx"]).to(self.device)
        pm = torch.from_numpy(enc["pad_mask"]).to(self.device)

        with torch.inference_mode():
            probs_sum: torch.Tensor | None = None
            for m in self.models:
                logits = m(ctx, tt, eid, upg, en, ci, pm)
                probs = torch.sigmoid(logits)
                probs_sum = probs if probs_sum is None else (probs_sum + probs)
            assert probs_sum is not None
            return probs_sum / float(len(self.models))

    def score_states_full(self, states_list: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Return ensemble-averaged predictions matching `RealMacroValueScorer.score_states_full`."""
        n = len(states_list)
        if n == 0:
            z = np.zeros(0, dtype=np.float32)
            return {
                "win_prob": z,
                "beat_boss_prob": z,
                "reached_act3_prob": z,
                "final_floor_norm": z,
            }
        probs = self._forward_ensemble(states_list).cpu().numpy().astype(np.float32)
        win_p = probs[:, 0]
        boss_p = probs[:, 1]
        a3_p = probs[:, 2]
        # Smooth monotone proxy for final_floor_norm for drop-in compatibility with RealMacroValueScorer
        fl_p = np.clip(0.34 * win_p + 0.33 * boss_p + 0.33 * a3_p, 0.0, 1.0).astype(np.float32)
        return {
            "win_prob": win_p,
            "beat_boss_prob": boss_p,
            "reached_act3_prob": a3_p,
            "final_floor_norm": fl_p,
        }

    def score_states(self, states_list: Sequence[dict[str, Any]]) -> np.ndarray:
        """Return calibrated ensemble-averaged `P(win_run)` for a list of macro state dicts."""
        n = len(states_list)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        probs = self._forward_ensemble(states_list)
        return probs[:, 0].cpu().numpy().astype(np.float32)


def save_counterfactual_checkpoint(
    out_path: str,
    models: list[SetTransformerMacroQNet],
    vocab: SetMacroVocab,
    metrics: dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    m0 = models[0]
    payload = {
        "version": 1,
        "arch": "SetTransformerMacroQNet",
        "ensemble_state_dicts": [
            {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models
        ],
        "ctx_dim": m0.ctx_dim,
        "d_model": m0.d_model,
        "nhead": m0.nhead,
        "dim_feedforward": m0.dim_feedforward,
        "num_layers": m0.num_layers,
        "dropout": m0.dropout,
        "use_bge": m0.use_bge,
        "card_vocab": vocab.card_vocab,
        "ench_vocab": vocab.ench_vocab,
        "relic_vocab": vocab.relic_vocab,
        "potion_vocab": vocab.potion_vocab,
        "boss_vocab": list(BOSS_VOCAB),
        "decision_vocab": list(CF_DECISION_VOCAB),
        "title_to_bge_row": vocab.title_to_bge_row,
        "bge_matrix": torch.from_numpy(vocab.bge_matrix.astype(np.float16)) if m0.use_bge else None,
        "metrics": metrics,
    }
    torch.save(payload, out_path)


# ---------------------------------------------------------------------------
# Causal Counterfactual Loss & Evaluation Metrics
# ---------------------------------------------------------------------------


def compute_counterfactual_group_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    bt_weight: float = 1.5,
    kl_weight: float = 0.5,
    delta_huber_weight: float = 2.0,
    bce_weight: float = 1.0,
    boss_bce_weight: float = 0.5,
    a3_bce_weight: float = 0.4,
    softq_tau: float = 0.12,
    huber_beta: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute causal counterfactual losses on a batch of paired sibling groups.

    Args:
        logits: `(N, 3)` raw logits `[win, beat_boss, reach_a3]`
        targets: `(N, 3)` soft targets `[cf_win_rate, cf_beat_boss_rate, cf_reach_a3_rate]`
        group_ids: `(N,)` int64 group IDs linking siblings from the same decision state
    """
    # 1) Calibrated BCE anchor loss across all 3 heads
    loss_bce = (
        F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
        + float(boss_bce_weight) * F.binary_cross_entropy_with_logits(logits[:, 1], targets[:, 1])
        + float(a3_bce_weight) * F.binary_cross_entropy_with_logits(logits[:, 2], targets[:, 2])
    )

    # 2) Vectorized within-group pairwise Bradley-Terry + Paired Huber Delta-Q
    win_logit = logits[:, 0]
    win_prob = torch.sigmoid(win_logit)
    q_win = targets[:, 0]

    same_grp = group_ids.unsqueeze(1) == group_ids.unsqueeze(0)  # (N, N)
    # Upper-triangle strictly distinct pairs (i < j) inside same group
    triu_mask = torch.triu(same_grp, diagonal=1)

    dq_true = q_win.unsqueeze(1) - q_win.unsqueeze(0)  # (N, N)
    abs_dq = dq_true.abs()
    dlogit = win_logit.unsqueeze(1) - win_logit.unsqueeze(0)
    dprob = win_prob.unsqueeze(1) - win_prob.unsqueeze(0)

    # Pairwise Bradley-Terry weighted by |cf_win_rate_i - cf_win_rate_j| (ties get weight 0)
    bt_mask = triu_mask & (abs_dq > 1e-5)
    if bt_mask.any():
        w_bt = abs_dq[bt_mask]
        y_bt = (dq_true[bt_mask] > 0.0).to(logits.dtype)
        bt_per_pair = F.binary_cross_entropy_with_logits(dlogit[bt_mask], y_bt, reduction="none")
        loss_bt = (bt_per_pair * w_bt).sum() / w_bt.sum().clamp_min(1e-6)
    else:
        loss_bt = logits.new_tensor(0.0)

    # Paired Huber Delta-Q on ALL same-group pairs (including ties so model learns zero delta!)
    if triu_mask.any():
        loss_huber = F.smooth_l1_loss(dprob[triu_mask], dq_true[triu_mask], beta=huber_beta)
    else:
        loss_huber = logits.new_tensor(0.0)

    # 3) Group-level Soft-Q KL divergence: KL(softmax(q_win / tau) || softmax(win_logit / tau))
    kl_losses: list[torch.Tensor] = []
    if kl_weight > 0.0:
        uniq_g = torch.unique(group_ids)
        for g in uniq_g:
            m = group_ids == g
            if int(m.sum().item()) < 2:
                continue
            qg = q_win[m]
            if float((qg.max() - qg.min()).item()) <= 1e-5:
                continue
            lg = win_logit[m]
            p_tgt = F.softmax(qg / softq_tau, dim=0)
            log_p_pred = F.log_softmax(lg / softq_tau, dim=0)
            kl_losses.append(F.kl_div(log_p_pred, p_tgt, reduction="sum"))
    loss_kl = torch.stack(kl_losses).mean() if kl_losses else logits.new_tensor(0.0)

    total = (
        float(bt_weight) * loss_bt
        + float(kl_weight) * loss_kl
        + float(delta_huber_weight) * loss_huber
        + float(bce_weight) * loss_bce
    )
    stats = {
        "total": float(total.detach().item()),
        "bt": float(loss_bt.detach().item()),
        "kl": float(loss_kl.detach().item()),
        "huber": float(loss_huber.detach().item()),
        "bce": float(loss_bce.detach().item()),
    }
    return total, stats


def evaluate_counterfactual_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    group_ids: np.ndarray,
) -> dict[str, float]:
    """Compute held-out counterfactual ranking + calibration metrics."""
    p_win = probs[:, 0]
    q_win = targets[:, 0]
    brier = float(np.mean((p_win - q_win) ** 2))
    win_auc = compute_roc_auc((q_win >= 0.5).astype(np.float32), p_win)

    pair_correct = 0.0
    pair_total = 0.0
    wpair_correct = 0.0
    wpair_total = 0.0
    dq_errs: list[float] = []
    regrets: list[float] = []

    by_g: dict[int, list[int]] = {}
    for idx, gid in enumerate(group_ids.tolist()):
        by_g.setdefault(int(gid), []).append(idx)

    for idxs in by_g.values():
        if len(idxs) < 2:
            continue
        pg = p_win[idxs]
        qg = q_win[idxs]
        spread = float(qg.max() - qg.min())
        if spread > 1e-5:
            best_pred_i = int(np.argmax(pg))
            regrets.append(float(qg.max() - qg[best_pred_i]))
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                dq = float(qg[a] - qg[b])
                dp = float(pg[a] - pg[b])
                dq_errs.append(abs(dp - dq))
                if abs(dq) > 1e-5:
                    ok = 1.0 if (dq * dp > 0.0) else (0.5 if dp == 0.0 else 0.0)
                    pair_correct += ok
                    pair_total += 1.0
                    wpair_correct += ok * abs(dq)
                    wpair_total += abs(dq)

    return {
        "pairwise_acc": float(pair_correct / pair_total) if pair_total > 0 else 0.5,
        "weighted_pairwise_acc": float(wpair_correct / wpair_total) if wpair_total > 0 else 0.5,
        "top1_regret": float(np.mean(regrets)) if regrets else 0.0,
        "delta_q_mae": float(np.mean(dq_errs)) if dq_errs else 0.0,
        "win_brier": brier,
        "win_auc": float(win_auc) if np.isfinite(win_auc) else 0.5,
        "n_eval_pairs": int(pair_total),
        "n_eval_groups": int(len(regrets)),
    }


# ---------------------------------------------------------------------------
# Batched Encoding + Group Mini-Batch Sampler
# ---------------------------------------------------------------------------


def _slice_encoded(enc: dict[str, np.ndarray], idxs: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
    pm = enc["pad_mask"][idxs]
    # Trim trailing columns that are all-padded in this mini-batch for faster attention
    valid_cols = (~pm).any(axis=0)
    max_c = int(np.nonzero(valid_cols)[0][-1]) + 1 if valid_cols.any() else 1
    return (
        torch.from_numpy(np.ascontiguousarray(enc["ctx_scalars"][idxs])).to(device),
        torch.from_numpy(np.ascontiguousarray(enc["tok_type"][idxs, :max_c])).to(device),
        torch.from_numpy(np.ascontiguousarray(enc["entity_id"][idxs, :max_c])).to(device),
        torch.from_numpy(np.ascontiguousarray(enc["upgraded"][idxs, :max_c])).to(device),
        torch.from_numpy(np.ascontiguousarray(enc["ench_id"][idxs, :max_c])).to(device),
        torch.from_numpy(np.ascontiguousarray(enc["copy_idx"][idxs, :max_c])).to(device),
        torch.from_numpy(np.ascontiguousarray(pm[:, :max_c])).to(device),
    )


def _iter_group_batches(
    group_to_rows: list[np.ndarray],
    groups_per_batch: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    order = rng.permutation(len(group_to_rows))
    batches: list[np.ndarray] = []
    for s in range(0, len(order), max(1, groups_per_batch)):
        chunk = order[s : s + groups_per_batch]
        row_idxs = np.concatenate([group_to_rows[i] for i in chunk], axis=0)
        batches.append(row_idxs)
    return batches


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------


def train_counterfactual_macro_q(
    *,
    cf_data_paths: Sequence[str],
    obs_data_paths: Sequence[str] = (),
    obs_weight: float = 0.30,
    pretrain_obs_epochs: int = 0,
    embeddings_path: str = DEFAULT_EMBEDDINGS_PATH,
    out_path: str = DEFAULT_OUT_PATH,
    epochs: int = 30,
    patience: int = 10,
    groups_per_batch: int = 32,
    obs_batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 2e-2,
    d_model: int = 192,
    nhead: int = 4,
    dim_feedforward: int = 384,
    num_layers: int = 2,
    dropout: float = 0.15,
    bt_weight: float = 1.5,
    kl_weight: float = 0.5,
    delta_huber_weight: float = 2.0,
    bce_weight: float = 1.0,
    grad_clip: float = 1.0,
    min_card_count: int = 1,
    min_item_count: int = 1,
    ensemble_size: int = 3,
    val_frac: float = 0.15,
    use_bge: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[SetTransformerMacroQNet] device={device} ({dev_name})", flush=True)

    cf_records = load_counterfactual_npz(cf_data_paths)
    if not cf_records:
        raise RuntimeError(f"No counterfactual records loaded from {cf_data_paths}")

    obs_records: list[dict[str, Any]] = []
    if obs_data_paths:
        obs_records = load_macro_npz(obs_data_paths)

    # Strictly seed-grouped train/val split on counterfactual records
    cf_seeds = sorted({r["seed"] for r in cf_records})
    rng = np.random.default_rng(seed)

    if len(cf_seeds) >= 2:
        perm = rng.permutation(len(cf_seeds))
        n_val = max(1, int(round(len(cf_seeds) * val_frac)))
        val_seeds = {cf_seeds[i] for i in perm[:n_val]}
        train_seeds = set(cf_seeds) - val_seeds
        assert not (train_seeds & val_seeds), "Seed leakage detected!"
        is_val_cf = np.array([r["seed"] in val_seeds for r in cf_records], dtype=bool)
    else:
        # Fallback for 1-seed smoke tests: group-grouped split
        uniq_gids = sorted({int(r["group_id"]) for r in cf_records})
        val_seeds = set()
        if len(uniq_gids) >= 2:
            val_gids = {uniq_gids[-1]}
            is_val_cf = np.array([int(r["group_id"]) in val_gids for r in cf_records], dtype=bool)
        else:
            is_val_cf = np.zeros(len(cf_records), dtype=bool)

    # Exclude any val_seeds from observational co-training too (zero leakage!)
    if obs_records and val_seeds:
        obs_records = [r for r in obs_records if r["seed"] not in val_seeds]

    # Build token vocabularies from training CF + training observational records
    card_counts: Counter[str] = Counter()
    ench_counts: Counter[str] = Counter()
    relic_counts: Counter[str] = Counter()
    potion_counts: Counter[str] = Counter()

    train_cf_recs = [r for r, iv in zip(cf_records, is_val_cf) if not iv]
    if not train_cf_recs:
        train_cf_recs = list(cf_records)
        is_val_cf[:] = False

    for r in train_cf_recs + obs_records:
        for base, _, ench in r["deck_cards"]:
            b, _, e = normalize_card_entry((base, 0, ench))
            card_counts[b] += 1
            if e:
                ench_counts[e] += 1
        for rel in r["relics"]:
            rk = normalize_item_key(rel)
            if rk:
                relic_counts[rk] += 1
        for pot in r["potions"]:
            pk = normalize_item_key(pot)
            if pk:
                potion_counts[pk] += 1

    card_vocab = sorted(k for k, c in card_counts.items() if c >= min_card_count)
    ench_vocab = sorted(k for k, c in ench_counts.items() if c >= max(1, min_item_count // 2))
    relic_vocab = sorted(k for k, c in relic_counts.items() if c >= min_item_count)
    potion_vocab = sorted(k for k, c in potion_counts.items() if c >= min_item_count)

    title_to_bge_row: dict[str, int] = {}
    bge_matrix: np.ndarray | None = None
    if use_bge and os.path.isfile(embeddings_path):
        title_to_bge_row, bge_matrix = load_card_bge_lookup(embeddings_path)

    vocab = SetMacroVocab(
        card_vocab=card_vocab,
        ench_vocab=ench_vocab,
        relic_vocab=relic_vocab,
        potion_vocab=potion_vocab,
        title_to_bge_row=title_to_bge_row,
        bge_matrix=bge_matrix,
    )

    cf_enc = vocab.encode_states_to_tokens(cf_records)
    cf_y = np.array(
        [
            [float(r["cf_win_rate"]), float(r["cf_beat_boss_rate"]), float(r["cf_reach_a3_rate"])]
            for r in cf_records
        ],
        dtype=np.float32,
    )
    cf_gids = np.array([int(r["group_id"]) for r in cf_records], dtype=np.int64)

    tr_idxs = np.nonzero(~is_val_cf)[0]
    va_idxs = np.nonzero(is_val_cf)[0]
    if len(va_idxs) == 0:
        va_idxs = tr_idxs

    # Group row indices for training mini-batches
    tr_group_map: dict[int, list[int]] = {}
    for idx in tr_idxs.tolist():
        tr_group_map.setdefault(int(cf_gids[idx]), []).append(idx)
    tr_group_rows = [np.array(v, dtype=np.int64) for v in tr_group_map.values()]

    obs_enc: dict[str, np.ndarray] | None = None
    obs_y: np.ndarray | None = None
    if obs_records:
        obs_enc = vocab.encode_states_to_tokens(obs_records)
        obs_y = np.array(
            [
                [float(r["run_won"]), float(r["beat_act_boss"]), float(r["reached_act3"])]
                for r in obs_records
            ],
            dtype=np.float32,
        )

    print(
        f"[Data] cf_rows={len(cf_records):,} (train={len(tr_idxs):,} in {len(tr_group_rows):,} groups, "
        f"val={len(va_idxs):,}) | obs_rows={len(obs_records):,} | seeds={len(cf_seeds):,}",
        flush=True,
    )
    print(
        f"[Vocab] cards={vocab.num_cards} enchs={vocab.num_enchs} relics={vocab.num_relics} "
        f"potions={vocab.num_potions} bge={'on' if (use_bge and bge_matrix is not None) else 'off'}",
        flush=True,
    )

    eff_warmup = max(0, min(3, max(0, epochs - 1)))

    def _lr_lambda(ep_idx: int) -> float:
        if eff_warmup > 0 and ep_idx < eff_warmup:
            return float(ep_idx + 1) / float(eff_warmup)
        rem = max(1, epochs - eff_warmup)
        prog = min(1.0, float(ep_idx - eff_warmup) / float(rem))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    trained_models: list[SetTransformerMacroQNet] = []
    member_val_probs: list[np.ndarray] = []

    for m_idx in range(ensemble_size):
        m_seed = seed + 1009 * m_idx
        m_rng = np.random.default_rng(m_seed)
        torch.manual_seed(m_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(m_seed)

        model = SetTransformerMacroQNet(
            num_cards=vocab.num_cards,
            num_enchs=vocab.num_enchs,
            num_relics=vocab.num_relics,
            num_potions=vocab.num_potions,
            card_bge_table=vocab.card_bge_table if (use_bge and bge_matrix is not None) else None,
            ctx_dim=CTX_SCALAR_DIM,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
            dropout=dropout,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        # Optional observational pretraining phase
        if pretrain_obs_epochs > 0 and obs_enc is not None and obs_y is not None:
            n_obs = len(obs_y)
            for pep in range(1, pretrain_obs_epochs + 1):
                model.train()
                obs_perm = m_rng.permutation(n_obs)
                for s in range(0, n_obs, obs_batch_size):
                    oidxs = obs_perm[s : s + obs_batch_size]
                    tensors = _slice_encoded(obs_enc, oidxs, device)
                    yb = torch.from_numpy(obs_y[oidxs]).to(device)
                    opt.zero_grad(set_to_none=True)
                    out = model(*tensors)
                    loss_obs = (
                        F.binary_cross_entropy_with_logits(out[:, 0], yb[:, 0])
                        + 0.5 * F.binary_cross_entropy_with_logits(out[:, 1], yb[:, 1])
                        + 0.4 * F.binary_cross_entropy_with_logits(out[:, 2], yb[:, 2])
                    )
                    loss_obs.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    opt.step()

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        best_score = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        best_val_probs: np.ndarray | None = None
        best_metrics: dict[str, float] = {}
        best_ep = 0
        no_improve = 0

        for ep in range(1, epochs + 1):
            model.train()
            batches = _iter_group_batches(tr_group_rows, groups_per_batch, m_rng)
            obs_cursor = 0
            obs_order = m_rng.permutation(len(obs_y)) if obs_y is not None else None

            for b_idxs in batches:
                tensors = _slice_encoded(cf_enc, b_idxs, device)
                yb = torch.from_numpy(cf_y[b_idxs]).to(device)
                gb = torch.from_numpy(cf_gids[b_idxs]).to(device)

                opt.zero_grad(set_to_none=True)
                out = model(*tensors)
                loss, _ = compute_counterfactual_group_loss(
                    out,
                    yb,
                    gb,
                    bt_weight=bt_weight,
                    kl_weight=kl_weight,
                    delta_huber_weight=delta_huber_weight,
                    bce_weight=bce_weight,
                )

                # Optional co-training with observational real macro batches
                if obs_enc is not None and obs_y is not None and obs_order is not None and obs_weight > 0.0:
                    if obs_cursor + obs_batch_size > len(obs_order):
                        obs_order = m_rng.permutation(len(obs_y))
                        obs_cursor = 0
                    oidxs = obs_order[obs_cursor : obs_cursor + obs_batch_size]
                    obs_cursor += len(oidxs)
                    otensors = _slice_encoded(obs_enc, oidxs, device)
                    oyb = torch.from_numpy(obs_y[oidxs]).to(device)
                    oout = model(*otensors)
                    loss_obs = (
                        F.binary_cross_entropy_with_logits(oout[:, 0], oyb[:, 0])
                        + 0.5 * F.binary_cross_entropy_with_logits(oout[:, 1], oyb[:, 1])
                        + 0.4 * F.binary_cross_entropy_with_logits(oout[:, 2], oyb[:, 2])
                    )
                    loss = loss + float(obs_weight) * loss_obs

                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

            sched.step()

            # Evaluate on validation CF groups
            model.eval()
            va_chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for s in range(0, len(va_idxs), 512):
                    chunk = va_idxs[s : s + 512]
                    vtensors = _slice_encoded(cf_enc, chunk, device)
                    va_chunks.append(torch.sigmoid(model(*vtensors)).cpu().numpy())
            va_probs = np.concatenate(va_chunks, axis=0)
            va_m = evaluate_counterfactual_predictions(va_probs, cf_y[va_idxs], cf_gids[va_idxs])

            # Model selection balances causal ranking accuracy + low regret + calibrated delta-Q
            sel_score = (
                va_m["weighted_pairwise_acc"]
                - 1.5 * va_m["top1_regret"]
                - 0.5 * va_m["delta_q_mae"]
                - 0.25 * va_m["win_brier"]
            )
            if sel_score > best_score + 1e-6 or best_state is None:
                best_score = sel_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_probs = va_probs.copy()
                best_metrics = va_m
                best_ep = ep
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    break

        assert best_state is not None and best_val_probs is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        trained_models.append(model.cpu())
        member_val_probs.append(best_val_probs)
        print(
            f"  [Member {m_idx + 1}/{ensemble_size}] ep={best_ep} "
            f"wpair_acc={best_metrics['weighted_pairwise_acc']:.4f} "
            f"pair_acc={best_metrics['pairwise_acc']:.4f} "
            f"regret={best_metrics['top1_regret']:.4f} "
            f"dq_mae={best_metrics['delta_q_mae']:.4f} "
            f"brier={best_metrics['win_brier']:.4f}",
            flush=True,
        )

    ens_val_probs = np.mean(member_val_probs, axis=0)
    ens_m = evaluate_counterfactual_predictions(ens_val_probs, cf_y[va_idxs], cf_gids[va_idxs])
    metrics = {
        **ens_m,
        "ensemble_size": ensemble_size,
        "cf_rows": len(cf_records),
        "obs_rows": len(obs_records),
        "elapsed_s": round(time.time() - t0, 2),
    }

    save_counterfactual_checkpoint(out_path, trained_models, vocab, metrics)
    print(
        f"[Saved] {out_path} | wpair_acc={ens_m['weighted_pairwise_acc']:.4f} "
        f"pair_acc={ens_m['pairwise_acc']:.4f} regret={ens_m['top1_regret']:.4f} "
        f"dq_mae={ens_m['delta_q_mae']:.4f} brier={ens_m['win_brier']:.4f} "
        f"({metrics['elapsed_s']:.1f}s)",
        flush=True,
    )
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SetTransformerMacroQNet on counterfactual macro groups.")
    p.add_argument("--data", nargs="+", default=[DEFAULT_CF_DATA_PATH], help="Counterfactual `.npz` path(s).")
    p.add_argument("--obs-data", nargs="*", default=[], help="Optional observational macro `.npz` path(s) for joint co-training.")
    p.add_argument("--obs-weight", type=float, default=0.30, help="Loss weight on observational BCE batches.")
    p.add_argument("--pretrain-obs-epochs", type=int, default=0, help="Optional observational pretraining epochs.")
    p.add_argument("--embeddings", type=str, default=DEFAULT_EMBEDDINGS_PATH, help="Path to `entity_embeddings.pt`.")
    p.add_argument("--no-bge", action="store_true", help="Disable BGE card embeddings.")
    p.add_argument("--out", type=str, default=DEFAULT_OUT_PATH, help="Output checkpoint `.pt` path.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--groups-per-batch", type=int, default=32)
    p.add_argument("--obs-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=384)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--bt-weight", type=float, default=1.5)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--delta-huber-weight", type=float, default=2.0)
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--min-card-count", type=int, default=1)
    p.add_argument("--min-item-count", type=int, default=1)
    p.add_argument("--ensemble-size", type=int, default=3)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_counterfactual_macro_q(
        cf_data_paths=args.data,
        obs_data_paths=args.obs_data,
        obs_weight=args.obs_weight,
        pretrain_obs_epochs=args.pretrain_obs_epochs,
        embeddings_path=args.embeddings,
        out_path=args.out,
        epochs=args.epochs,
        patience=args.patience,
        groups_per_batch=args.groups_per_batch,
        obs_batch_size=args.obs_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.ff_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bt_weight=args.bt_weight,
        kl_weight=args.kl_weight,
        delta_huber_weight=args.delta_huber_weight,
        bce_weight=args.bce_weight,
        min_card_count=args.min_card_count,
        min_item_count=args.min_item_count,
        ensemble_size=args.ensemble_size,
        val_frac=args.val_frac,
        use_bge=not args.no_bge,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
