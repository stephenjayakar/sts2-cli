"""Combat turn planner for Slay the Spire 2 Defect (Blitz Ascension 5).

Pure Python stdlib implementation of `choose_combat_action(state, card_info_fn=None)`:
- Parses `combat_play` state (energy, hand, enemies, player, powers, relics, orbs, potions).
- Computes exact per-enemy and total incoming damage from `intents`.
- Computes passive Frost block and passive Lightning/Glass damage.
- Runs a depth-bounded beam search (depth <= 6, width 24) simulating multi-card
  sequences, exact `damage_by_target`, orb channeling/evoking, Focus changes,
  Weak/Vulnerable debuffs, energy generation, and scaling Powers.
- Evaluates potions contextually (Fruit Juice, Boss/Elite Turn 1-2 scaling,
  offensive kill-securing, and post-plan lethal/heavy-damage survival).
- Returns ONLY the first action of the highest-scoring plan so the solver
  re-plans with true engine state after every draw/random/X-cost effect.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# Constants & Card/Potion Knowledge Tables
# ---------------------------------------------------------------------------

MAX_SEARCH_DEPTH = 6
BEAM_WIDTH = 24

def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# Tunable combat evaluation weights (overridable via env vars; defaults = Candidate #10 validated optimal)
_UNBLOCKED_PEN = _env_float("STS2_UNBLOCKED_PEN", 21.0)
_DMG_WEIGHT = _env_float("STS2_DMG_WEIGHT", 9.5)
_SETUP_SCALE_DMG = _env_float("STS2_SETUP_SCALE_DMG", 0.691)
_SETUP_MULT = _env_float("STS2_SETUP_MULT", 1.51)
_ORB_MULT = _env_float("STS2_ORB_MULT", 1.6)
_TWO_TURN_LOOKAHEAD = _env_float("STS2_TWO_TURN_LOOKAHEAD", 0.0)
_ROLLOUT_ENABLED = os.environ.get("STS2_ROLLOUT_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")
_ROLLOUT_SAMPLES = max(1, int(_env_float("STS2_ROLLOUT_SAMPLES", 8.0)))
_ROLLOUT_HORIZON = max(1, int(_env_float("STS2_ROLLOUT_HORIZON", 3.0)))
# Cards whose start-of-turn VFX stalls Sts2Headless (`combat_turn_timeout`)
_ENGINE_STALL_CARDS = frozenset({"ROLLING_BOULDER"})

# Optional CombatValueNet neural evaluation (lazy-loaded on CPU when STS2_USE_NET=1)
_COMBAT_NET_CACHE: dict[str, Any] = {}
_COMBAT_NET_THREADS_SET: bool = False
_COMBAT_NET_TOP_K: int = 16
_COMBAT_DECK_COUNT_KEYS: tuple[tuple[str, float], ...] = (
    ("deck_size", 30.0),
    ("focus", 5.0),
    ("frost", 8.0),
    ("lightning", 8.0),
    ("dark", 4.0),
    ("plasma", 4.0),
    ("glass", 4.0),
    ("orbs", 15.0),
    ("orb_slots", 4.0),
    ("aoe", 5.0),
    ("scaling", 8.0),
    ("core_scaling", 6.0),
    ("unique_orb_types", 5.0),
    ("status_creators", 5.0),
    ("draw", 8.0),
    ("energy", 8.0),
    ("block", 12.0),
    ("attacks", 15.0),
    ("skills", 15.0),
    ("powers", 10.0),
    ("curses", 5.0),
    ("strikes", 6.0),
    ("defends", 6.0),
    ("upgraded", 15.0),
)


def _use_net_enabled() -> bool:
    return os.environ.get("STS2_USE_NET", "0").strip().lower() in ("1", "true", "yes", "on")


def _combat_net_weight() -> float:
    return _env_float("STS2_COMBAT_NET_WEIGHT", 1.0)


def _resolve_combat_net_path() -> str:
    raw = os.environ.get("STS2_COMBAT_NET_PATH", "").strip()
    if raw:
        return raw
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "models", "combat_net.pt")


def _get_combat_net() -> Optional[tuple[Any, Any]]:
    """Lazy-load CombatValueNet on CPU (1 thread) when STS2_USE_NET=1.

    Returns ``(model, score_combat_states)`` or ``None`` if disabled/unavailable.
    """
    global _COMBAT_NET_THREADS_SET
    if not _use_net_enabled():
        return None
    path = _resolve_combat_net_path()
    if path in _COMBAT_NET_CACHE:
        return _COMBAT_NET_CACHE[path]
    if not os.path.isfile(path):
        _COMBAT_NET_CACHE[path] = None
        return None
    try:
        import torch
        from .rl_model import load_combat_checkpoint, score_combat_states

        if not _COMBAT_NET_THREADS_SET:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            _COMBAT_NET_THREADS_SET = True
        model, _ = load_combat_checkpoint(path, device="cpu", eval_mode=True)
        entry = (model, score_combat_states)
    except Exception:
        entry = None
    _COMBAT_NET_CACHE[path] = entry
    return entry


# Optional EntityCombatPPONetV2 standalone neural combat policy (lazy-loaded on CPU when STS2_USE_ENTITY_V2=1)
_ENTITY_V2_CACHE: dict[str, Any] = {}


def _use_entity_v2_enabled() -> bool:
    return os.environ.get("STS2_USE_ENTITY_V2", "0").strip().lower() in ("1", "true", "yes", "on")


def _resolve_entity_v2_path() -> str:
    raw = os.environ.get("STS2_ENTITY_V2_PATH", "").strip()
    if raw:
        return raw
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "models", "entity_v2_bc.pt")


def _get_entity_v2_policy() -> Optional[Any]:
    """Lazy-load EntityV2CombatPolicy on CPU (1 thread) when STS2_USE_ENTITY_V2=1."""
    global _COMBAT_NET_THREADS_SET
    if not _use_entity_v2_enabled():
        return None
    path = _resolve_entity_v2_path()
    if path in _ENTITY_V2_CACHE:
        return _ENTITY_V2_CACHE[path]
    if not os.path.isfile(path):
        _ENTITY_V2_CACHE[path] = None
        return None
    try:
        import torch
        from .train_entity_v2 import EntityV2CombatPolicy, load_entity_v2_checkpoint

        if not _COMBAT_NET_THREADS_SET:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            _COMBAT_NET_THREADS_SET = True
        model, _ = load_entity_v2_checkpoint(path, device="cpu", eval_mode=True)
        entry: Optional[Any] = EntityV2CombatPolicy(model, deterministic=True, device="cpu")
    except Exception:
        entry = None
    _ENTITY_V2_CACHE[path] = entry
    return entry

def _score_candidates_with_combat_net(
    candidates: list[tuple[Any, tuple[float, float, Optional[tuple[str, dict[str, Any]]], _SimState]]],
    state: dict[str, Any],
    ctx: _TurnContext,
) -> Optional[list[float]]:
    """Batch-score top-K candidate post-turn _SimStates with CombatValueNet.

    Returns list of neural score bonuses (same order as `candidates`), or None if skipped.
    """
    weight = _combat_net_weight()
    if weight == 0.0 or not candidates:
        return None
    loaded = _get_combat_net()
    if loaded is None:
        return None
    model, score_fn = loaded

    try:
        import numpy as np
        from .knowledge import get_card_info
        from .macro import _analyze_deck, _is_curse_or_status, _normalize_id, _safe_int_cost
    except Exception:
        return None

    state_ctx = state.get("context") or {}
    act = float(_safe_int(state_ctx.get("act", state.get("act")), ctx.act))
    floor = float(_safe_int(state_ctx.get("floor", state.get("floor")), 0))
    room_low = str(state_ctx.get("room_type") or state.get("room_type") or ctx.room_type).lower()
    round_num = float(_safe_int(state.get("round"), ctx.round_num))

    player = state.get("player") or {}
    powers = _parse_powers(player.get("powers"))
    max_hp = float(max(1, _safe_int(player.get("max_hp"), ctx.player_max_hp)))
    gold = float(_safe_int(player.get("gold"), 0))
    potion_cnt = float(len(player.get("potions") or []))
    relic_cnt = float(len(player.get("relics") or []))
    max_energy = float(_safe_int(state.get("max_energy"), _safe_int(player.get("max_energy"), 3)))

    init_str = float(_has_power(powers, "STRENGTH"))
    init_dex = float(_has_power(powers, "DEXTERITY"))
    init_art = float(_has_power(powers, "ARTIFACT"))
    init_plated = float(_has_power(powers, "PLATED_ARMOR"))
    init_metal = float(_has_power(powers, "METALLICIZE"))
    init_weak = float(_has_power(powers, "WEAK"))
    init_vuln = float(_has_power(powers, "VULNERABLE"))
    init_frail = float(_has_power(powers, "FRAIL"))

    draw_cnt = float(_safe_int(state.get("draw_pile_count"), ctx.draw_pile_count))
    discard_cnt = float(_safe_int(state.get("discard_pile_count"), ctx.discard_pile_count))
    exhaust_cnt = float(_safe_int(state.get("exhaust_pile_count"), 0))

    # Precompute turn-start hand summary (16) once — CombatValueNet was trained exclusively on
    # start-of-turn states (before playing cards), so keeping hand features constant across
    # post-turn candidates prevents out-of-distribution bias toward leaving cards unplayed.
    hand_raw = state.get("hand") or []
    init_hand_cnt = float(len(hand_raw))
    init_playable = 0
    init_h_atk = init_h_skl = init_h_pwr = init_h_cs = 0
    init_h_blk = init_h_dmg = 0.0
    init_h_fr = init_h_lt = init_h_fc = init_h_dr = init_h_z = 0
    for c in hand_raw:
        cost = _safe_int_cost(c)
        is_cs = _is_curse_or_status(c)
        ctype = str(c.get("type") or "").lower()
        stats = c.get("stats") or {}
        c_blk = float(_safe_int(stats.get("block"), 0))
        c_dmg = float(_safe_int(stats.get("damage"), 0))
        info = get_card_info(c)
        orb = info.get("orb_channel")
        role = str(info.get("role") or "").lower()
        if bool(c.get("can_play")):
            init_playable += 1
            if cost == 0:
                init_h_z += 1
        if is_cs:
            init_h_cs += 1
        elif ctype == "attack":
            init_h_atk += 1
        elif ctype == "skill":
            init_h_skl += 1
        elif ctype == "power":
            init_h_pwr += 1
        init_h_blk += c_blk
        init_h_dmg += c_dmg
        if orb == "Frost" or "frost" in role:
            init_h_fr += 1
        if orb == "Lightning" or "lightning" in role:
            init_h_lt += 1
        if "focus" in role or _normalize_id(c) in ("DEFRAGMENT", "BIASED_COGNITION", "CONSUME"):
            init_h_fc += 1
        if "draw" in role:
            init_h_dr += 1
    # Precompute static enemy descriptors aligned with ctx.enemies_meta
    raw_enemies = state.get("enemies") or []
    raw_enemy_by_idx: dict[int, dict[str, Any]] = {}
    for idx_e, e in enumerate(raw_enemies):
        raw_enemy_by_idx[_safe_int(e.get("index"), idx_e)] = e
    enemy_static: list[tuple[int, int, float, float, float, int, int]] = []
    for em in ctx.enemies_meta:
        re_obj = raw_enemy_by_idx.get(em.orig_index) or {}
        e_buff = 0
        e_debuff = 0
        for intent in (re_obj.get("intents") or []):
            itype = str(intent.get("type") or "").lower()
            if "buff" in itype:
                e_buff += 1
            if "debuff" in itype or "status" in itype:
                e_debuff += 1
        ep = _parse_powers(re_obj.get("powers"))
        e_str = float(_has_power(ep, "STRENGTH"))
        e_thorns = float(_has_power(ep, "THORNS", "SHARP_HIDE"))
        e_art = float(_has_power(ep, "ARTIFACT"))
        e_hits = sum(hits for _, hits in em.attacks)
        e_is_atk = 1 if (em.attacks and em.inc_dmg > 0) else 0
        enemy_static.append((e_hits, e_is_atk, e_str, e_thorns, e_art, e_buff, e_debuff))

    # Deck composition features (24) computed once per turn
    deck = player.get("deck") or []
    deck_stats = _analyze_deck(deck, get_card_info)
    deck_feats = [float(deck_stats.get(k, 0)) / sc for k, sc in _COMBAT_DECK_COUNT_KEYS]

    is_mon = 1.0 if room_low == "monster" else 0.0
    is_eli = 1.0 if room_low == "elite" else 0.0
    is_bos = 1.0 if room_low == "boss" else 0.0

    rows: list[list[float]] = []
    hp_losses: list[float] = []
    for _fa_key, (_t_sc, _f_prio, _f_act, s) in candidates:
        enemies, orbs, end_block, _rand_dmg = _simulate_eot(s, ctx)
        eot_hits, eot_hploss_hits, _ = _collect_eot_hand_effects(s, enemies, ctx)
        unblocked_dmg, raw_incoming, _, rem_buffer = _calc_unblocked_damage_detail(
            enemies, ctx.enemies_meta, end_block, s.buffer, ctx.intangible,
            tainted_added=s.tainted_added,
            init_back_pos=ctx.init_back_attack_pos,
            cur_back_pos=s.back_attack_pos,
            eot_hits=eot_hits,
            eot_hploss_hits=eot_hploss_hits,
            tungsten_rod=ctx.tungsten_rod,
        )
        hp_loss_turn = float(s.hp_lost_self + unblocked_dmg)
        hp_losses.append(hp_loss_turn)
        post_hp = float(max(0, ctx.player_hp - s.hp_lost_self - unblocked_dmg))

        # Orbs summary (10)
        oc_l = oc_f = oc_d = oc_p = oc_g = 0
        orb_passive_dmg = 0.0
        orb_passive_block = 0.0
        max_dark_evoke = 0.0
        for otype, pv, ev in orbs:
            if otype == "Lightning":
                oc_l += 1
                orb_passive_dmg += float(pv)
            elif otype == "Frost":
                oc_f += 1
                orb_passive_block += float(pv)
            elif otype == "Dark":
                oc_d += 1
                if float(ev) > max_dark_evoke:
                    max_dark_evoke = float(ev)
            elif otype == "Plasma":
                oc_p += 1
            elif otype == "Glass":
                oc_g += 1
                orb_passive_dmg += float(pv)
        front_orb_evoke = float(orbs[0][2]) if orbs else 0.0
        empty_orb_slots = float(max(0, s.orb_slots - len(orbs)))

        # Project to start-of-next-turn energy & retained block (in-distribution for CombatValueNet)
        plasma_e = oc_p
        if orbs and orbs[0][0] == "Plasma":
            if ctx.has_cables:
                plasma_e += 1
            if s.loop_stacks > 0:
                plasma_e += s.loop_stacks
        next_energy = (
            max_energy
            + float(s.energy_next_turn_gained)
            + (float(s.rem_energy) if ctx.has_ice_cream else 0.0)
            + (1.0 if (ctx.has_art_of_war and s.attacks_played_turn == 0) else 0.0)
            + float(plasma_e)
        )
        surplus_blk = max(0, end_block - raw_incoming)
        retained_blk = (
            float(surplus_blk)
            if ctx.retains_block
            else (float(min(ctx.sturdy_clamp_block, surplus_blk)) if ctx.sturdy_clamp_block > 0 else 0.0)
        )
        unique_orbs_eot = (1 if oc_l else 0) + (1 if oc_f else 0) + (1 if oc_d else 0) + (1 if oc_p else 0) + (1 if oc_g else 0)
        next_block = min(50.0, retained_blk + float(s.coolant_stacks * unique_orbs_eot))

        # Surviving enemies summary (18)
        alive_cnt = 0
        tot_ehp = max_ehp = tot_eblk = 0.0
        min_ehp = 1e9
        inc_hits = inc_atks = 0
        surv_inc_dmg = 0.0
        e_str_sum = e_thorns_sum = e_art_sum = 0.0
        e_vuln_any = e_weak_any = e_intang_any = 0.0
        e_buff_cnt = e_debuff_cnt = 0
        for pos, es in enumerate(enemies):
            ehp = float(es[0])
            if ehp <= 0.0:
                continue
            alive_cnt += 1
            tot_ehp += ehp
            if ehp > max_ehp:
                max_ehp = ehp
            if ehp < min_ehp:
                min_ehp = ehp
            tot_eblk += float(es[1])
            e_hits, e_is_atk, e_str, e_thorns, e_art, e_buff, e_debuff = enemy_static[pos]
            inc_hits += e_hits
            inc_atks += e_is_atk
            em_cur = ctx.enemies_meta[pos]
            if em_cur.inc_dmg > 0:
                e_dmg_est = float(em_cur.inc_dmg)
                if es[2] != 0 and e_hits > 0:
                    e_dmg_est = max(0.0, e_dmg_est - float(es[2]) * float(e_hits))
                if es[3] and not em_cur.already_weak:
                    e_dmg_est *= 0.75
                surv_inc_dmg += e_dmg_est
            e_str_sum += max(-10.0, e_str - float(es[2]))
            if es[4]:
                e_vuln_any = 1.0
            if es[3]:
                e_weak_any = 1.0
            e_thorns_sum += e_thorns
            e_art_sum += e_art
            if es[6]:
                e_intang_any = 1.0
            e_buff_cnt += e_buff
            e_debuff_cnt += e_debuff
        if alive_cnt == 0:
            min_ehp = 0.0

        unblocked_if_pass = max(0.0, surv_inc_dmg - next_block)
        hp_denom = max(post_hp, 1.0)

        row = [
            # Run & room context (10)
            act / 3.0,
            floor / 50.0,
            (round_num + 1.0) / 10.0,
            is_mon,
            is_eli,
            is_bos,
            next_energy / 5.0,
            max_energy / 5.0,
            float(s.orb_slots) / 10.0,
            float(len(orbs)) / 10.0,
            # Player vitals & powers (18)
            post_hp / 100.0,
            max_hp / 100.0,
            post_hp / max_hp,
            next_block / 50.0,
            gold / 500.0,
            potion_cnt / 3.0,
            relic_cnt / 20.0,
            float(s.focus) / 10.0,
            (init_str + float(s.str_gained)) / 10.0,
            (init_dex + float(s.dex_gained)) / 10.0,
            init_art / 5.0,
            float(rem_buffer) / 5.0,
            init_plated / 20.0,
            init_metal / 20.0,
            init_weak / 5.0,
            init_vuln / 5.0,
            init_frail / 5.0,
            float(s.loop_stacks) / 5.0,
            # Orbs summary (10)
            oc_l / 5.0,
            oc_f / 5.0,
            oc_d / 5.0,
            oc_p / 5.0,
            oc_g / 5.0,
            orb_passive_dmg / 30.0,
            orb_passive_block / 30.0,
            max_dark_evoke / 50.0,
            front_orb_evoke / 30.0,
            empty_orb_slots / 10.0,
            # Hand & piles summary (16) — turn-start baseline to match training distribution
            init_hand_cnt / 10.0,
            draw_cnt / 30.0,
            discard_cnt / 30.0,
            exhaust_cnt / 20.0,
            init_playable / 10.0,
            init_h_atk / 10.0,
            init_h_skl / 10.0,
            init_h_pwr / 10.0,
            init_h_cs / 5.0,
            init_h_blk / 40.0,
            init_h_dmg / 60.0,
            init_h_fr / 5.0,
            init_h_lt / 5.0,
            init_h_fc / 3.0,
            init_h_dr / 5.0,
            init_h_z / 5.0,
            # Enemy summary (18)
            alive_cnt / 5.0,
            tot_ehp / 300.0,
            max_ehp / 300.0,
            min_ehp / 100.0,
            tot_eblk / 50.0,
            surv_inc_dmg / 60.0,
            inc_hits / 10.0,
            inc_atks / 5.0,
            min(5.0, surv_inc_dmg / hp_denom),
            min(5.0, unblocked_if_pass / hp_denom),
            e_str_sum / 15.0,
            e_vuln_any,
            e_weak_any,
            e_thorns_sum / 10.0,
            e_art_sum / 5.0,
            e_intang_any,
            e_buff_cnt / 5.0,
            e_debuff_cnt / 5.0,
        ]
        row.extend(deck_feats)
        rows.append(row)

    try:
        X_batch = np.asarray(rows, dtype=np.float32)
        preds = score_fn(model, X_batch, device="cpu")
        p_win = preds["combat_won_prob"]
        hp_d = preds["expected_hp_delta"]
        r_prog = preds["run_progress"]
        # Cancel the baseline slope of expected_hp_delta = E[end_hp - post_hp].
        # In Boss fights, emphasize combat_won_prob alongside HP preservation;
        # in Monster/Elite rooms, keep full HP preservation into the Boss.
        if is_bos > 0.5:
            p_w = 550.0 if act >= 3.0 else 350.0
            hp_w = 4.0 if act >= 3.0 else 8.0
            hp_loss_mult = 0.5
        else:
            p_w = 220.0
            hp_w = 12.0
            hp_loss_mult = 1.0
        return [
            weight * (p_w * float(p_win[i]) + hp_w * (float(hp_d[i]) - hp_loss_mult * hp_losses[i]) + 80.0 * float(r_prog[i]))
            for i in range(len(candidates))
        ]
    except Exception:
        return None

_X_COST_CARDS = frozenset({
    "TEMPEST",
    "MULTI_CAST",
    "REINFORCED_BODY",
    "WHIRLWIND",
    "SKEWER",
    "MALAISE",
    "TRANSMUTATION",
    "CASCADE",
    "ERADICATE",
    "STARDUST",
    "BRACE",
    "COLLECT",
    "CONJURE_BLADE",
    "DOPPELGANGER",
})

# Cards whose play immediately ends or discards the remainder of the turn in sim
_TURN_ENDING_CARDS = frozenset({
    "VOID_FORM",
    "VAULT",
    "CONCLUDE",
    "MEDITATE",
})

# Base orb channeling specifications: key -> list of (orb_type, count_source)
# count_source: int literal, "repeat", "enemies", "x", "calculatedchannels"
_CARD_ORB_CHANNELS: dict[str, list[tuple[str, Any]]] = {
    "ZAP": [("Lightning", 1)],
    "BALL_LIGHTNING": [("Lightning", 1)],
    "ELECTRODYNAMICS": [("Lightning", "repeat_or_2")],
    "TEMPEST": [("Lightning", "x")],
    "VOLTAIC": [("Lightning", "calculatedchannels")],
    "COLD_SNAP": [("Frost", 1)],
    "GLACIER": [("Frost", 2)],
    "COOLHEADED": [("Frost", 1)],
    "CHILL": [("Frost", "enemies")],
    "ICE_LANCE": [("Frost", "repeat_or_3")],
    "HIBERNATE": [("Frost", "repeat_or_2")],
    "DARKNESS": [("Dark", 1)],
    "DOOM_AND_GLOOM": [("Dark", 1)],
    "SHADOW_SHIELD": [("Dark", 1)],
    "NULL": [("Dark", 1)],
    "CONSUMING_SHADOW": [("Dark", "repeat_or_2")],
    "FUSION": [("Plasma", 1)],
    "METEOR_STRIKE": [("Plasma", 3)],
    "RAINBOW": [("Lightning", 1), ("Frost", 1), ("Dark", 1)],
    "GLASSWORK": [("Glass", 1)],
    "REFRACT": [("Glass", "repeat_or_2")],
    "CHAOS": [("Lightning", "repeat_or_1")],  # avg proxy for random orb
    "THE_MAGICIAN": [("Lightning", "repeat_or_2")],
}

# Power scaling base scores (multiplied by fight_mult * round_mult)
_SCALING_POWER_VALUES: dict[str, float] = {
    "ECHO_FORM": 365.0,
    "BIASED_COGNITION": 235.0,
    "DEFRAGMENT": 215.0,
    "ELECTRODYNAMICS": 210.0,
    "CAPACITOR": 190.0,
    "BUFFER": 185.0,
    "LOOP": 175.0,
    "COOLANT": 170.0,
    "HAILSTORM": 165.0,
    "SPINNER": 160.0,
    "SUBROUTINE": 155.0,
    "CONSUME": 155.0,
    "STORM": 145.0,
    "THUNDER": 155.0,
    "MACHINE_LEARNING": 140.0,
    "CREATIVE_AI": 140.0,
    "CONSUMING_SHADOW": 145.0,
    "FERAL": 135.0,
    "HEATSINKS": 130.0,
    "ONE_FOR_ALL": 125.0,
    "STATIC_DISCHARGE": 115.0,
    "SMOKESTACK": 115.0,
    "ITERATION": 100.0,
    "TRASH_TO_TREASURE": 95.0,
    "HELLO_WORLD": 75.0,
    "VOID_FORM": 225.0,
    "SELF_REPAIR": 180.0,
    "AFTERIMAGE": 180.0,
    "BARRICADE": 165.0,
    "STONE_ARMOR": 145.0,
    "AUTOMATION": 130.0,
    "ORBIT": 145.0,
    "PYRE": 160.0,
    "DEMESNE": 195.0,
    "DARK_EMBRACE": 120.0,
    "FEEL_NO_PAIN": 130.0,
    "METALLICIZE": 125.0,
    "INFLAME": 130.0,
    "FOOTWORK": 150.0,
    "DEMON_FORM": 190.0,
    "WRAITH_FORM": 200.0,
    "CORRUPTION": 160.0,
}

# Information-gathering draw cards that should resolve before basic Strikes/Defends
_INFO_DRAW_CARDS: frozenset[str] = frozenset({
    "COOLHEADED",
    "SKIM",
    "SWEEPING_BEAM",
    "COMPILE_DRIVER",
    "OVERCLOCK",
    "SEEK",
    "FTL",
})


def _is_basic_strike_or_defend(card_key: str) -> bool:
    return (
        card_key in ("STRIKE", "DEFEND")
        or card_key.startswith("STRIKE_")
        or card_key.startswith("DEFEND_")
    )

# Potion categorization by normalized name
_NEVER_USE_POTIONS = frozenset({
    "FAIRY_IN_A_BOTTLE",
    "DEPRECATED_POTION",
    "FOUL_POTION",
    "POTION_OF_DOOM",
    "ASHWATER",
    "GLOWWATER_POTION",
})

_IMMEDIATE_FREE_POTIONS = frozenset({
    "FRUIT_JUICE",
})

_SCALING_BOSS_ELITE_POTIONS = frozenset({
    "FOCUS_POTION",
    "POTION_OF_CAPACITY",
    "POWER_POTION",
    "BLESSING_OF_THE_FORGE",
    "DEXTERITY_POTION",
    "FYSH_OIL",
    "HEART_OF_IRON",
    "ESSENCE_OF_DARKNESS",
    "MAZALETHS_GIFT",
    "MAZALETH_S_GIFT",
    "LIQUID_BRONZE",
    "STRENGTH_POTION",
    "RADIANT_TINCTURE",
    "CURE_ALL",
    "CLARITY",
    "CLARITY_EXTRACT",
    "POWDERED_DEMISE",
    "POTION_OF_BINDING",
    "OROBIC_ACID",
    "COSMIC_CONCOCTION",
    "SOLDIERS_STEW",
    "SOLDIER_S_STEW",
    "TOUCH_OF_INSANITY",
    "STABLE_SERUM",
    "DROPLET_OF_PRECOGNITION",
    "CRYSTALLINE_EUPHORIA",
    "POT_OF_GHOULS",
    "PRECISION_POTION",
    "ENTROPIC_BREW",
    "DISTILLED_CHAOS",
    "DUPLICATOR",
    "DUPLICATION_POTION",
    "ENERGY_POTION",
    "SWIFT_POTION",
    "SKILL_POTION",
    "ATTACK_POTION",
    "COLORLESS_POTION",
    "LIQUID_MEMORIES",
    "SNECKO_OIL",
})

_DEFENSIVE_POTIONS = frozenset({
    "GHOST_IN_A_JAR",
    "LUCKY_TONIC",
    "BLOCK_POTION",
    "SHIP_IN_A_BOTTLE",
    "FORTIFIER",
    "SHACKLING_POTION",
    "BEETLE_JUICE",
    "WEAK_POTION",
    "POTION_OF_BINDING",
    "FOCUS_POTION",
    "DEXTERITY_POTION",
    "SPEED_POTION",
    "HEART_OF_IRON",
    "FYSH_OIL",
    "BLOOD_POTION",
    "REGEN_POTION",
    "AMBERGRIS",
    "SKILL_POTION",
    "POWER_POTION",
    "ENERGY_POTION",
    "CURE_ALL",
    "RADIANT_TINCTURE",
    "SWIFT_POTION",
    "CLARITY",
    "CLARITY_EXTRACT",
    "ESSENCE_OF_DARKNESS",
    "GAMBLERS_BREW",
    "GAMBLER_S_BREW",
    "BOTTLED_POTENTIAL",
    "DROPLET_OF_PRECOGNITION",
    "TOUCH_OF_INSANITY",
    "STABLE_SERUM",
    "LIQUID_MEMORIES",
    "DISTILLED_CHAOS",
    "SNECKO_OIL",
    "ENTROPIC_BREW",
    "BLESSING_OF_THE_FORGE",
    "DUPLICATOR",
    "DUPLICATION_POTION",
    "LIQUID_BRONZE",
})

_OFFENSIVE_DAMAGE_POTIONS = frozenset({
    "FIRE_POTION",
    "POTION_SHAPED_ROCK",
    "EXPLOSIVE_AMPOULE",
    "EXPLOSIVE_POTION",
})

_OFFENSIVE_UTILITY_POTIONS = frozenset({
    "VULNERABLE_POTION",
    "POTION_OF_BINDING",
    "FLEX_POTION",
    "STRENGTH_POTION",
    "GIGANTIFICATION_POTION",
    "POISON_POTION",
    "ATTACK_POTION",
    "CUNNING_POTION",
    "ESSENCE_OF_DARKNESS",
})

_CHANNEL_RE = re.compile(
    r"channel\s+(?:(\d+)\s+)?(?:a\s+)?(?:\[gold\])?(lightning|frost|dark|plasma|glass)",
    re.IGNORECASE,
)
_DRAW_RE = re.compile(r"draw\s+(\d+)\s+card", re.IGNORECASE)
_WEAK_RE = re.compile(r"apply\s+(?:\d+\s+)?(?:\[gold\])?weak", re.IGNORECASE)
_VULN_RE = re.compile(r"apply\s+(?:\d+\s+)?(?:\[gold\])?vulnerable", re.IGNORECASE)
_EVOKE_RE = re.compile(r"evoke", re.IGNORECASE)
_NEXT_TURN_ENERGY_RE = re.compile(r"next turn,?\s*.*gain\s+.*energy", re.IGNORECASE)
_FOCUS_GAIN_RE = re.compile(r"gain\s+(?:\[[^\]]+\])?(\d+)(?:\[/[^\]]+\])?\s+(?:\[gold\])?focus", re.IGNORECASE)
_FOCUS_LOSE_RE = re.compile(r"lose\s+(?:\[[^\]]+\])?(\d+)(?:\[/[^\]]+\])?\s+(?:\[gold\])?focus", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Text & Key Normalization Helpers
# ---------------------------------------------------------------------------

def _text(val: Any) -> str:
    """Safely extract English string from plain str, bilingual dict, or None."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        for k in ("en", "eng", "english", "text", "name"):
            v = val.get(k)
            if isinstance(v, str) and v:
                return v
        for v in val.values():
            if isinstance(v, str) and v:
                return v
    return str(val)


def _norm_key(raw_id: Any, raw_name: Any = "") -> str:
    """Normalize a card/potion/power identifier to UPPER_SNAKE_CASE."""
    s = _text(raw_id).strip()
    if s:
        if "." in s:
            s = s.split(".")[-1]
        s = s.rstrip("+").strip()
        return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").upper()
    s = _text(raw_name).strip().rstrip("+").strip()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").upper()


def _is_upgraded(card: dict[str, Any]) -> bool:
    if card.get("upgraded"):
        return True
    name = _text(card.get("name", ""))
    return name.rstrip().endswith("+")


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# State Parsing: Powers, Relics, Incoming Damage, Orbs
# ---------------------------------------------------------------------------

def _parse_powers(powers_list: Any) -> dict[str, int]:
    """Return normalized power_key -> amount map."""
    out: dict[str, int] = {}
    if not powers_list:
        return out
    for pw in powers_list:
        if not isinstance(pw, dict):
            continue
        key = _norm_key(pw.get("id", ""), pw.get("name", ""))
        if not key:
            continue
        amt = _safe_int(pw.get("amount"), 1)
        out[key] = out.get(key, 0) + amt
    return out


def _has_power(powers: dict[str, int], *names: str) -> int:
    """Return stack count matching any of the given normalized power prefixes."""
    for n in names:
        if n in powers:
            return powers[n]
        np = n + "_POWER"
        if np in powers:
            return powers[np]
    return 0


def _parse_relics(
    player: dict[str, Any],
) -> tuple[set[str], dict[str, dict[str, int]], dict[str, int]]:
    """Return (relic_keys, relic_vars_by_key, relic_counters_by_key)."""
    relics = player.get("relics") or []
    keys: set[str] = set()
    vars_map: dict[str, dict[str, int]] = {}
    counters: dict[str, int] = {}
    for r in relics:
        if isinstance(r, dict):
            rk = _norm_key(r.get("id", ""), r.get("name", ""))
            if not rk:
                continue
            keys.add(rk)
            rvars_raw = r.get("vars")
            if isinstance(rvars_raw, dict):
                rv: dict[str, int] = {}
                for k, v in rvars_raw.items():
                    rv[str(k).lower()] = _safe_int(v, 0)
                vars_map[rk] = rv
            if r.get("counter") is not None:
                cnt = _safe_int(r.get("counter"), -1)
                if cnt >= 0:
                    counters[rk] = cnt
        elif isinstance(r, str):
            rk = _norm_key(r)
            if rk:
                keys.add(rk)
    return keys, vars_map, counters


def _parse_relic_keys(player: dict[str, Any]) -> set[str]:
    return _parse_relics(player)[0]

def _parse_enemy_intents(enemy: dict[str, Any], intangible: bool = False) -> tuple[int, list[tuple[int, int]]]:
    """Compute exact incoming damage and per-attack (per_hit, hits) tuples for an enemy."""
    intents = enemy.get("intents") or []
    total = 0
    attacks: list[tuple[int, int]] = []
    for it in intents:
        if not isinstance(it, dict):
            continue
        itype = _text(it.get("type", "")).lower()
        has_dmg_field = it.get("total_damage") is not None or it.get("damage") is not None
        if "attack" not in itype and not has_dmg_field:
            continue
        hits = max(1, _safe_int(it.get("hits"), 1))
        if it.get("total_damage") is not None:
            td = max(0, _safe_int(it.get("total_damage"), 0))
            if it.get("damage") is not None:
                per_hit = max(0, _safe_int(it.get("damage"), 0))
            else:
                per_hit = td // hits
            if intangible:
                per_hit = min(per_hit, 1)
                td = per_hit * hits
            if td > 0:
                total += td
                attacks.append((per_hit, hits))
        elif it.get("damage") is not None:
            per_hit = max(0, _safe_int(it.get("damage"), 0))
            if intangible:
                per_hit = min(per_hit, 1)
            td = per_hit * hits
            if td > 0:
                total += td
                attacks.append((per_hit, hits))
    return total, attacks


def _parse_orbs(state: dict[str, Any], player: dict[str, Any], focus: int) -> tuple[tuple[tuple[str, int, int], ...], int]:
    """Extract current orbs as tuple of (type, passive, evoke) and orb_slots."""
    raw_orbs = state.get("orbs") or []
    orbs_list: list[tuple[str, int, int]] = []
    for o in raw_orbs:
        if not isinstance(o, dict):
            continue
        otype = _normalize_orb_type(_text(o.get("type") or o.get("name") or ""))
        if not otype:
            continue
        default_p, default_e = _orb_base_values(otype, focus)
        pv = _safe_int(o.get("passive"), default_p)
        ev = _safe_int(o.get("evoke"), default_e)
        orbs_list.append((otype, pv, ev))

    raw_slots = state.get("orb_slots")
    if raw_slots is not None:
        orb_slots = max(_safe_int(raw_slots, 0), len(orbs_list))
    else:
        char_name = _text(player.get("name", "")).lower()
        is_defect = "defect" in char_name or len(orbs_list) > 0
        if not is_defect:
            # Check hand for orb cards if character name omitted in mock tests
            for c in (state.get("hand") or []):
                desc = _text(c.get("description", "")).lower()
                if "channel" in desc or "orb" in desc or _norm_key(c.get("id", ""), c.get("name", "")) in _CARD_ORB_CHANNELS:
                    is_defect = True
                    break
        orb_slots = max(3, len(orbs_list)) if is_defect else 0

    return tuple(orbs_list), orb_slots


def _normalize_orb_type(raw: str) -> Optional[str]:
    low = raw.strip().lower()
    if "lightning" in low:
        return "Lightning"
    if "frost" in low:
        return "Frost"
    if "dark" in low:
        return "Dark"
    if "plasma" in low:
        return "Plasma"
    if "glass" in low:
        return "Glass"
    return None


def _orb_base_values(orb_type: str, focus: int) -> tuple[int, int]:
    """Return (passive, evoke) for a newly channeled orb at given Focus."""
    if orb_type == "Lightning":
        return max(0, 3 + focus), max(0, 8 + focus)
    if orb_type == "Frost":
        return max(0, 2 + focus), max(0, 5 + focus)
    if orb_type == "Dark":
        return max(0, 6 + focus), max(0, 6 + focus)
    if orb_type == "Plasma":
        return 1, 2
    if orb_type == "Glass":
        return max(0, 4 + focus), max(0, 8 + focus)
    return 0, 0


def _adjust_orbs_for_focus(
    orbs: tuple[tuple[str, int, int], ...], delta_focus: int
) -> tuple[tuple[str, int, int], ...]:
    """Update passive/evoke values of existing orbs after a Focus change."""
    if delta_focus == 0 or not orbs:
        return orbs
    updated = []
    for otype, pv, ev in orbs:
        if otype == "Plasma":
            updated.append((otype, pv, ev))
        elif otype == "Dark":
            # Focus immediately updates Dark's passive growth and stored evoke projection
            updated.append((otype, max(0, pv + delta_focus), max(0, ev + delta_focus)))
        else:
            updated.append((otype, max(0, pv + delta_focus), max(0, ev + delta_focus)))
    return tuple(updated)


# ---------------------------------------------------------------------------
# Compiled Enemy & Card Descriptors (computed once per turn)
# ---------------------------------------------------------------------------

class _EnemyMeta:
    __slots__ = (
        "pos", "orig_index", "name", "hp", "max_hp", "block",
        "inc_dmg", "attacks", "already_weak", "already_vuln",
        "is_minion", "has_thorns", "sharp_hide", "withering_presence",
        "tainted_on_skill", "tainted_on_power", "tainted_on_attack",
        "has_illusion", "has_artifact",
        "plow_amount", "has_infested", "slippery", "has_slow",
        "is_intangible", "has_nemesis", "has_crab_rage", "enrage", "has_back_attack",
        "has_adaptable", "has_painful_stabs", "is_buffing", "strength",
        "is_asleep", "steam_eruption",
    )

    def __init__(
        self,
        pos: int,
        orig_index: int,
        name: str,
        hp: int,
        max_hp: int,
        block: int,
        inc_dmg: int,
        attacks: list[tuple[int, int]],
        already_weak: bool,
        already_vuln: bool,
        is_minion: bool,
        has_thorns: int,
        has_artifact: bool,
        sharp_hide: int = 0,
        withering_presence: int = 0,
        tainted_on_skill: int = 0,
        tainted_on_power: int = 0,
        tainted_on_attack: int = 0,
        has_illusion: bool = False,
        plow_amount: int = 0,
        has_infested: bool = False,
        slippery: int = 0,
        has_slow: bool = False,
        is_intangible: bool = False,
        has_nemesis: bool = False,
        has_crab_rage: bool = False,
        enrage: int = 0,
        has_back_attack: bool = False,
        has_adaptable: bool = False,
        has_painful_stabs: bool = False,
        is_buffing: bool = False,
        strength: int = 0,
        is_asleep: bool = False,
        steam_eruption: int = 0,
    ) -> None:
        self.pos = pos
        self.orig_index = orig_index
        self.name = name
        self.hp = hp
        self.max_hp = max_hp
        self.block = block
        self.inc_dmg = inc_dmg
        self.attacks = attacks
        self.already_weak = already_weak
        self.already_vuln = already_vuln
        self.is_minion = is_minion
        self.has_thorns = has_thorns
        self.sharp_hide = sharp_hide
        self.withering_presence = withering_presence
        self.tainted_on_skill = tainted_on_skill
        self.tainted_on_power = tainted_on_power
        self.tainted_on_attack = tainted_on_attack
        self.has_illusion = has_illusion
        self.has_artifact = has_artifact
        self.plow_amount = plow_amount
        self.has_infested = has_infested
        self.slippery = slippery
        self.has_slow = has_slow
        self.is_intangible = is_intangible
        self.has_nemesis = has_nemesis
        self.has_crab_rage = has_crab_rage
        self.enrage = enrage
        self.has_back_attack = has_back_attack
        self.has_adaptable = has_adaptable
        self.has_painful_stabs = has_painful_stabs
        self.is_buffing = is_buffing
        self.strength = strength
        self.is_asleep = is_asleep
        self.steam_eruption = steam_eruption

class _CardMeta:
    __slots__ = (
        "hand_pos", "card_index", "key", "name", "card_type", "target_type",
        "cost", "is_x_cost", "upgraded", "can_play", "potentially_playable",
        "is_aoe", "is_random_target", "is_exhaust", "is_status_or_curse",
        "is_harmful_status_or_curse", "tainted_affliction", "has_ringing", "has_bound",
        "base_damage", "base_hits", "dmg_by_target",  # pos -> (per_hit, hits)
        "block", "auto_shields", "melter",
        "orb_channels",  # list of (orb_type, count_spec)
        "evoke_front_times", "evoke_all_times", "recursion", "fission", "tesla_coil",
        "focus_perm", "focus_temp", "orb_slots_delta",
        "energy_gain", "energy_next_turn", "double_energy", "sunder_energy", "aggregate_energy",
        "draw_cards", "seek_cards", "compile_driver", "is_reboot",
        "weak_amt", "weak_only_if_attack", "vuln_amt", "str_loss_amt",
        "buffer_gain", "hp_loss_self",
        "is_power", "is_scaling", "scaling_score",
        "free_power_next", "double_power_next", "bullet_time",
        "ends_turn", "is_barrage", "is_claw", "is_genetic", "is_hologram",
        "is_all_for_one", "is_white_noise", "is_retain_hand", "is_darkness",
        "is_self_repair", "self_repair_heal", "is_bulk_up",
        "is_frantic_escape", "is_compact", "is_helix_drill", "is_voltaic",
        "hailstorm_gain", "thunder_gain", "lightning_rod_turns", "status_created",
        "loop_gain", "coolant_gain", "is_echo_form",
        "enchantment", "enchantment_amount", "ench_replay",
        "eot_hand_dmg", "eot_hand_hploss", "is_regret",
        "first_priority", "dedup_sig",
    )

    def __init__(self) -> None:
        self.hand_pos = 0
        self.card_index = 0
        self.key = ""
        self.name = ""
        self.card_type = ""
        self.target_type = "None"
        self.cost = 0
        self.is_x_cost = False
        self.upgraded = False
        self.can_play = False
        self.potentially_playable = False
        self.is_aoe = False
        self.is_random_target = False
        self.is_exhaust = False
        self.is_status_or_curse = False
        self.is_harmful_status_or_curse = False
        self.tainted_affliction = 0
        self.has_ringing = False
        self.has_bound = False
        self.eot_hand_dmg = 0
        self.eot_hand_hploss = 0
        self.is_regret = False
        self.base_damage = 0
        self.base_hits = 1
        self.dmg_by_target: dict[int, tuple[int, int]] = {}
        self.block = 0
        self.auto_shields = False
        self.melter = False
        self.orb_channels: list[tuple[str, Any]] = []
        self.evoke_front_times: Any = 0  # int or "x"
        self.evoke_all_times = 0
        self.recursion = False
        self.fission = False
        self.tesla_coil = 0
        self.focus_perm = 0
        self.focus_temp = 0
        self.orb_slots_delta = 0
        self.energy_gain = 0
        self.energy_next_turn = 0
        self.double_energy = False
        self.sunder_energy = 0
        self.aggregate_energy = 0
        self.draw_cards = 0
        self.seek_cards = 0
        self.compile_driver = False
        self.is_reboot = False
        self.weak_amt = 0
        self.weak_only_if_attack = False
        self.vuln_amt = 0
        self.str_loss_amt = 0
        self.buffer_gain = 0
        self.hp_loss_self = 0
        self.is_power = False
        self.is_scaling = False
        self.scaling_score = 0.0
        self.free_power_next = False
        self.double_power_next = False
        self.bullet_time = False
        self.ends_turn = False
        self.is_barrage = False
        self.is_claw = False
        self.is_genetic = False
        self.is_hologram = False
        self.is_all_for_one = False
        self.is_white_noise = False
        self.is_retain_hand = False
        self.is_darkness = False
        self.is_self_repair = False
        self.self_repair_heal = 0
        self.is_bulk_up = False
        self.is_frantic_escape = False
        self.is_compact = False
        self.is_helix_drill = False
        self.is_voltaic = False
        self.hailstorm_gain = 0
        self.thunder_gain = 0
        self.lightning_rod_turns = 0
        self.status_created = 0
        self.loop_gain = 0
        self.coolant_gain = 0
        self.is_echo_form = False
        self.enchantment = ""
        self.enchantment_amount = 0
        self.ench_replay = 0
        self.first_priority = 0.0
        self.dedup_sig: tuple[Any, ...] = ()

def _compile_card(
    hand_pos: int,
    card: dict[str, Any],
    enemies_meta: list[_EnemyMeta],
    draw_pile_count: int,
    discard_pile_count: int,
    initial_energy: int,
    card_info_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]],
    once_ench_used: Optional[set[tuple[str, bool, str]]] = None,
    has_mummified_hand: bool = False,
) -> _CardMeta:
    cm = _CardMeta()
    cm.hand_pos = hand_pos
    cm.card_index = _safe_int(card.get("index"), hand_pos)
    cm.name = _text(card.get("name", ""))
    cm.key = _norm_key(card.get("id", ""), cm.name)
    cm.card_type = _text(card.get("type", ""))
    cm.target_type = _text(card.get("target_type", "None")) or "None"
    raw_cost = _safe_int(card.get("cost"), 0)
    cm.upgraded = _is_upgraded(card)
    cm.is_x_cost = (raw_cost < 0) or (cm.key in _X_COST_CARDS)
    cm.cost = max(0, raw_cost)
    cm.can_play = bool(card.get("can_play", False))
    cm.is_status_or_curse = cm.card_type in ("Status", "Curse")
    cm.is_harmful_status_or_curse = cm.is_status_or_curse and cm.key in (
        "BURN", "WITHER", "BECKON", "DECAY", "DOUBT", "REGRET", "SHAME", "PAIN",
        "INFECTION", "TOXIC",
    )
    cm.is_power = cm.card_type == "Power"
    cm.is_frantic_escape = cm.key == "FRANTIC_ESCAPE"

    kws = {str(k).lower() for k in (card.get("keywords") or [])}
    cm.is_exhaust = "exhaust" in kws
    star_cost = _safe_int(card.get("star_cost"), 0)
    # Cards marked can_play=False solely because current energy < cost (or X-cost at 0 energy)
    # can become playable in-turn after gaining energy (Dualcast on Plasma, TURBO, Fission, etc.)
    lacks_only_energy = (
        "unplayable" not in kws
        and (not cm.is_status_or_curse or cm.is_frantic_escape)
        and star_cost <= 0
        and (cm.cost > initial_energy or (cm.is_x_cost and initial_energy == 0))
    )
    if cm.key in _ENGINE_STALL_CARDS:
        cm.can_play = False
        cm.potentially_playable = False
    else:
        cm.potentially_playable = cm.can_play or lacks_only_energy
    raw_aff = card.get("affliction", "")
    affliction_txt = _text(raw_aff).lower()
    raw_affs = card.get("afflictions")
    if isinstance(raw_affs, list):
        affliction_txt += " " + " ".join(_text(a).lower() for a in raw_affs)
    if "tainted" in affliction_txt:
        cm.tainted_affliction = max(1, _safe_int(card.get("affliction_amount"), 1))
    if "ringing" in affliction_txt:
        cm.has_ringing = True
    if "bound" in affliction_txt:
        cm.has_bound = True
    stats_raw = card.get("stats") or {}
    stats: dict[str, int] = {}
    if isinstance(stats_raw, dict):
        for k, v in stats_raw.items():
            stats[str(k).lower()] = _safe_int(v, 0)

    if cm.key == "BURN":
        cm.eot_hand_dmg = stats.get("damage", 4 if cm.upgraded else 2)
    elif cm.key == "WITHER":
        cm.eot_hand_dmg = stats.get("damage", 6)
    elif cm.key == "DECAY":
        cm.eot_hand_dmg = stats.get("damage", 2)
    elif cm.key == "INFECTION":
        cm.eot_hand_dmg = stats.get("damage", 3)
    elif cm.key == "TOXIC":
        cm.eot_hand_dmg = stats.get("damage", 5)
    elif cm.key == "BECKON":
        cm.eot_hand_hploss = stats.get("hploss", stats.get("damage", 6))
    elif cm.key == "REGRET":
        cm.is_regret = True
    desc = _text(card.get("description", ""))
    desc_low = desc.lower()

    # Optional external knowledge lookup
    kinfo: dict[str, Any] = {}
    if card_info_fn is not None:
        try:
            res = card_info_fn(card)
            if isinstance(res, dict):
                kinfo = res
        except Exception:
            kinfo = {}

    cm.is_aoe = (
        cm.target_type == "AllEnemies"
        or bool(kinfo.get("is_aoe"))
        or "to all enemies" in desc_low
    )
    cm.is_random_target = (
        cm.target_type == "RandomEnemy"
        or "random enemy" in desc_low
        or "random enemies" in desc_low
    )

    # ---- Damage & Hits ----
    base_dmg = stats.get("calculateddamage", 0)
    if base_dmg <= 0:
        base_dmg = stats.get("damage", 0)
    hits = stats.get("calculatedhits", 0) or stats.get("hitcount", 0) or stats.get("repeat", 0) or 1
    # Note: for cards like Glacier/Chill/Capacitor/Ice Lance, `repeat` is orb count not attack hits
    if cm.card_type != "Attack":
        hits = 1
    elif cm.key in ("ICE_LANCE", "COLD_SNAP", "BALL_LIGHTNING", "REFRACT"):
        hits = stats.get("hitcount", 2 if cm.key == "REFRACT" else 1)
    elif cm.key == "GUNK_UP":
        hits = stats.get("hitcount", 3)
    elif cm.key == "UPROAR":
        hits = stats.get("hitcount", 2)
    elif cm.key == "HELIX_DRILL":
        hits = stats.get("calculatedhits", 0)

    cm.base_damage = max(0, base_dmg)
    cm.base_hits = max(0, hits) if cm.key == "HELIX_DRILL" else max(1, hits)
    # Map damage_by_target to enemy positions
    idx_to_pos = {em.orig_index: em.pos for em in enemies_meta}
    dbt = card.get("damage_by_target") or []
    if isinstance(dbt, list):
        for row in dbt:
            if not isinstance(row, dict):
                continue
            tidx = _safe_int(row.get("target_index"), -1)
            pos = idx_to_pos.get(tidx, tidx if 0 <= tidx < len(enemies_meta) else -1)
            if pos < 0:
                continue
            per_hit = _safe_int(row.get("damage"), cm.base_damage)
            rep = _safe_int(row.get("repeat"), 0)
            tot = _safe_int(row.get("total_damage"), 0)
            if rep > 1:
                cm.dmg_by_target[pos] = (per_hit, rep)
            elif tot > 0 and per_hit > 0 and tot > per_hit:
                cm.dmg_by_target[pos] = (per_hit, max(1, tot // per_hit))
            elif cm.key == "REFRACT":
                cm.dmg_by_target[pos] = (per_hit, max(2, cm.base_hits))
            else:
                cm.dmg_by_target[pos] = (per_hit, max(1, cm.base_hits if cm.key != "BARRAGE" else 1))

    # ---- Block ----
    blk = stats.get("calculatedblock", 0)
    if blk <= 0:
        blk = stats.get("block", 0)
    if cm.key == "STACK" and blk <= 0:
        blk = discard_pile_count + (3 if cm.upgraded else 0)
    cm.block = max(0, blk)
    cm.auto_shields = cm.key == "AUTO_SHIELDS"
    cm.melter = cm.key == "MELTER"

    # ---- Orb Channeling ----
    if cm.key in _CARD_ORB_CHANNELS:
        for otype, spec in _CARD_ORB_CHANNELS[cm.key]:
            if spec == "repeat_or_1":
                cnt = max(1, stats.get("repeat", 1))
            elif spec == "repeat_or_2":
                cnt = max(2, stats.get("repeat", 2))
            elif spec == "repeat_or_3":
                cnt = max(3, stats.get("repeat", 3))
            elif spec == "calculatedchannels":
                if "calculatedchannels" in stats:
                    cnt = max(0, stats["calculatedchannels"])
                else:
                    cnt = max(0, stats.get("repeat", 1))
            else:
                cnt = spec  # int, "enemies", or "x"
            cm.orb_channels.append((otype, cnt))
    elif cm.key == "SPINNER" and cm.upgraded:
        cm.orb_channels.append(("Glass", 1))
    elif kinfo.get("orb_channel"):
        otype = _normalize_orb_type(str(kinfo["orb_channel"]))
        ocnt = max(1, _safe_int(kinfo.get("orb_count"), 1))
        if otype:
            cm.orb_channels.append((otype, ocnt))
    elif desc:
        for m in _CHANNEL_RE.finditer(desc):
            cnt_s, otype_s = m.group(1), m.group(2)
            otype = _normalize_orb_type(otype_s)
            if otype:
                cnt = int(cnt_s) if cnt_s else max(1, stats.get("repeat", 1))
                cm.orb_channels.append((otype, cnt))
    # ---- Orb Evoking / Triggering ----
    if cm.key == "DUALCAST":
        cm.evoke_front_times = 2
    elif cm.key == "QUADCAST":
        cm.evoke_front_times = max(2, stats.get("repeat", 4))
    elif cm.key == "MULTI_CAST":
        cm.evoke_front_times = "x"
        if not cm.upgraded and "x+1" in desc_low:
            cm.upgraded = True
    elif cm.key == "RECURSION":
        cm.recursion = True
    elif cm.key == "FISSION":
        cm.fission = True
        if not cm.upgraded and "evoke" in desc_low:
            cm.upgraded = True
    elif cm.key == "SHATTER":
        cm.evoke_all_times = 2
    elif cm.key == "TESLA_COIL":
        cm.tesla_coil = 2 if cm.upgraded else 1
    elif cm.key == "DARKNESS":
        cm.is_darkness = True

    # ---- Focus & Orb Slots ----
    focus_val = (
        stats.get("focuspower", 0)
        or stats.get("calculatedfocus", 0)
        or stats.get("focus", 0)
    )
    if focus_val <= 0 and desc:
        fm_gain = _FOCUS_GAIN_RE.search(desc)
        if fm_gain:
            focus_val = int(fm_gain.group(1))
    if cm.key == "DEFRAGMENT":
        cm.focus_perm = focus_val if focus_val > 0 else (2 if cm.upgraded else 1)
    elif cm.key == "BIASED_COGNITION":
        cm.focus_perm = focus_val if focus_val > 0 else (5 if cm.upgraded else 4)
    elif cm.key == "CONSUME":
        cm.focus_perm = focus_val if focus_val > 0 else (3 if cm.upgraded else 2)
        cm.orb_slots_delta = -max(1, stats.get("orbslots", 1))
    elif cm.key == "HOTFIX":
        cm.focus_temp = focus_val if focus_val > 0 else (3 if cm.upgraded else 2)
    elif cm.key in ("FOCUSED_STRIKE", "SYNCHRONIZE"):
        cm.focus_temp = focus_val if focus_val > 0 else (2 if cm.upgraded else 1)
    elif cm.key == "HYPERBEAM":
        loss = focus_val
        if loss <= 0 and desc:
            fm_lose = _FOCUS_LOSE_RE.search(desc)
            if fm_lose:
                loss = int(fm_lose.group(1))
        loss = loss if loss > 0 else 3
        cm.focus_perm = -abs(loss)
    elif focus_val > 0 and not cm.is_status_or_curse:
        if "this turn" in desc_low:
            cm.focus_temp = focus_val
        elif "lose" in desc_low and "focus" in desc_low and "gain" not in desc_low:
            cm.focus_temp = -abs(focus_val)
        else:
            cm.focus_perm = focus_val
    if cm.key == "CAPACITOR":
        cm.orb_slots_delta = max(2, stats.get("repeat", 3 if cm.upgraded else 2))
    elif cm.key == "MODDED":
        cm.orb_slots_delta = max(1, stats.get("repeat", 1))
    elif cm.key == "THE_MAGICIAN":
        cm.orb_slots_delta = max(1, stats.get("repeat", 2))
    elif cm.key == "BULK_UP":
        cm.is_bulk_up = True
        cm.orb_slots_delta = -max(1, stats.get("orbslots", 1))
    # ---- Energy Generation ----
    e_stat = stats.get("energy", 0)
    if cm.key == "TURBO":
        cm.energy_gain = e_stat if e_stat > 0 else (3 if cm.upgraded else 2)
    elif cm.key == "SUPERCRITICAL":
        cm.energy_gain = e_stat if e_stat > 0 else (6 if cm.upgraded else 4)
    elif cm.key == "ENERGY_SURGE":
        cm.energy_gain = e_stat if e_stat > 0 else (3 if cm.upgraded else 2)
    elif cm.key == "DOUBLE_ENERGY":
        cm.double_energy = True
    elif cm.key == "SUNDER":
        cm.sunder_energy = e_stat if e_stat > 0 else 3
    elif cm.key == "AGGREGATE":
        div = 3 if cm.upgraded else 4
        cm.aggregate_energy = draw_pile_count // div
    elif cm.key == "SCAVENGE":
        cm.energy_next_turn = e_stat if e_stat > 0 else (3 if cm.upgraded else 2)
    elif cm.key in ("CHARGE_BATTERY", "DELAY", "OUTMANEUVER", "SIDESTEP", "RELAX", "CONVERGENCE", "THE_STAR"):
        cm.energy_next_turn = e_stat if e_stat > 0 else 1
    elif cm.key in ("ADRENALINE", "OFFERING", "BLOODLETTING", "ALIGNMENT", "FUEL", "LUMINESCE", "PRODUCTION", "WISP", "JOY", "THE_EMPEROR", "THE_SUN", "FLAME_IN_THE_DARK", "BIG_BANG", "NEUROSURGE"):
        cm.energy_gain = e_stat if e_stat > 0 else 1
    elif e_stat > 0 and not cm.is_power and not _NEXT_TURN_ENERGY_RE.search(desc):
        if "gain" in desc_low and "energy" in desc_low and "cost" not in desc_low and "lose" not in desc_low:
            cm.energy_gain = e_stat
    # ---- Draw & Tutor ----
    c_stat = stats.get("calculatedcards", 0) or stats.get("cards", 0)
    if cm.key == "SEEK":
        cm.seek_cards = c_stat if c_stat > 0 else (2 if cm.upgraded else 1)
    elif cm.key == "COMPILE_DRIVER":
        cm.compile_driver = True
        cm.draw_cards = c_stat
    elif cm.key == "REBOOT":
        cm.is_reboot = True
        cm.draw_cards = c_stat if c_stat > 0 else (6 if cm.upgraded else 4)
    elif cm.key == "FTL":
        cm.draw_cards = 1
    elif cm.key in ("SKIM", "COOLHEADED", "OVERCLOCK", "SWEEPING_BEAM", "SCRAPE", "ROCKET_PUNCH", "MODDED", "BACKFLIP", "ADRENALINE", "OFFERING", "THE_SUN", "FLAME_IN_THE_DARK", "JOY", "ESCAPE_PLAN", "DRUM_OF_BATTLE"):
        cm.draw_cards = c_stat if c_stat > 0 else 1
    elif c_stat > 0 and "draw" in desc_low and not cm.is_power and "fewer" not in desc_low:
        cm.draw_cards = c_stat
    elif desc:
        dm = _DRAW_RE.search(desc)
        if dm and not cm.is_power and "fewer" not in desc_low and "next turn" not in desc_low:
            cm.draw_cards = int(dm.group(1))

    # ---- Debuffs ----
    cm.weak_amt = stats.get("weakpower", 0) or stats.get("sappingweak", 0)
    if cm.weak_amt <= 0 and _WEAK_RE.search(desc) and not cm.is_status_or_curse:
        cm.weak_amt = 1
    cm.weak_only_if_attack = cm.key == "GO_FOR_THE_EYES"

    cm.vuln_amt = stats.get("vulnerablepower", 0) or stats.get("sappingvulnerable", 0)
    if cm.vuln_amt <= 0 and _VULN_RE.search(desc) and not cm.is_status_or_curse:
        cm.vuln_amt = 1

    cm.str_loss_amt = stats.get("strengthloss", 0)

    # ---- Buffer / Self HP Loss / Special ----
    cm.buffer_gain = stats.get("bufferpower", 0)
    if cm.key == "BUFFER" and cm.buffer_gain <= 0:
        cm.buffer_gain = 2 if cm.upgraded else 1
    cm.hp_loss_self = 0 if cm.eot_hand_hploss > 0 else stats.get("hploss", 0)

    cm.free_power_next = cm.key == "SYNTHESIS"
    cm.double_power_next = cm.key in ("SIGNAL_BOOST", "AMPLIFY")
    cm.bullet_time = cm.key == "BULLET_TIME"
    cm.ends_turn = cm.key in _TURN_ENDING_CARDS
    cm.is_barrage = cm.key == "BARRAGE"
    cm.is_claw = cm.key == "CLAW"
    cm.is_genetic = cm.key == "GENETIC_ALGORITHM"
    cm.is_hologram = cm.key == "HOLOGRAM"
    cm.is_all_for_one = cm.key == "ALL_FOR_ONE"
    cm.is_white_noise = cm.key == "WHITE_NOISE"
    cm.is_retain_hand = cm.key in ("EQUILIBRIUM", "CONVERGENCE")
    cm.is_self_repair = cm.key == "SELF_REPAIR"
    if cm.is_self_repair:
        cm.self_repair_heal = stats.get("selfrepairpower", 0) or stats.get("heal", 0) or (10 if cm.upgraded else 7)
    cm.is_compact = cm.key == "COMPACT"
    cm.is_helix_drill = cm.key == "HELIX_DRILL"
    cm.is_voltaic = cm.key == "VOLTAIC"
    if cm.key == "HAILSTORM":
        cm.hailstorm_gain = stats.get("hailstormpower", 0) or (9 if cm.upgraded else 6)
    elif cm.key == "THUNDER":
        cm.thunder_gain = stats.get("thunderpower", 0) or (11 if cm.upgraded else 8)
    elif cm.key == "LIGHTNING_ROD":
        cm.lightning_rod_turns = stats.get("lightningrodpower", 0) or (3 if cm.upgraded else 2)
    elif cm.key == "LOOP":
        cm.loop_gain = stats.get("looppower", 0) or (2 if cm.upgraded else 1)
    elif cm.key == "COOLANT":
        cm.coolant_gain = stats.get("coolantpower", 0) or (3 if cm.upgraded else 2)
    elif cm.key == "ECHO_FORM":
        cm.is_echo_form = True
    # ---- Enchantments ----
    raw_ench = card.get("enchantment")
    if raw_ench:
        cm.enchantment = _norm_key(raw_ench)
        cm.enchantment_amount = _safe_int(card.get("enchantment_amount"), 0)
        e_amt = max(1, cm.enchantment_amount) if cm.enchantment_amount > 0 else 1
        used_sig = (cm.key, cm.upgraded, cm.enchantment)
        already_used = once_ench_used is not None and used_sig in once_ench_used
        if cm.enchantment == "SPIRAL":
            cm.ench_replay += e_amt
        elif cm.enchantment == "GLAM":
            if not already_used:
                cm.ench_replay += 1
        elif cm.enchantment == "SOWN":
            if not already_used:
                cm.energy_gain += e_amt
        elif cm.enchantment == "SWIFT":
            if not already_used:
                cm.draw_cards += e_amt
        elif cm.enchantment == "INKY":
            cm.weak_amt = max(cm.weak_amt, e_amt)
            cm.weak_only_if_attack = False
        elif cm.enchantment == "CORRUPTED":
            if cm.hp_loss_self < 2:
                cm.hp_loss_self += 2
            # Apply +50% dmg/block only when engine preview hasn't already baked it in
            if not dbt and "calculateddamage" not in stats and cm.base_damage > 0:
                cm.base_damage = int(math.floor(cm.base_damage * 1.5))
            if (
                "calculatedblock" not in stats
                and cm.block > 0
                and not _text(card.get("id", "")).startswith("CARD.")
            ):
                cm.block = int(math.floor(cm.block * 1.5))
        elif cm.enchantment == "GOOPY":
            cm.is_exhaust = True
    if cm.key in ("BOOST_AWAY", "GUNK_UP", "TURBO", "OVERCLOCK"):
        cm.status_created = 1
    elif cm.key == "FIGHT_THROUGH":
        cm.status_created = 2
    if cm.key in _SCALING_POWER_VALUES:
        cm.is_scaling = True
        cm.scaling_score = _SCALING_POWER_VALUES[cm.key]
        if cm.upgraded:
            cm.scaling_score += 20.0
    elif (cm.is_power or bool(kinfo.get("is_scaling"))) and cm.key not in ("SIGNAL_BOOST", "AMPLIFY"):
        cm.is_scaling = True
        tier = float(kinfo.get("tier", 5.5) or 5.5)
        cm.scaling_score = 95.0 + tier * 10.0

    # ---- Tie-breaking first-action priority ----
    # Prefer info/setup actions first so re-planning sees drawn cards & updated buffs
    prio = 0.0
    if cm.seek_cards > 0:
        prio += 150.0
    elif cm.key in _INFO_DRAW_CARDS:
        prio += 110.0 + cm.draw_cards * 5.0
    elif cm.draw_cards > 0 and not cm.is_reboot:
        prio += 70.0 + cm.draw_cards * 5.0
    if cm.is_white_noise:
        prio += 65.0
    if cm.energy_gain > 0 or cm.double_energy or cm.aggregate_energy > 0 or cm.fission:
        prio += 60.0
    if cm.free_power_next or cm.double_power_next:
        prio += 80.0
    if cm.focus_perm > 0 or cm.focus_temp > 0 or cm.orb_slots_delta > 0:
        prio += 55.0
    if cm.is_scaling:
        prio += 40.0
    if has_mummified_hand and cm.is_power:
        prio += 95.0
    if cm.vuln_amt > 0 or cm.weak_amt > 0:
        prio += 35.0
    if cm.auto_shields:
        prio += 50.0
    if cm.is_frantic_escape:
        prio += 120.0
    if cm.is_compact:
        prio += 55.0
    if cm.is_reboot:
        prio += 20.0 if initial_energy >= 2 else -80.0
    elif cm.ends_turn:
        prio -= 80.0
    if any(em.hp > 0 and em.has_slow for em in enemies_meta) and cm.card_type != "Attack":
        prio += 15.0 + (5.0 if cm.cost == 0 else 0.0)
    cm.first_priority = prio
    # Deduplication signature for identical cards in hand
    dbt_sig = tuple(sorted(cm.dmg_by_target.items()))
    cm.dedup_sig = (
        cm.key, cm.cost, cm.target_type, cm.upgraded, cm.base_damage,
        cm.base_hits, cm.block, dbt_sig, cm.can_play,
        cm.potentially_playable, cm.tainted_affliction, cm.has_ringing, cm.has_bound,
        cm.enchantment, cm.enchantment_amount, cm.ench_replay,
    )

    return cm


# ---------------------------------------------------------------------------
# Simulation State & Mechanics
# ---------------------------------------------------------------------------

class _SimState:
    __slots__ = (
        "rem_energy",
        "energy_spent",
        "block",
        "hp_lost_self",
        "tainted_added",
        "focus",
        "orb_slots",
        "orbs",
        "enemies",
        "played_mask",
        "cards_played",
        "turn_ended",
        "bound_played",
        "hand_cleared",
        "survival_draw_val",
        "buffer",
        "free_power_next",
        "double_power_next",
        "double_next_card",
        "echo_remaining",
        "echo_form_stacks",
        "loop_stacks",
        "coolant_stacks",
        "attacks_played_turn",
        "skills_played_turn",
        "tuning_fork_counter",
        "pen_nib_counter",
        "vambrace_available",
        "permafrost_available",
        "str_gained",
        "dex_gained",
        "energy_next_turn_gained",
        "triple_next_attack",
        "bullet_time",
        "electrodynamics",
        "storm_stacks",
        "thunder_stacks",
        "consuming_shadow",
        "hailstorm_dmg",
        "subroutine_stacks",
        "smokestack_dmg",
        "trash_to_treasure_stacks",
        "lightning_channeled",
        "frantic_escapes_played",
        "back_attack_pos",
        "score_bonus",
        "setup_bonus",
        "frost_focus_power_bonus",
        "random_evoke_dmg",
        "self_repair_heal",
        "genetic_scaled",
        "first_action",
        "first_priority",
    )

    def __init__(
        self,
        rem_energy: int,
        energy_spent: int,
        block: int,
        hp_lost_self: int,
        focus: int,
        orb_slots: int,
        orbs: tuple[tuple[str, int, int], ...],
        enemies: tuple[tuple[int, int, int, bool, bool, int, bool], ...],
        played_mask: int,
        cards_played: int,
        turn_ended: bool,
        buffer: int,
        free_power_next: bool,
        double_power_next: bool,
        double_next_card: int,
        triple_next_attack: bool,
        bullet_time: bool,
        electrodynamics: bool,
        storm_stacks: int,
        thunder_stacks: int,
        consuming_shadow: bool,
        score_bonus: float,
        setup_bonus: float,
        frost_focus_power_bonus: float,
        random_evoke_dmg: float,
        self_repair_heal: int,
        genetic_scaled: int,
        first_action: Optional[tuple[str, dict[str, Any]]],
        first_priority: float,
        tainted_added: int = 0,
        hailstorm_dmg: int = 0,
        subroutine_stacks: int = 0,
        smokestack_dmg: int = 0,
        trash_to_treasure_stacks: int = 0,
        lightning_channeled: int = 0,
        frantic_escapes_played: int = 0,
        back_attack_pos: int = -1,
        bound_played: bool = False,
        hand_cleared: bool = False,
        survival_draw_val: float = 0.0,
        echo_remaining: int = 0,
        echo_form_stacks: int = 0,
        loop_stacks: int = 0,
        coolant_stacks: int = 0,
        attacks_played_turn: int = 0,
        skills_played_turn: int = 0,
        tuning_fork_counter: int = 0,
        pen_nib_counter: int = -1,
        vambrace_available: bool = False,
        permafrost_available: bool = False,
        str_gained: int = 0,
        dex_gained: int = 0,
        energy_next_turn_gained: int = 0,
    ) -> None:
        self.rem_energy = rem_energy
        self.energy_spent = energy_spent
        self.block = block
        self.hp_lost_self = hp_lost_self
        self.tainted_added = tainted_added
        self.focus = focus
        self.orb_slots = orb_slots
        self.orbs = orbs
        # enemies[pos] = (hp, block, str_loss, weak_applied_this_turn, vuln_applied_this_turn, slippery, is_intangible)
        self.enemies = enemies
        self.played_mask = played_mask
        self.cards_played = cards_played
        self.turn_ended = turn_ended
        self.bound_played = bound_played
        self.hand_cleared = hand_cleared
        self.survival_draw_val = survival_draw_val
        self.buffer = buffer
        self.free_power_next = free_power_next
        self.double_power_next = double_power_next
        self.double_next_card = int(double_next_card)
        self.echo_remaining = echo_remaining
        self.echo_form_stacks = echo_form_stacks
        self.loop_stacks = loop_stacks
        self.coolant_stacks = coolant_stacks
        self.attacks_played_turn = attacks_played_turn
        self.skills_played_turn = skills_played_turn
        self.tuning_fork_counter = tuning_fork_counter
        self.pen_nib_counter = pen_nib_counter
        self.vambrace_available = vambrace_available
        self.permafrost_available = permafrost_available
        self.str_gained = str_gained
        self.dex_gained = dex_gained
        self.energy_next_turn_gained = energy_next_turn_gained
        self.triple_next_attack = triple_next_attack
        self.bullet_time = bullet_time
        self.electrodynamics = electrodynamics
        self.storm_stacks = storm_stacks
        self.thunder_stacks = thunder_stacks
        self.consuming_shadow = consuming_shadow
        self.hailstorm_dmg = hailstorm_dmg
        self.subroutine_stacks = subroutine_stacks
        self.smokestack_dmg = smokestack_dmg
        self.trash_to_treasure_stacks = trash_to_treasure_stacks
        self.lightning_channeled = lightning_channeled
        self.frantic_escapes_played = frantic_escapes_played
        self.back_attack_pos = back_attack_pos
        self.score_bonus = score_bonus
        self.setup_bonus = setup_bonus
        self.frost_focus_power_bonus = frost_focus_power_bonus
        self.random_evoke_dmg = random_evoke_dmg
        self.self_repair_heal = self_repair_heal
        self.genetic_scaled = genetic_scaled
        self.first_action = first_action
        self.first_priority = first_priority

def _apply_damage_to_enemy(
    enemies: list[list[Any]], pos: int, dmg: int, remove_block_first: bool = False
) -> bool:
    """Apply `dmg` to enemy at `pos`. Returns True if this hit killed the enemy."""
    if dmg <= 0 or pos < 0 or pos >= len(enemies):
        return False
    e = enemies[pos]
    if e[0] <= 0:
        return False
    if remove_block_first:
        e[1] = 0
    if len(e) > 6 and e[6]:
        dmg = min(dmg, 1)
    elif len(e) > 5 and e[5] > 0:
        dmg = 1
        e[5] -= 1
    if e[1] >= dmg:
        e[1] -= dmg
        return False
    rem = dmg - e[1]
    e[1] = 0
    e[0] = max(0, e[0] - rem)
    return e[0] == 0

def _apply_self_damage(
    dmg: int,
    block: int,
    buffer: int,
    hp_lost_self: int,
    intangible: bool,
    tungsten_rod: int = 0,
) -> tuple[int, int, int]:
    """Apply immediate retaliation damage (Thorns / Sharp Hide) against block -> buffer -> HP."""
    if dmg <= 0:
        return block, buffer, hp_lost_self
    if intangible:
        dmg = min(dmg, 1)
    if block >= dmg:
        block -= dmg
    else:
        rem = dmg - block
        block = 0
        eff_loss = max(0, rem - tungsten_rod)
        if eff_loss > 0:
            if buffer > 0:
                buffer -= 1
            else:
                hp_lost_self += eff_loss
    return block, buffer, hp_lost_self

def _apply_evoke_effect(
    orb: tuple[str, int, int],
    enemies: list[list[Any]],
    electrodynamics: bool,
    thunder_stacks: int,
    block: int,
    energy: int,
    random_dmg: float,
) -> tuple[int, int, float]:
    """Simulate evoking a single orb. Returns updated (block, energy, random_dmg)."""
    otype, _pv, ev = orb
    if otype == "Frost":
        block += max(0, ev)
    elif otype == "Plasma":
        energy += ev if ev > 0 else 2
    elif otype == "Glass":
        if ev > 0:
            for pos in range(len(enemies)):
                if enemies[pos][0] > 0:
                    _apply_damage_to_enemy(enemies, pos, ev)
    elif otype == "Dark":
        if ev > 0:
            # Targets alive enemy with lowest HP
            best_pos = -1
            best_hp = 10**9
            for pos, e in enumerate(enemies):
                if e[0] > 0 and e[0] < best_hp:
                    best_hp = e[0]
                    best_pos = pos
            if best_pos >= 0:
                _apply_damage_to_enemy(enemies, best_pos, ev)
    elif otype == "Lightning":
        # Lightning evoke and Thunder trigger are separate damage hits (each peels 1 Slippery!)
        hits_to_deal: list[int] = []
        if ev > 0:
            hits_to_deal.append(ev)
        if thunder_stacks > 0:
            hits_to_deal.append(thunder_stacks)
        for dmg in hits_to_deal:
            alive_positions = [pos for pos, e in enumerate(enemies) if e[0] > 0]
            if electrodynamics:
                for pos in alive_positions:
                    _apply_damage_to_enemy(enemies, pos, dmg)
            elif len(alive_positions) == 1:
                _apply_damage_to_enemy(enemies, alive_positions[0], dmg)
            elif len(alive_positions) > 1:
                # Conservative (0.7x) valuation for random multi-target Lightning
                # so deterministic lethal/block beats lucky Lightning hopes
                eff_rand = min(dmg, 1) if all(len(enemies[p]) > 6 and enemies[p][6] for p in alive_positions) else dmg
                random_dmg += 0.7 * float(eff_rand)
    return block, energy, random_dmg


def _channel_orb(
    otype: str,
    orbs_list: list[tuple[str, int, int]],
    orb_slots: int,
    focus: int,
    enemies: list[list[Any]],
    electrodynamics: bool,
    thunder_stacks: int,
    block: int,
    energy: int,
    random_dmg: float,
) -> tuple[int, int, float]:
    """Channel one orb, evoking front orb if slots full."""
    if orb_slots <= 0:
        return block, energy, random_dmg
    if len(orbs_list) >= orb_slots and orbs_list:
        front = orbs_list.pop(0)
        block, energy, random_dmg = _apply_evoke_effect(
            front, enemies, electrodynamics, thunder_stacks, block, energy, random_dmg
        )
    pv, ev = _orb_base_values(otype, focus)
    orbs_list.append((otype, pv, ev))
    return block, energy, random_dmg


def _calc_unblocked_damage_detail(
    enemies_sim: tuple[tuple[Any, ...], ...] | list[list[Any]],
    enemies_meta: list[_EnemyMeta],
    total_block: int,
    buffer: int,
    intangible: bool,
    tainted_added: int = 0,
    has_orichalcum: bool = False,
    init_back_pos: int = -1,
    cur_back_pos: int = -1,
    eot_hits: Optional[list[int]] = None,
    eot_hploss_hits: Optional[list[int]] = None,
    tungsten_rod: int = 0,
) -> tuple[int, int, int, int]:
    """Return (unblocked_hp_loss, total_raw_incoming, painful_unblocked_hits, rem_buffer).

    Resolves blockable end-of-turn hand damage (Burn / Wither / Decay / Infection / Toxic) first
    against Block then Buffer (matching STS2 turn-end timing before enemy attacks),
    then unblockable hand HP loss (Beckon / Regret), then enemy attack hits (excluding
    enemies stunned via Plow threshold crossing), with Tungsten Rod reduction per hit.
    """
    # Gather every individual incoming hit from surviving non-stunned enemies: (damage, is_painful_attack)
    hit_damages: list[tuple[int, bool]] = []
    raw_total = 0
    if init_back_pos >= 0 and cur_back_pos >= 0:
        alive_count = 0
        for es in enemies_sim:
            if es[0] > 0:
                alive_count += 1
        surrounded_active = alive_count >= 2
    else:
        surrounded_active = False
    for pos, em in enumerate(enemies_meta):
        es = enemies_sim[pos]
        if es[0] <= 0:
            continue
        # Plow (Ceremonial Beast): pushing HP <= plow_amount immediately stuns it (0 attack dmg!)
        if em.plow_amount > 0 and em.hp > em.plow_amount and es[0] <= em.plow_amount:
            continue
        if em.attacks:
            str_loss = es[2]
            newly_weak = es[3] and not em.already_weak
            was_back = init_back_pos == pos
            is_back = surrounded_active and cur_back_pos == pos
            for per_hit, hits in em.attacks:
                base_per_hit = ((2 * per_hit + 2) // 3) if (was_back and not intangible) else per_hit
                eff = max(0, base_per_hit - str_loss)
                if newly_weak:
                    eff = int(math.floor(eff * 0.75))
                if tainted_added > 0:
                    eff += tainted_added
                if is_back:
                    eff = (eff * 3) // 2
                if intangible:
                    eff = min(eff, 1)
                if eff > 0:
                    raw_total += eff * hits
                    for _ in range(hits):
                        hit_damages.append((eff, em.has_painful_stabs))

    norm_eot: list[int] = []
    if eot_hits:
        for dmg in eot_hits:
            eff = min(dmg, 1) if intangible else dmg
            if eff > 0:
                raw_total += eff
                norm_eot.append(eff)

    norm_hploss: list[int] = []
    if eot_hploss_hits:
        for dmg in eot_hploss_hits:
            eff = min(dmg, 1) if intangible else dmg
            if eff > 0:
                raw_total += eff
                norm_hploss.append(eff)

    rem_buffer = max(0, buffer)
    if not hit_damages and not norm_eot and not norm_hploss:
        return 0, 0, 0, rem_buffer

    if has_orichalcum and total_block == 0:
        total_block += 6
    rem_block = max(0, total_block)
    unblocked_dmg = 0

    # 1. End-of-turn hand damage (Burn / Wither / Decay / Infection / Toxic) fires BEFORE enemy attacks
    # and can consume Block or pop Buffer before big boss swings!
    for hd in norm_eot:
        if rem_block >= hd:
            rem_block -= hd
        else:
            rem = hd - rem_block
            rem_block = 0
            eff_loss = max(0, rem - tungsten_rod)
            if eff_loss > 0:
                if rem_buffer > 0:
                    rem_buffer -= 1
                else:
                    unblocked_dmg += eff_loss

    # 2. Unblockable end-of-turn HP loss (Beckon / Regret) fires at end of player turn
    for hd in norm_hploss:
        eff_loss = max(0, hd - tungsten_rod)
        if eff_loss > 0:
            if rem_buffer > 0:
                rem_buffer -= 1
            else:
                unblocked_dmg += eff_loss

    # 3. Enemy attack hits resolve against remaining Block then Tungsten Rod then remaining Buffer
    unblocked_hits: list[tuple[int, bool]] = []
    for hd, is_painful in hit_damages:
        if rem_block >= hd:
            rem_block -= hd
        else:
            eff_loss = max(0, (hd - rem_block) - tungsten_rod)
            rem_block = 0
            if eff_loss > 0:
                unblocked_hits.append((eff_loss, is_painful))

    if unblocked_hits and rem_buffer > 0:
        # Buffer negates the FIRST unblocked incoming attack hit(s) in order (matches STS2!)
        absorbed = min(rem_buffer, len(unblocked_hits))
        unblocked_hits = unblocked_hits[absorbed:]
        rem_buffer -= absorbed
    unblocked_dmg += sum(h[0] for h in unblocked_hits)
    painful_unblocked = sum(1 for h in unblocked_hits if h[1])
    return unblocked_dmg, raw_total, painful_unblocked, rem_buffer


def _calc_unblocked_damage(
    enemies_sim: tuple[tuple[Any, ...], ...] | list[list[Any]],
    enemies_meta: list[_EnemyMeta],
    total_block: int,
    buffer: int,
    intangible: bool,
    tainted_added: int = 0,
    has_orichalcum: bool = False,
    init_back_pos: int = -1,
    cur_back_pos: int = -1,
    eot_hits: Optional[list[int]] = None,
    eot_hploss_hits: Optional[list[int]] = None,
    tungsten_rod: int = 0,
) -> tuple[int, int, int]:
    unblocked_dmg, raw_total, painful_unblocked, _ = _calc_unblocked_damage_detail(
        enemies_sim, enemies_meta, total_block, buffer, intangible,
        tainted_added=tainted_added,
        has_orichalcum=has_orichalcum,
        init_back_pos=init_back_pos,
        cur_back_pos=cur_back_pos,
        eot_hits=eot_hits,
        eot_hploss_hits=eot_hploss_hits,
        tungsten_rod=tungsten_rod,
    )
    return unblocked_dmg, raw_total, painful_unblocked


def _collect_eot_hand_effects(
    s: _SimState,
    enemies: list[list[Any]],
    ctx: _TurnContext,
) -> tuple[list[int], list[int], int]:
    """Return (eot_hits, eot_hploss_hits, new_withers) at end of turn."""
    eot_hits: list[int] = []
    eot_hploss_hits: list[int] = []
    if not s.hand_cleared and ctx.eot_dmg_cards:
        for cm in ctx.eot_dmg_cards:
            if (s.played_mask & (1 << cm.hand_pos)) == 0:
                if cm.eot_hand_dmg > 0:
                    eot_hits.append(cm.eot_hand_dmg)
                if cm.eot_hand_hploss > 0:
                    eot_hploss_hits.append(cm.eot_hand_hploss)
                if cm.is_regret:
                    eot_hploss_hits.append(max(1, ctx.hand_size - s.cards_played))
    new_withers = 0
    if ctx.withering_threshold > 0:
        withering_alive = any(
            em.withering_presence > 0 and enemies[pos][0] > 0
            for pos, em in enumerate(ctx.enemies_meta)
        )
        if withering_alive:
            new_withers = (
                (ctx.combat_cards_played + s.cards_played) // ctx.withering_threshold
                - (ctx.combat_cards_played // ctx.withering_threshold)
            )
            for _ in range(max(0, new_withers)):
                eot_hits.append(ctx.wither_est_dmg)
    return eot_hits, eot_hploss_hits, max(0, new_withers)
# ---------------------------------------------------------------------------
# Terminal & Heuristic State Evaluation
# ---------------------------------------------------------------------------

class _TurnContext:
    __slots__ = (
        "player_hp", "player_max_hp", "room_type", "round_num", "act",
        "fight_mult", "round_mult", "intangible", "has_artifact",
        "passive_block_extra", "has_orichalcum", "has_cables", "retains_block",
        "draw_pile_count", "discard_pile_count", "hand_size",
        "enemies_meta", "focus_target_pos", "total_init_enemy_hp",
        "real_card_mask", "harmful_status_curse_mask", "status_card_mask",
        "basic_sd_mask", "info_draw_mask", "bound_mask", "cost_gt0_mask",
        "ringing_active", "max_search_depth",
        "sandpit_amount", "has_non_minion_init", "has_adaptable_init", "has_infested_init",
        "is_surrounded", "init_back_attack_pos",
        "deck_power_count", "prev_cards_played", "prev_attacks_played", "prev_skills_played",
        "combat_cards_played", "eot_dmg_cards",
        "withering_threshold", "wither_est_dmg", "withering_safe_turn",
        "init_focus", "init_buffer", "init_orb_slots", "init_echo_form_stacks", "init_loop_stacks", "init_coolant_stacks",
        "tungsten_rod", "has_ice_cream", "has_mummified_hand", "has_art_of_war",
        "sturdy_clamp_block", "parrying_shield_block", "parrying_shield_dmg",
        "has_ornamental_fan", "fan_cards", "fan_block",
        "has_kunai", "kunai_cards", "kunai_dex",
        "has_shuriken", "shuriken_cards", "shuriken_str",
        "has_letter_opener", "letter_opener_cards", "letter_opener_dmg",
        "has_tuning_fork", "tuning_fork_cards", "tuning_fork_block",
        "has_permafrost", "permafrost_block",
        "has_pen_nib", "pen_nib_ready",
        "has_vambrace", "vambrace_preview_active",
        "enemy_hp_weights", "enemy_blk_weights", "enemy_kill_bonuses", "enemy_glass_weights",
        "crab_init", "non_minion_positions",
        "has_any_intangible", "has_any_tainted", "has_any_enrage",
        "has_any_sharp_hide", "has_any_thorns_or_sharp_hide",
    )
    def __init__(self) -> None:
        self.player_hp = 1
        self.player_max_hp = 1
        self.room_type = "Monster"
        self.round_num = 1
        self.act = 1
        self.fight_mult = 1.0
        self.round_mult = 1.0
        self.intangible = False
        self.has_artifact = False
        self.passive_block_extra = 0
        self.has_orichalcum = False
        self.has_cables = False
        self.retains_block = False
        self.draw_pile_count = 0
        self.discard_pile_count = 0
        self.hand_size = 0
        self.enemies_meta: list[_EnemyMeta] = []
        self.focus_target_pos = 0
        self.total_init_enemy_hp = 1
        self.real_card_mask = 0
        self.harmful_status_curse_mask = 0
        self.status_card_mask = 0
        self.basic_sd_mask = 0
        self.info_draw_mask = 0
        self.bound_mask = 0
        self.cost_gt0_mask = 0
        self.ringing_active = False
        self.max_search_depth = MAX_SEARCH_DEPTH
        self.sandpit_amount = 0
        self.has_non_minion_init = False
        self.has_adaptable_init = False
        self.has_infested_init = False
        self.is_surrounded = False
        self.init_back_attack_pos = -1
        self.deck_power_count = 0
        self.prev_cards_played = 0
        self.prev_attacks_played = 0
        self.prev_skills_played = 0
        self.combat_cards_played = 0
        self.eot_dmg_cards: list[_CardMeta] = []
        self.withering_threshold = 0
        self.wither_est_dmg = 6
        self.withering_safe_turn = False
        self.init_focus = 0
        self.init_buffer = 0
        self.init_orb_slots = 0
        self.init_echo_form_stacks = 0
        self.init_loop_stacks = 0
        self.init_coolant_stacks = 0
        self.tungsten_rod = 0
        self.has_ice_cream = False
        self.has_mummified_hand = False
        self.has_art_of_war = False
        self.sturdy_clamp_block = 0
        self.parrying_shield_block = 0
        self.parrying_shield_dmg = 0
        self.has_ornamental_fan = False
        self.fan_cards = 3
        self.fan_block = 4
        self.has_kunai = False
        self.kunai_cards = 3
        self.kunai_dex = 1
        self.has_shuriken = False
        self.shuriken_cards = 3
        self.shuriken_str = 1
        self.has_letter_opener = False
        self.letter_opener_cards = 3
        self.letter_opener_dmg = 5
        self.has_tuning_fork = False
        self.tuning_fork_cards = 10
        self.tuning_fork_block = 7
        self.has_permafrost = False
        self.permafrost_block = 6
        self.has_pen_nib = False
        self.pen_nib_ready = False
        self.has_vambrace = False
        self.vambrace_preview_active = False
        self.enemy_hp_weights: list[float] = []
        self.enemy_blk_weights: list[float] = []
        self.enemy_kill_bonuses: list[float] = []
        self.enemy_glass_weights: list[float] = []
        self.crab_init: list[int] = []
        self.non_minion_positions: list[int] = []
        self.has_any_intangible = False
        self.has_any_tainted = False
        self.has_any_enrage = False
        self.has_any_sharp_hide = False
        self.has_any_thorns_or_sharp_hide = False

def _simulate_eot(
    s: _SimState, ctx: _TurnContext
) -> tuple[list[list[Any]], list[tuple[str, int, int]], int, float]:
    """Simulate end-of-turn passive block, orb passives, Hailstorm, Consuming Shadow, and Parrying Shield."""
    enemies = [list(e) for e in s.enemies]
    orbs = list(s.orbs)
    end_block = s.block
    random_dmg = s.random_evoke_dmg

    # 1. End-of-turn passive block (Frost + Cables + Plating/Metallicize + Orichalcum)
    if ctx.has_orichalcum and end_block == 0:
        end_block += 6
    end_block += ctx.passive_block_extra

    frost_passive = 0
    for idx, (otype, pv, _ev) in enumerate(orbs):
        if otype == "Frost":
            frost_passive += pv
            if idx == 0 and ctx.has_cables:
                frost_passive += pv
    end_block += frost_passive

    # 2. End-of-turn passive orb damage (fires BEFORE enemies attack!)
    for idx, (otype, pv, _ev) in enumerate(orbs):
        reps = 2 if (idx == 0 and ctx.has_cables) else 1
        if otype == "Glass" and pv > 0:
            for _ in range(reps):
                for pos in range(len(enemies)):
                    if enemies[pos][0] > 0:
                        _apply_damage_to_enemy(enemies, pos, pv)
        elif otype == "Lightning" and pv > 0:
            for _ in range(reps):
                alive_pos = [pos for pos, e in enumerate(enemies) if e[0] > 0]
                if s.electrodynamics:
                    for pos in alive_pos:
                        _apply_damage_to_enemy(enemies, pos, pv)
                elif len(alive_pos) == 1:
                    _apply_damage_to_enemy(enemies, alive_pos[0], pv)
                elif len(alive_pos) > 1:
                    # NEVER treat random multi-target Lightning passive as deterministic lethal
                    # when 2+ enemies are alive (unless Electrodynamics makes it hit all enemies).
                    eff_rand = min(pv, 1) if (ctx.has_any_intangible and all(enemies[p][6] for p in alive_pos)) else pv
                    random_dmg += 0.7 * float(eff_rand)

    # Hailstorm: at end of turn, if you have Frost, deal AoE damage to ALL enemies
    if s.hailstorm_dmg > 0 and any(o[0] == "Frost" for o in orbs):
        for pos in range(len(enemies)):
            if enemies[pos][0] > 0:
                _apply_damage_to_enemy(enemies, pos, s.hailstorm_dmg)

    # Consuming Shadow evokes leftmost/front orb at end of turn
    if s.consuming_shadow and orbs:
        left_orb = orbs.pop(0)
        end_block, _, random_dmg = _apply_evoke_effect(
            left_orb, enemies, s.electrodynamics, s.thunder_stacks,
            end_block, s.rem_energy, random_dmg,
        )

    # Parrying Shield: if ending turn with >= N Block, deal damage to a random enemy
    if ctx.parrying_shield_block > 0 and ctx.parrying_shield_dmg > 0 and end_block >= ctx.parrying_shield_block:
        alive_pos = [pos for pos, e in enumerate(enemies) if e[0] > 0]
        if len(alive_pos) == 1:
            _apply_damage_to_enemy(enemies, alive_pos[0], ctx.parrying_shield_dmg)
        elif len(alive_pos) > 1:
            eff_ps = (
                min(ctx.parrying_shield_dmg, 1)
                if (ctx.has_any_intangible and all(enemies[p][6] for p in alive_pos))
                else ctx.parrying_shield_dmg
            )
            random_dmg += 0.7 * float(eff_ps)

    return enemies, orbs, end_block, random_dmg


def _score_terminal_state(s: _SimState, ctx: _TurnContext) -> float:
    """Evaluate a simulated end-of-turn state."""
    enemies, orbs, end_block, random_dmg = _simulate_eot(s, ctx)

    # 3. Check Combat Lethal (all enemies dead, or all leaders dead leaving only Minions!)
    # Exclude Adaptable (Test Subject revives) and Infested (Phrog Parasite summons Wrigglers!)
    alive_count = 0
    for e in enemies:
        if e[0] > 0:
            alive_count += 1
    all_non_minions_dead = False
    if ctx.has_non_minion_init:
        all_non_minions_dead = True
        for pos in ctx.non_minion_positions:
            if enemies[pos][0] > 0:
                all_non_minions_dead = False
                break
    if (alive_count == 0 or all_non_minions_dead) and not ctx.has_adaptable_init and not ctx.has_infested_init:
        if s.hp_lost_self >= ctx.player_hp:
            return -200000.0 - 100.0 * s.hp_lost_self
        # Massive lethal priority; prefer least HP lost, then Self Repair / Genetic Algorithm
        missing_hp = max(0, ctx.player_max_hp - ctx.player_hp)
        heal_bonus = min(missing_hp, s.self_repair_heal) * 60.0
        gen_bonus = s.genetic_scaled * 150.0
        return (
            1000000.0
            - s.hp_lost_self * 200.0
            - s.energy_spent * 1.0
            + heal_bonus
            + gen_bonus
        )

    score = 0.0

    # 4. Enemy Kills, Damage Dealt, Minion/Plow/Slippery/CrabRage Mechanics
    hp_weights = ctx.enemy_hp_weights
    blk_weights = ctx.enemy_blk_weights
    kill_bonuses = ctx.enemy_kill_bonuses
    for pos, em in enumerate(ctx.enemies_meta):
        if em.hp <= 0:
            continue
        e_sim = enemies[pos]
        cur_hp, cur_blk = e_sim[0], e_sim[1]
        if cur_hp < em.hp:
            score += hp_weights[pos] * (em.hp - cur_hp)
        if cur_blk < em.block:
            score += blk_weights[pos] * (em.block - cur_blk)
        if cur_hp <= 0:
            score += kill_bonuses[pos]

        # Plow (Ceremonial Beast): exact threshold stun (zeroes attack + strips all Strength!)
        if em.plow_amount > 0 and em.hp > em.plow_amount:
            if cur_hp <= em.plow_amount:
                score += 260.0 + 18.0 * max(0, em.strength)
            plow_progress = em.hp - (em.plow_amount if em.plow_amount > cur_hp else cur_hp)
            if plow_progress > 0:
                score += 4.0 * plow_progress

        # Slippery (Vantom): strongly reward peeling stacks (and breaking Slippery completely)
        if em.slippery > 0:
            cur_slip = e_sim[5] if len(e_sim) > 5 else 0
            if cur_slip < em.slippery:
                score += 46.0 * (em.slippery - cur_slip)
                if cur_slip == 0:
                    score += 35.0

        # Asleep / Slumber (Lagavulin Matriarch, Bygone Effigy): don't wake for trivial HP damage
        # when the enemy is not attacking; prefer setup (Powers/Frost/Dark) or a real burst.
        if em.is_asleep and em.inc_dmg == 0 and 0 < cur_hp < em.hp:
            score -= 160.0

    # CrabRage (Kaiser Crab): penalize killing 1 arm while the other still has > 60 HP
    crab_init = ctx.crab_init
    if len(crab_init) >= 2:
        crab_dead = [pos for pos in crab_init if enemies[pos][0] <= 0]
        crab_alive_hps = [enemies[pos][0] for pos in crab_init if enemies[pos][0] > 0]
        if crab_dead and crab_alive_hps:
            max_survivor_hp = max(crab_alive_hps)
            if max_survivor_hp > 60:
                score -= (600.0 + 4.5 * max_survivor_hp) * len(crab_dead)
        elif len(crab_alive_hps) >= 2 and max(crab_alive_hps) > 60:
            init_spread = max(ctx.enemies_meta[p].hp for p in crab_init) - min(ctx.enemies_meta[p].hp for p in crab_init)
            cur_spread = max(crab_alive_hps) - min(crab_alive_hps)
            score += 1.5 * float(init_spread - cur_spread)
    score += (1.05 * _DMG_WEIGHT) * random_dmg

    # 5. Unblocked Incoming Damage Penalty (strict survival priority, incl. Burn/Wither/Withering Presence)
    eot_hits, eot_hploss_hits, new_withers = _collect_eot_hand_effects(s, enemies, ctx)
    unblocked_dmg, raw_incoming, painful_unblocked_hits, rem_buffer = _calc_unblocked_damage_detail(
        enemies, ctx.enemies_meta, end_block, s.buffer, ctx.intangible,
        tainted_added=s.tainted_added,
        init_back_pos=ctx.init_back_attack_pos,
        cur_back_pos=s.back_attack_pos,
        eot_hits=eot_hits,
        eot_hploss_hits=eot_hploss_hits,
        tungsten_rod=ctx.tungsten_rod,
    )
    total_hp_loss = unblocked_dmg + s.hp_lost_self
    if total_hp_loss >= ctx.player_hp:
        score -= 200000.0 + 100.0 * total_hp_loss
        # Guaranteed death with current hand: strongly prefer digging via draw/tutor cards for Block/Lethal!
        if s.survival_draw_val > 0.0:
            score += min(8000.0, 1500.0 * s.survival_draw_val)
    elif total_hp_loss > 0:
        if ctx.player_hp < 40 or total_hp_loss > ctx.player_hp * 0.35:
            per_hp_pen = _UNBLOCKED_PEN * (55.0 / 35.0)
        else:
            per_hp_pen = _UNBLOCKED_PEN
        score -= per_hp_pen * total_hp_loss + 0.15 * total_hp_loss * total_hp_loss
    if painful_unblocked_hits > 0:
        painful_pen = 58.0 if ctx.room_type == "Boss" else (38.0 if ctx.room_type == "Elite" else 24.0)
        score -= painful_pen * painful_unblocked_hits
    if new_withers > 0:
        # Cap Wither trigger penalty so it never outweighs blocking incoming damage or high-impact plays
        score -= (25.0 + 3.0 * ctx.wither_est_dmg)
    if ctx.withering_threshold > 0 and s.cards_played > 0:
        if any(em.withering_presence > 0 and enemies[pos][0] > 0 for pos, em in enumerate(ctx.enemies_meta)):
            score -= (3.0 + 0.5 * ctx.wither_est_dmg) * s.cards_played
    if ctx.withering_safe_turn and rem_buffer > ctx.init_buffer:
        # Aeonglass Buff/StatusCard turn (inc_dmg == 0): strongly reward carrying Buffer into the next attack
        score += 110.0 * min(2, rem_buffer - ctx.init_buffer)
    # Future-turn Enrage penalty only if the Enrage enemy actually survives this turn
    # (killing Test Subject Phase 1 clears Enrage Strength on revive!)
    if ctx.has_any_enrage:
        for pos, em in enumerate(ctx.enemies_meta):
            if em.enrage > 0 and enemies[pos][0] > 0 and enemies[pos][2] < 0:
                score -= 38.0 * float(-enemies[pos][2])
    # Sandpit (The Insatiable): Sandpit decrements by 1 at end of turn; hitting 0 is INSTANT DEATH!
    # Leaving Sandpit=2 means next turn is Sandpit=1 (sudden death if no Frantic Escape drawn!).
    # Avoid over-playing Frantic Escape at Sandpit >= 4 (permanently escalates card cost and starves DPS/block).
    if ctx.sandpit_amount > 0:
        rem_sandpit = ctx.sandpit_amount + s.frantic_escapes_played
        if rem_sandpit <= 1:
            score -= 220000.0
        elif rem_sandpit == 2:
            if ctx.total_init_enemy_hp <= 45:
                score -= 40.0
            elif ctx.total_init_enemy_hp <= 80:
                score -= 220.0
            else:
                score -= 1100.0 if raw_incoming == 0 else 850.0
        elif rem_sandpit == 3:
            if ctx.total_init_enemy_hp > 70 and raw_incoming == 0:
                score -= 60.0
            else:
                score -= 10.0
    # Block retention bonus (Barricade / Calipers / Blur / Sturdy Clamp)
    if end_block > raw_incoming:
        surplus_blk = end_block - raw_incoming
        if ctx.retains_block:
            score += 2.5 * surplus_blk
        elif ctx.sturdy_clamp_block > 0:
            score += 3.5 * min(ctx.sturdy_clamp_block, surplus_blk)

    # End-of-turn resource carryover relics (Ice Cream, Art of War)
    if ctx.has_ice_cream and s.rem_energy > 0:
        score += 12.0 * s.rem_energy
    if ctx.has_art_of_war and s.attacks_played_turn == 0:
        score += 18.0

    # 6. Orbs Held at End of Turn (rewards channeling, Loop front-orb triggers, & protects Dark/Plasma)
    taking_dmg = raw_incoming > 0
    orb_score = 0.0
    eff_glass_targets = 0.0
    glass_weights = ctx.enemy_glass_weights
    for pos in range(len(enemies)):
        if enemies[pos][0] > 0:
            eff_glass_targets += glass_weights[pos]
    for idx, (otype, pv, ev) in enumerate(orbs):
        if otype == "Frost":
            orb_score += (35.0 if taking_dmg else 22.0) + 2.5 * pv
        elif otype == "Plasma":
            orb_score += 45.0
            if idx == 0 and ctx.has_cables:
                orb_score += 20.0 * max(1, pv)
        elif otype == "Lightning":
            orb_score += 18.0 + 1.5 * pv
        elif otype == "Dark":
            dark_growth = pv * (2 if (idx == 0 and ctx.has_cables) else 1)
            orb_score += 25.0 + 1.6 * (ev + dark_growth)
        elif otype == "Glass":
            next_pv = max(0, pv - 1)
            if next_pv > 0:
                orb_score += (8.0 + 7.5 * next_pv) * eff_glass_targets

    # Loop: front orb (orbs[0]) triggers its passive s.loop_stacks extra times at start of next turn!
    if s.loop_stacks > 0 and orbs:
        f_type, f_pv, _f_ev = orbs[0]
        loop_n = s.loop_stacks
        if f_type == "Frost" and f_pv > 0:
            orb_score += loop_n * f_pv * (10.5 if (taking_dmg or ctx.room_type in ("Boss", "Elite")) else 8.5)
        elif f_type == "Lightning" and f_pv > 0 and alive_count > 0:
            eff_t = float(alive_count) if s.electrodynamics else (1.0 if alive_count == 1 else 0.7)
            score += loop_n * f_pv * eff_t * (0.75 * _DMG_WEIGHT)
        elif f_type == "Glass" and max(0, f_pv - 1) > 0 and eff_glass_targets > 0.0:
            score += loop_n * max(0, f_pv - 1) * eff_glass_targets * (0.75 * _DMG_WEIGHT)
        elif f_type == "Dark" and f_pv > 0:
            orb_score += 1.6 * loop_n * f_pv
        elif f_type == "Plasma":
            orb_score += 24.0 * loop_n * max(1, f_pv)

    score += _ORB_MULT * orb_score
    has_frost_orb = any(o[0] == "Frost" for o in s.orbs)
    if unblocked_dmg >= 12:
        score += s.score_bonus + _SETUP_SCALE_DMG * _SETUP_MULT * s.setup_bonus
        if has_frost_orb:
            score += _SETUP_MULT * s.frost_focus_power_bonus
        else:
            score += _SETUP_SCALE_DMG * _SETUP_MULT * s.frost_focus_power_bonus
    else:
        score += s.score_bonus + _SETUP_MULT * (s.setup_bonus + s.frost_focus_power_bonus)

    # 8. Small energy-spend cost so zero-effect plays don't beat end_turn
    score -= 1.0 * s.energy_spent + 0.25 * s.cards_played

    return score


def _two_turn_lookahead_delta(s: _SimState, ctx: _TurnContext) -> float:
    """Lightweight 2-turn value refinement for top candidate turn-1 plans.

    Estimates turn 2-3 passive Frost/Coolant/Loop block, passive orb damage,
    Echo Form / Buffer / Ice Cream / Art of War / Plasma carryover, and expected
    turns-to-kill remaining enemies so setup powers and multi-turn HP preservation
    are accurately valued without hurting turn-1 survival.
    """
    enemies, orbs, end_block, _random_dmg = _simulate_eot(s, ctx)
    alive_positions = [pos for pos, e in enumerate(enemies) if e[0] > 0]
    if not alive_positions and not ctx.has_adaptable_init and not ctx.has_infested_init:
        return 0.0

    eot_hits, eot_hploss_hits, _ = _collect_eot_hand_effects(s, enemies, ctx)
    unblocked_dmg, raw_incoming, _painful, rem_buffer = _calc_unblocked_damage_detail(
        enemies, ctx.enemies_meta, end_block, s.buffer, ctx.intangible,
        tainted_added=s.tainted_added,
        init_back_pos=ctx.init_back_attack_pos,
        cur_back_pos=s.back_attack_pos,
        eot_hits=eot_hits,
        eot_hploss_hits=eot_hploss_hits,
        tungsten_rod=ctx.tungsten_rod,
    )
    total_hp_loss = unblocked_dmg + s.hp_lost_self
    if total_hp_loss >= ctx.player_hp:
        return 0.0
    if ctx.sandpit_amount > 0 and (ctx.sandpit_amount + s.frantic_escapes_played) <= 1:
        return 0.0

    # 1. Next-turn passive Frost block (all Frost + Cables + Loop + Coolant + retained block)
    t2_frost_block = float(ctx.passive_block_extra)
    t2_orb_dmg = 0.0
    t2_plasma_energy = 0
    n_alive = len(alive_positions)
    for idx, (otype, pv, _ev) in enumerate(orbs):
        reps = 1 + (1 if (idx == 0 and ctx.has_cables) else 0) + (s.loop_stacks if idx == 0 else 0)
        if otype == "Frost" and pv > 0:
            t2_frost_block += float(pv * reps)
        elif otype == "Lightning" and pv > 0 and n_alive > 0:
            eff_t = float(n_alive) if s.electrodynamics else (1.0 if n_alive == 1 else 0.85)
            t2_orb_dmg += float(pv * reps) * eff_t
        elif otype == "Glass":
            next_pv = max(0, pv - 1)
            if next_pv > 0 and n_alive > 0:
                t2_orb_dmg += float(next_pv * reps * n_alive)
        elif otype == "Dark" and pv > 0:
            t2_orb_dmg += 0.65 * float(pv * reps)
        elif otype == "Plasma":
            t2_plasma_energy += max(1, pv) * reps

    if s.coolant_stacks > 0 and orbs:
        unique_orb_types = len({o[0] for o in orbs})
        t2_frost_block += float(s.coolant_stacks * unique_orb_types)
    if s.hailstorm_dmg > 0 and any(o[0] == "Frost" for o in orbs) and n_alive > 0:
        t2_orb_dmg += float(s.hailstorm_dmg * n_alive)

    t2_retained_block = 0.0
    if end_block > raw_incoming:
        surplus = end_block - raw_incoming
        if ctx.retains_block:
            t2_retained_block = float(surplus)
        elif ctx.sturdy_clamp_block > 0:
            t2_retained_block = float(min(ctx.sturdy_clamp_block, surplus))

    # 2. Remaining enemy HP & expected turn-2 incoming damage
    rem_enemy_hp = 0.0
    est_t2_inc = 0.0
    default_t2_atk = (
        (16.0 + 5.0 * ctx.act) if ctx.room_type == "Boss"
        else ((12.0 + 4.0 * ctx.act) if ctx.room_type == "Elite" else (8.0 + 3.0 * ctx.act))
    )
    for pos in alive_positions:
        em = ctx.enemies_meta[pos]
        cur_hp = enemies[pos][0]
        rem_enemy_hp += float(cur_hp + enemies[pos][1] * 0.5)
        if em.plow_amount > 0 and em.hp > em.plow_amount and cur_hp <= em.plow_amount:
            continue
        if em.inc_dmg > 0:
            e_dmg = max(0.0, float(em.inc_dmg) - float(enemies[pos][2])) * 0.80
            if enemies[pos][3] and not em.already_weak:
                e_dmg *= 0.80
            est_t2_inc += e_dmg
        else:
            est_t2_inc += default_t2_atk + 1.5 * max(0, em.strength)
    if ctx.has_adaptable_init or ctx.has_infested_init:
        rem_enemy_hp += 60.0
        est_t2_inc = max(est_t2_inc, default_t2_atk)

    # 3. Expected remaining turns to kill over turns 2-3+
    base_deck_dps = 14.0 + 3.0 * ctx.act + 2.5 * s.str_gained + 8.0 * s.echo_form_stacks
    est_dps_per_turn = max(8.0, base_deck_dps + t2_orb_dmg)
    est_rem_turns = min(5.0, max(1.0, rem_enemy_hp / est_dps_per_turn))
    horizon = min(2.0, max(0.0, est_rem_turns - 0.5))

    # 4. Combine multi-turn HP preservation, orb/power scaling, and kill speed
    setup_part = 0.0

    t2_def_useful = min(est_t2_inc + 6.0, t2_frost_block + t2_retained_block)
    setup_part += 4.2 * t2_def_useful * (0.55 + 0.45 * horizon)

    if rem_buffer > 0 and est_t2_inc > t2_frost_block:
        est_t2_hit = min(est_t2_inc - t2_frost_block, max(8.0, est_t2_inc * 0.65))
        setup_part += min(rem_buffer, 2) * 3.2 * est_t2_hit * (0.5 + 0.5 * horizon)

    delta_focus = s.focus - ctx.init_focus
    if delta_focus != 0:
        orb_scale = 1.0 + 0.35 * max(len(orbs), min(s.orb_slots, 3))
        setup_part += 9.0 * delta_focus * orb_scale * horizon

    delta_slots = s.orb_slots - ctx.init_orb_slots
    if delta_slots > 0:
        setup_part += 11.0 * delta_slots * (1.0 + 0.15 * max(0, s.focus)) * horizon

    delta_echo = s.echo_form_stacks - ctx.init_echo_form_stacks
    if delta_echo > 0:
        setup_part += 45.0 * delta_echo * horizon

    delta_loop = s.loop_stacks - ctx.init_loop_stacks
    if delta_loop > 0:
        setup_part += 20.0 * delta_loop * horizon

    delta_coolant = s.coolant_stacks - ctx.init_coolant_stacks
    if delta_coolant > 0:
        setup_part += 22.0 * delta_coolant * horizon

    t2_extra_energy = (
        s.energy_next_turn_gained
        + (s.rem_energy if ctx.has_ice_cream else 0)
        + (1 if (ctx.has_art_of_war and s.attacks_played_turn == 0) else 0)
        + t2_plasma_energy
    )
    if t2_extra_energy > 0:
        setup_part += 8.0 * min(t2_extra_energy, 5) * (0.55 + 0.45 * horizon)

    if s.dex_gained > 0 or s.str_gained > 0:
        setup_part += (12.0 * s.dex_gained + 10.0 * s.str_gained) * horizon

    dmg_part = 2.5 * t2_orb_dmg * (0.5 + 0.5 * horizon)
    dmg_part -= est_rem_turns * min(20.0, est_t2_inc * 0.50) * 0.75

    if unblocked_dmg >= 15 or (ctx.player_hp - total_hp_loss) <= 15:
        setup_part *= 0.35

    return setup_part + dmg_part

def _apply_card(
    s: _SimState,
    cm: _CardMeta,
    target_pos: Optional[int],
    ctx: _TurnContext,
    step: int,
) -> Optional[_SimState]:
    """Simulate playing card `cm` (optionally targeting `target_pos`) from state `s`."""
    # Check playability & effective cost
    if cm.has_bound and s.bound_played:
        return None
    if cm.is_x_cost:
        eff_cost = s.rem_energy
        x_val = s.rem_energy + (1 if cm.upgraded else 0)
    else:
        if s.bullet_time or (s.free_power_next and cm.is_power):
            eff_cost = 0
        else:
            eff_cost = cm.cost
        x_val = 0

    if eff_cost > s.rem_energy:
        return None
    if cm.key == "MULTI_CAST" and (not s.orbs or (s.rem_energy <= 0 and not cm.upgraded)):
        return None

    # Build action dict for first action tracking
    if s.first_action is None:
        args: dict[str, Any] = {"card_index": cm.card_index}
        if cm.target_type == "AnyEnemy" and target_pos is not None:
            args["target_index"] = ctx.enemies_meta[target_pos].orig_index
        first_action: Optional[tuple[str, dict[str, Any]]] = ("play_card", args)
        first_prio = cm.first_priority
    else:
        first_action = s.first_action
        first_prio = s.first_priority

    # Determine how many times this card resolves (Echo Form / Duplicator / Signal Boost / Spiral / Glam)
    play_times = 1 + cm.ench_replay
    next_echo_remaining = s.echo_remaining
    next_double_card = s.double_next_card
    next_double_power = s.double_power_next
    next_free_power = s.free_power_next
    if next_free_power and cm.is_power:
        next_free_power = False
    if next_echo_remaining > 0:
        play_times += 1
        next_echo_remaining -= 1
    if next_double_card > 0:
        play_times += 1
        next_double_card -= 1
    if next_double_power and cm.is_power:
        play_times += 1
        next_double_power = False

    rem_energy = s.rem_energy - eff_cost
    energy_spent = s.energy_spent + eff_cost
    block = s.block
    hp_lost_self = s.hp_lost_self
    tainted_added = s.tainted_added
    focus = s.focus
    orb_slots = s.orb_slots
    orbs_list = list(s.orbs)
    enemies = [list(e) for e in s.enemies]
    buffer = s.buffer
    electrodynamics = s.electrodynamics
    storm_stacks = s.storm_stacks
    thunder_stacks = s.thunder_stacks
    consuming_shadow = s.consuming_shadow
    hailstorm_dmg = s.hailstorm_dmg
    subroutine_stacks = s.subroutine_stacks
    smokestack_dmg = s.smokestack_dmg
    trash_to_treasure_stacks = s.trash_to_treasure_stacks
    lightning_channeled = s.lightning_channeled
    frantic_escapes_played = s.frantic_escapes_played
    back_attack_pos = s.back_attack_pos
    triple_attack = s.triple_next_attack
    bullet_time = s.bullet_time
    echo_form_stacks = s.echo_form_stacks
    loop_stacks = s.loop_stacks
    coolant_stacks = s.coolant_stacks
    attacks_played_turn = s.attacks_played_turn
    skills_played_turn = s.skills_played_turn
    tuning_fork_counter = s.tuning_fork_counter
    pen_nib_counter = s.pen_nib_counter
    vambrace_available = s.vambrace_available
    permafrost_available = s.permafrost_available
    str_gained = s.str_gained
    dex_gained = s.dex_gained
    energy_next_turn_gained = s.energy_next_turn_gained
    score_bonus = s.score_bonus
    setup_bonus = s.setup_bonus
    frost_focus_power_bonus = s.frost_focus_power_bonus
    random_dmg = s.random_evoke_dmg
    self_repair_heal = s.self_repair_heal
    genetic_scaled = s.genetic_scaled
    turn_ended = s.turn_ended
    hand_cleared = s.hand_cleared
    survival_draw_val = s.survival_draw_val
    missing_hp = max(0, ctx.player_max_hp - ctx.player_hp)

    alive_before = 0
    total_alive_hp_before = 0
    for e in enemies:
        eh = e[0]
        if eh > 0:
            alive_before += 1
            total_alive_hp_before += eh
    t_gain_any = 0
    enrage_triggered = False
    has_tainted = ctx.has_any_tainted or cm.tainted_affliction > 0
    has_enrage_skill = ctx.has_any_enrage and cm.card_type == "Skill"

    for _copy in range(play_times):
        orb_slots_before = orb_slots

        # Tainted escalation from Vital Spark / Tainted enemy powers / Tainted card affliction
        if has_tainted:
            t_gain = cm.tainted_affliction
            if ctx.has_any_tainted:
                if cm.card_type == "Skill":
                    t_s = sum(em.tainted_on_skill for p, em in enumerate(ctx.enemies_meta) if enemies[p][0] > 0)
                    if t_s > t_gain:
                        t_gain = t_s
                elif cm.card_type == "Power":
                    t_p = sum(em.tainted_on_power for p, em in enumerate(ctx.enemies_meta) if enemies[p][0] > 0)
                    if t_p > t_gain:
                        t_gain = t_p
                elif cm.card_type == "Attack":
                    t_a = sum(em.tainted_on_attack for p, em in enumerate(ctx.enemies_meta) if enemies[p][0] > 0)
                    if t_a > t_gain:
                        t_gain = t_a
            if t_gain > 0:
                tainted_added += t_gain
                t_gain_any += t_gain

        # Enrage (Test Subject / Queen): enemy gains Strength when Skill is played
        if has_enrage_skill:
            enrage_total = 0
            for p, em in enumerate(ctx.enemies_meta):
                if enemies[p][0] > 0 and em.enrage > 0:
                    enrage_total += em.enrage
                    enemies[p][2] -= em.enrage
            if enrage_total > 0:
                enrage_triggered = True
        # Self HP loss (reduced by Tungsten Rod)
        if cm.hp_loss_self > 0:
            hp_lost_self += max(0, cm.hp_loss_self - ctx.tungsten_rod)

        # ---- Block (with Vambrace first-card preview handling & mid-turn Dexterity) ----
        if cm.block > 0:
            base_blk = cm.block
            if ctx.has_vambrace:
                if vambrace_available:
                    vambrace_available = False
                elif ctx.vambrace_preview_active:
                    base_blk = base_blk // 2
            eff_blk = max(0, base_blk + dex_gained)
            if cm.is_x_cost and cm.key == "REINFORCED_BODY":
                block += eff_blk * x_val
            elif cm.auto_shields:
                if block == 0:
                    block += eff_blk
            else:
                block += eff_blk

        # ---- Attack Damage ----
        if cm.card_type == "Attack":
            attacks_played_turn += 1
            pen_nib_mult = 1.0
            if ctx.has_pen_nib and pen_nib_counter >= 0:
                if ctx.pen_nib_ready:
                    if pen_nib_counter == 9:
                        pen_nib_mult = 1.0
                        pen_nib_counter = 0
                    else:
                        pen_nib_mult = 0.5
                        pen_nib_counter = (pen_nib_counter + 1) % 10
                else:
                    if pen_nib_counter == 9:
                        pen_nib_mult = 2.0
                        pen_nib_counter = 0
                    else:
                        pen_nib_counter = (pen_nib_counter + 1) % 10
            atk_mult = (3.0 if triple_attack else 1.0) * pen_nib_mult
            if triple_attack:
                triple_attack = False

            # Sharp Hide triggers once per Attack played against alive Sharp Hide enemies
            if ctx.has_any_sharp_hide:
                for pos, em in enumerate(ctx.enemies_meta):
                    if enemies[pos][0] > 0 and em.sharp_hide > 0:
                        block, buffer, hp_lost_self = _apply_self_damage(
                            em.sharp_hide, block, buffer, hp_lost_self, ctx.intangible,
                            tungsten_rod=ctx.tungsten_rod,
                        )
            if cm.is_aoe:
                for pos in range(len(enemies)):
                    if enemies[pos][0] <= 0:
                        continue
                    per_hit, hits = cm.dmg_by_target.get(pos, (cm.base_damage, cm.base_hits))
                    if cm.is_x_cost:
                        hits = x_val
                    if str_gained > 0:
                        per_hit += str_gained
                    if enemies[pos][4] and not ctx.enemies_meta[pos].already_vuln:
                        per_hit = int(math.floor(per_hit * 1.5))
                    per_hit = int(math.floor(per_hit * atk_mult))
                    if ctx.enemies_meta[pos].has_slow and s.cards_played > 0:
                        slow_mult = (1.0 + 0.1 * (ctx.prev_cards_played + s.cards_played)) / (1.0 + 0.1 * ctx.prev_cards_played)
                        per_hit = int(math.floor(per_hit * slow_mult))
                    thorns_amt = ctx.enemies_meta[pos].has_thorns
                    for _ in range(max(0, hits)):
                        if enemies[pos][0] <= 0:
                            break
                        _apply_damage_to_enemy(enemies, pos, per_hit, cm.melter)
                        if thorns_amt > 0:
                            block, buffer, hp_lost_self = _apply_self_damage(
                                thorns_amt, block, buffer, hp_lost_self, ctx.intangible,
                                tungsten_rod=ctx.tungsten_rod,
                            )
            elif cm.target_type == "AnyEnemy" and target_pos is not None:
                if enemies[target_pos][0] > 0:
                    per_hit, hits = cm.dmg_by_target.get(target_pos, (cm.base_damage, cm.base_hits))
                    if cm.is_barrage:
                        hits = len(orbs_list)
                    elif cm.is_helix_drill:
                        hits = cm.base_hits + s.energy_spent
                    elif cm.is_x_cost:
                        hits = x_val
                    if str_gained > 0:
                        per_hit += str_gained
                    if enemies[target_pos][4] and not ctx.enemies_meta[target_pos].already_vuln:
                        per_hit = int(math.floor(per_hit * 1.5))
                    per_hit = int(math.floor(per_hit * atk_mult))
                    if ctx.enemies_meta[target_pos].has_slow and s.cards_played > 0:
                        slow_mult = (1.0 + 0.1 * (ctx.prev_cards_played + s.cards_played)) / (1.0 + 0.1 * ctx.prev_cards_played)
                        per_hit = int(math.floor(per_hit * slow_mult))
                    eff_hits = max(0, hits)
                    other_alive = any(
                        enemies[p][0] > 0 for p in range(len(enemies)) if p != target_pos
                    )
                    eff_hp_before = enemies[target_pos][0] + (
                        0 if cm.melter else enemies[target_pos][1]
                    )
                    sim_intang = len(enemies[target_pos]) > 6 and bool(enemies[target_pos][6])
                    sim_slip = enemies[target_pos][5] if len(enemies[target_pos]) > 5 else 0
                    if sim_intang:
                        committed_dmg = min(per_hit, 1) * eff_hits
                    elif sim_slip > 0:
                        committed_dmg = min(eff_hits, sim_slip) + max(0, eff_hits - sim_slip) * per_hit
                    else:
                        committed_dmg = per_hit * eff_hits
                    if other_alive and committed_dmg > eff_hp_before:
                        score_bonus -= 3.0 * float(committed_dmg - eff_hp_before)
                    thorns_amt = ctx.enemies_meta[target_pos].has_thorns
                    killed_target = False
                    for _ in range(eff_hits):
                        if enemies[target_pos][0] <= 0:
                            break
                        if _apply_damage_to_enemy(enemies, target_pos, per_hit, cm.melter):
                            killed_target = True
                        if thorns_amt > 0:
                            block, buffer, hp_lost_self = _apply_self_damage(
                                thorns_amt, block, buffer, hp_lost_self, ctx.intangible,
                                tungsten_rod=ctx.tungsten_rod,
                            )
                    # Sunder energy refund on kill!
                    if killed_target and cm.sunder_energy > 0:
                        rem_energy += cm.sunder_energy
                    # Tesla Coil: trigger all Lightning against target!
                    if cm.tesla_coil > 0 and enemies[target_pos][0] > 0:
                        for otype, pv, _ev in orbs_list:
                            if otype == "Lightning" and pv > 0:
                                for _ in range(cm.tesla_coil):
                                    if enemies[target_pos][0] <= 0:
                                        break
                                    _apply_damage_to_enemy(enemies, target_pos, pv)
            elif cm.is_random_target and cm.base_damage > 0:
                hits = x_val if cm.is_x_cost else cm.base_hits
                per_hit = cm.base_damage + str_gained
                per_hit = int(math.floor(per_hit * atk_mult))
                alive_pos = [pos for pos, e in enumerate(enemies) if e[0] > 0]
                if len(alive_pos) == 1:
                    p0 = alive_pos[0]
                    if enemies[p0][4] and not ctx.enemies_meta[p0].already_vuln:
                        per_hit = int(math.floor(per_hit * 1.5))
                    if ctx.enemies_meta[p0].has_slow and s.cards_played > 0:
                        slow_mult = (1.0 + 0.1 * (ctx.prev_cards_played + s.cards_played)) / (1.0 + 0.1 * ctx.prev_cards_played)
                        per_hit = int(math.floor(per_hit * slow_mult))
                    thorns_amt = ctx.enemies_meta[p0].has_thorns
                    for _ in range(max(0, hits)):
                        if enemies[p0][0] <= 0:
                            break
                        _apply_damage_to_enemy(enemies, p0, per_hit)
                        if thorns_amt > 0:
                            block, buffer, hp_lost_self = _apply_self_damage(
                                thorns_amt, block, buffer, hp_lost_self, ctx.intangible,
                                tungsten_rod=ctx.tungsten_rod,
                            )
                elif len(alive_pos) > 1:
                    eff_per = min(per_hit, 1) if all(len(enemies[p]) > 6 and enemies[p][6] for p in alive_pos) else per_hit
                    random_dmg += 0.7 * float(eff_per * max(0, hits))
                    avg_thorns = sum(ctx.enemies_meta[p].has_thorns for p in alive_pos) // len(alive_pos)
                    if avg_thorns > 0:
                        for _ in range(max(0, hits)):
                            block, buffer, hp_lost_self = _apply_self_damage(
                                avg_thorns, block, buffer, hp_lost_self, ctx.intangible,
                                tungsten_rod=ctx.tungsten_rod,
                            )

            # Attack-count relics (Ornamental Fan / Kunai / Shuriken)
            if ctx.has_ornamental_fan and attacks_played_turn % ctx.fan_cards == 0:
                block += ctx.fan_block
            if ctx.has_kunai and attacks_played_turn % ctx.kunai_cards == 0:
                dex_gained += ctx.kunai_dex
                setup_bonus += 38.0 * ctx.kunai_dex * ctx.fight_mult * ctx.round_mult
            if ctx.has_shuriken and attacks_played_turn % ctx.shuriken_cards == 0:
                str_gained += ctx.shuriken_str
                setup_bonus += 34.0 * ctx.shuriken_str * ctx.fight_mult * ctx.round_mult

        # ---- Skill-count relics (Letter Opener / Tuning Fork) ----
        if cm.card_type == "Skill":
            skills_played_turn += 1
            if ctx.has_letter_opener and skills_played_turn % ctx.letter_opener_cards == 0:
                for pos in range(len(enemies)):
                    if enemies[pos][0] > 0:
                        _apply_damage_to_enemy(enemies, pos, ctx.letter_opener_dmg)
            if ctx.has_tuning_fork:
                tuning_fork_counter += 1
                if tuning_fork_counter % ctx.tuning_fork_cards == 0:
                    block += ctx.tuning_fork_block
        # ---- Debuffs (Weak / Vulnerable / Strength Loss) ----
        if cm.weak_amt > 0:
            if cm.is_aoe:
                for pos, em in enumerate(ctx.enemies_meta):
                    if enemies[pos][0] > 0 and not em.has_artifact:
                        if not em.already_weak and not enemies[pos][3] and em.inc_dmg > 0:
                            score_bonus += 12.0 * em.inc_dmg * 0.25
                        elif em.inc_dmg > 0:
                            score_bonus += 4.0
                        enemies[pos][3] = True
            elif target_pos is not None and enemies[target_pos][0] > 0:
                em = ctx.enemies_meta[target_pos]
                if not em.has_artifact and (not cm.weak_only_if_attack or em.inc_dmg > 0):
                    if not em.already_weak and not enemies[target_pos][3] and em.inc_dmg > 0:
                        weak_scale = 18.0 if (em.has_painful_stabs and cm.weak_amt >= 2) else 12.0
                        score_bonus += weak_scale * em.inc_dmg * 0.25
                    elif em.inc_dmg > 0:
                        score_bonus += 8.0 if (em.has_painful_stabs and cm.weak_amt >= 2) else 4.0
                    enemies[target_pos][3] = True

        if cm.vuln_amt > 0:
            if cm.is_aoe:
                for pos, em in enumerate(ctx.enemies_meta):
                    if enemies[pos][0] > 0 and not em.has_artifact:
                        if not em.already_vuln and not enemies[pos][4] and enemies[pos][0] >= 15:
                            score_bonus += 16.0
                        enemies[pos][4] = True
            elif target_pos is not None and enemies[target_pos][0] > 0:
                em = ctx.enemies_meta[target_pos]
                if not em.has_artifact:
                    if not em.already_vuln and not enemies[target_pos][4] and enemies[target_pos][0] >= 15:
                        score_bonus += 18.0
                    enemies[target_pos][4] = True

        if cm.str_loss_amt > 0:
            if cm.is_aoe:
                for pos, em in enumerate(ctx.enemies_meta):
                    if enemies[pos][0] > 0 and not em.has_artifact:
                        enemies[pos][2] += cm.str_loss_amt
            elif target_pos is not None and enemies[target_pos][0] > 0:
                if not ctx.enemies_meta[target_pos].has_artifact:
                    enemies[target_pos][2] += cm.str_loss_amt

        # ---- Focus & Orb Slots ----
        if cm.key == "SYNCHRONIZE":
            unique_orbs = len({o[0] for o in orbs_list})
            per_unique = 3 if cm.upgraded else 2
            dyn_focus = per_unique * unique_orbs if unique_orbs > 0 else cm.focus_temp
            delta_focus = cm.focus_perm + max(cm.focus_temp, dyn_focus)
        else:
            delta_focus = cm.focus_perm + cm.focus_temp
        if delta_focus != 0:
            if delta_focus < 0 and ctx.has_artifact:
                delta_focus = 0
            if delta_focus != 0:
                focus += delta_focus
                orbs_list = list(_adjust_orbs_for_focus(tuple(orbs_list), delta_focus))
                # Temporary Focus setup bonus (immediate orb passive/evoke impact is already simulated above)
                if cm.focus_temp > 0 and orbs_list:
                    setup_bonus += 12.0 * delta_focus
                # Permanent Focus loss penalty (e.g. Hyperbeam in multi-phase or high-HP Elite/Boss fights)
                if cm.focus_perm < 0:
                    if ctx.has_adaptable_init:
                        score_bonus += 340.0 * float(cm.focus_perm)
                    elif total_alive_hp_before > 80:
                        hp_scale = min(1.5, float(total_alive_hp_before) / 150.0)
                        score_bonus += (55.0 + 16.0 * max(0, len(orbs_list)) + 22.0 * max(0, focus)) * hp_scale * float(cm.focus_perm)
                    elif total_alive_hp_before > 50 and ctx.room_type == "Boss":
                        score_bonus += 25.0 * float(cm.focus_perm)
        if cm.orb_slots_delta != 0:
            orb_slots = min(10, max(0, orb_slots + cm.orb_slots_delta))
            while len(orbs_list) > orb_slots:
                orbs_list.pop()

        # ---- Powers Side Effects ----
        if cm.key == "ELECTRODYNAMICS":
            electrodynamics = True
        elif cm.key == "STORM":
            storm_stacks += 1
        elif cm.key == "THUNDER":
            thunder_stacks += cm.thunder_gain if cm.thunder_gain > 0 else (11 if cm.upgraded else 8)
        elif cm.key == "CONSUMING_SHADOW":
            consuming_shadow = True
        elif cm.key == "HAILSTORM":
            hailstorm_dmg += cm.hailstorm_gain if cm.hailstorm_gain > 0 else (9 if cm.upgraded else 6)
        elif cm.key == "SUBROUTINE":
            subroutine_stacks += 1
        elif cm.key == "SMOKESTACK":
            smokestack_dmg += 5 if cm.upgraded else 4
        elif cm.key == "TRASH_TO_TREASURE":
            trash_to_treasure_stacks += 1
        if cm.is_echo_form:
            echo_form_stacks += 1
        if cm.loop_gain > 0:
            loop_stacks += cm.loop_gain
        if cm.coolant_gain > 0:
            coolant_stacks += cm.coolant_gain

        # Power-play relics (Mummified Hand / Permafrost)
        if cm.is_power:
            if ctx.has_mummified_hand:
                rem_unplayed = ~(s.played_mask | (1 << cm.hand_pos))
                if (ctx.cost_gt0_mask & rem_unplayed) != 0:
                    score_bonus += 18.0
            if permafrost_available:
                block += ctx.permafrost_block
                permafrost_available = False

        if cm.is_power and storm_stacks > 0 and cm.key != "STORM":
            for _ in range(storm_stacks):
                block, rem_energy, random_dmg = _channel_orb(
                    "Lightning", orbs_list, orb_slots, focus, enemies,
                    electrodynamics, thunder_stacks, block, rem_energy, random_dmg,
                )
                lightning_channeled += 1

        if cm.is_power and subroutine_stacks > 0 and cm.key != "SUBROUTINE":
            rem_energy += subroutine_stacks

        if cm.buffer_gain > 0:
            buffer += cm.buffer_gain
        # ---- Orb Channeling ----
        for otype, cnt_spec in cm.orb_channels:
            if cnt_spec == "enemies":
                cnt = max(0, alive_before)
            elif cnt_spec == "x":
                cnt = max(0, x_val)
            else:
                cnt = max(0, int(cnt_spec))
            if cm.is_voltaic and otype == "Lightning":
                cnt += lightning_channeled
            for _ in range(cnt):
                block, rem_energy, random_dmg = _channel_orb(
                    otype, orbs_list, orb_slots, focus, enemies,
                    electrodynamics, thunder_stacks, block, rem_energy, random_dmg,
                )
                if otype == "Lightning":
                    lightning_channeled += 1

        # ---- Status Creation Side Effects (Smokestack / Trash to Treasure) ----
        if cm.status_created > 0:
            if smokestack_dmg > 0:
                for _ in range(cm.status_created):
                    for pos in range(len(enemies)):
                        if enemies[pos][0] > 0:
                            _apply_damage_to_enemy(enemies, pos, smokestack_dmg)
            if trash_to_treasure_stacks > 0:
                for _ in range(cm.status_created * trash_to_treasure_stacks):
                    block, rem_energy, random_dmg = _channel_orb(
                        "Lightning", orbs_list, orb_slots, focus, enemies,
                        electrodynamics, thunder_stacks, block, rem_energy, random_dmg,
                    )
                    lightning_channeled += 1
        if cm.is_darkness:
            ticks = 2 if cm.upgraded else 1
            for idx, (otype, pv, ev) in enumerate(orbs_list):
                if otype == "Dark":
                    orbs_list[idx] = (otype, pv, ev + pv * ticks)

        # ---- Explicit Evokes ----
        if cm.evoke_front_times:
            times = x_val if cm.evoke_front_times == "x" else int(cm.evoke_front_times)
            if orbs_list and times > 0:
                front = orbs_list.pop(0)
                for _ in range(times):
                    block, rem_energy, random_dmg = _apply_evoke_effect(
                        front, enemies, electrodynamics, thunder_stacks,
                        block, rem_energy, random_dmg,
                    )

        if cm.recursion and orbs_list:
            front = orbs_list.pop(0)
            block, rem_energy, random_dmg = _apply_evoke_effect(
                front, enemies, electrodynamics, thunder_stacks,
                block, rem_energy, random_dmg,
            )
            # Re-channel preserving Dark orb's stored damage!
            if front[0] == "Dark":
                orbs_list.append(front)
            else:
                pv, ev = _orb_base_values(front[0], focus)
                orbs_list.append((front[0], pv, ev))

        if cm.evoke_all_times > 0 and orbs_list:
            old_orbs = orbs_list
            orbs_list = []
            for orb in old_orbs:
                for _ in range(cm.evoke_all_times):
                    block, rem_energy, random_dmg = _apply_evoke_effect(
                        orb, enemies, electrodynamics, thunder_stacks,
                        block, rem_energy, random_dmg,
                    )

        if cm.fission and orbs_list:
            n_orbs = len(orbs_list)
            old_orbs = orbs_list
            orbs_list = []
            if cm.upgraded:
                for orb in old_orbs:
                    block, rem_energy, random_dmg = _apply_evoke_effect(
                        orb, enemies, electrodynamics, thunder_stacks,
                        block, rem_energy, random_dmg,
                    )
            rem_energy += n_orbs
            if ctx.draw_pile_count + ctx.discard_pile_count > 0:
                setup_bonus += 22.0 * n_orbs

        # ---- Energy Generation ----
        if cm.double_energy:
            rem_energy = rem_energy * 2
        if cm.energy_gain > 0:
            rem_energy += cm.energy_gain
        if cm.aggregate_energy > 0:
            rem_energy += cm.aggregate_energy
        if cm.energy_next_turn > 0:
            energy_next_turn_gained += cm.energy_next_turn
            setup_bonus += 28.0 * cm.energy_next_turn
        if cm.free_power_next:
            next_free_power = True
        if cm.double_power_next:
            next_double_power = True
            # Signal Boost persists across turns in STS2; only value carry-over if deck actually contains Powers!
            if cm.key == "SIGNAL_BOOST" and ctx.deck_power_count > 0:
                setup_bonus += 24.0 * min(ctx.deck_power_count, 3) * ctx.fight_mult * ctx.round_mult
        if cm.bullet_time:
            bullet_time = True

        # ---- Scaling Power Value ----
        if cm.is_scaling:
            sc = cm.scaling_score * ctx.fight_mult * ctx.round_mult
            if ctx.withering_safe_turn:
                # Aeonglass Buff/StatusCard turn (inc_dmg == 0): reward playing Buffer and scaling powers
                sc *= 1.35 if cm.key == "BUFFER" else 1.25
            # Discount slow powers if combat is almost over
            if total_alive_hp_before <= 18 and ctx.room_type == "Monster":
                sc *= 0.30
            # Special cases
            if cm.key == "BIASED_COGNITION":
                if ctx.has_artifact or total_alive_hp_before <= 80 or ctx.room_type != "Boss":
                    sc *= 1.15
                elif ctx.round_num <= 2 and total_alive_hp_before >= 130:
                    sc *= 0.55
            elif cm.key == "ELECTRODYNAMICS" and alive_before >= 2:
                sc *= 1.30
            elif cm.key == "SPINNER":
                # Don't double-count discounted tanky Boss minions (e.g. Queen + Torch Head Amalgam)
                eff_spinner_targets = sum(
                    1 for p, em in enumerate(ctx.enemies_meta)
                    if enemies[p][0] > 0 and not (ctx.room_type == "Boss" and em.is_minion and (em.max_hp > 120 or em.hp > 120))
                )
                if eff_spinner_targets >= 2:
                    sc *= 1.25
            elif cm.key == "HAILSTORM":
                has_frost_now = any(o[0] == "Frost" for o in orbs_list)
                if alive_before >= 2 or has_frost_now:
                    sc *= 1.25
            elif cm.key == "COOLANT":
                unique_orb_cnt = len({o[0] for o in orbs_list})
                if unique_orb_cnt >= 2:
                    sc *= 1.25
            elif cm.key == "CAPACITOR" and orb_slots_before >= 6:
                sc *= 0.45
            elif cm.key == "MODDED" and orb_slots_before >= 10:
                sc = 0.0
            elif cm.key in ("SUBROUTINE", "STORM", "HEATSINKS"):
                other_powers = max(0, ctx.deck_power_count - 1)
                if other_powers == 0:
                    sc = 10.0
                elif other_powers == 1:
                    sc *= 0.45
            elif cm.key == "CONSUME":
                if s.orb_slots <= 1:
                    sc = -80.0
                elif s.orb_slots == 2:
                    sc *= 0.5
            elif cm.is_self_repair:
                if missing_hp <= 0:
                    sc = 12.0
                else:
                    sc = 45.0 * min(missing_hp, cm.self_repair_heal)
                    self_repair_heal += cm.self_repair_heal
            if cm.key == "BUFFER":
                # Buffer directly prevents incoming hits; exempt from setup scaling
                score_bonus += sc
            elif cm.key in ("DEFRAGMENT", "BIASED_COGNITION") and sc > 0:
                # Exempt from setup scaling if Frost orbs are present
                frost_focus_power_bonus += sc
            elif sc > 0:
                setup_bonus += sc
            else:
                score_bonus += sc
        if ctx.withering_safe_turn and cm.key in ("RAINBOW", "FISSION", "TEMPEST", "METEOR_STRIKE"):
            setup_bonus += 35.0

        # ---- Draw / Tutor / Utility Card Bonuses ----
        avail_deck = ctx.draw_pile_count + ctx.discard_pile_count
        early_mult = 1.25 if step == 0 else (1.05 if step == 1 else 0.9)

        sandpit_desperate_dig = (
            ctx.sandpit_amount == 1
            and frantic_escapes_played == 0
            and avail_deck > 0
        )
        if not ctx.ringing_active:
            rem_e_factor = 1.0 if rem_energy >= 1 else 0.45
            if cm.seek_cards > 0 and ctx.draw_pile_count > 0:
                setup_bonus += (55.0 * cm.seek_cards + 10.0 * min(rem_energy, 5)) * early_mult
                survival_draw_val += 2.2 * cm.seek_cards * rem_e_factor
                if sandpit_desperate_dig:
                    score_bonus += 5000.0 * cm.seek_cards
            elif cm.compile_driver and avail_deck > 0:
                unique_orbs = len({o[0] for o in orbs_list})
                drawn = unique_orbs if unique_orbs > 0 else cm.draw_cards
                if drawn > 0:
                    setup_bonus += (19.0 * drawn + 5.0 * min(rem_energy, 5)) * early_mult
                    survival_draw_val += 1.0 * drawn * rem_e_factor
                    if sandpit_desperate_dig:
                        score_bonus += 3500.0 * drawn
            elif cm.is_reboot:
                # Reboot shuffles remaining hand away (clears Burn/Wither in hand!)
                hand_cleared = True
                rem_mask = ~(s.played_mask | (1 << cm.hand_pos))
                rem_real = ctx.real_card_mask & rem_mask
                rem_harmful = ctx.harmful_status_curse_mask & rem_mask
                if avail_deck <= 0:
                    score_bonus -= 200.0
                elif sandpit_desperate_dig and rem_energy >= 1:
                    score_bonus += 3500.0 * cm.draw_cards
                    survival_draw_val += 1.4 * cm.draw_cards
                elif rem_energy == 0:
                    if rem_real == 0 and rem_harmful != 0 and s.cards_played == 0:
                        score_bonus -= 5.0
                    else:
                        score_bonus -= 200.0
                elif rem_energy == 1:
                    if rem_real == 0 and rem_harmful != 0:
                        setup_bonus += 10.0
                    else:
                        score_bonus -= 30.0
                    survival_draw_val += 0.9 * cm.draw_cards
                else:
                    rb_val = 5.0 * cm.draw_cards + 6.0 * min(rem_energy - 1, 3)
                    setup_bonus += rb_val
                    survival_draw_val += 1.2 * cm.draw_cards
                turn_ended = True
            elif cm.draw_cards > 0 and avail_deck > 0 and not bullet_time:
                eff_draw = cm.draw_cards
                # Penalty for Overclock Burn stays unscaled
                if cm.key == "OVERCLOCK":
                    score_bonus -= 10.0
                setup_bonus += (18.0 * eff_draw + 5.0 * min(rem_energy, 5)) * early_mult
                survival_draw_val += 1.0 * eff_draw * rem_e_factor
                if sandpit_desperate_dig:
                    score_bonus += 3500.0 * eff_draw

            if cm.is_white_noise:
                setup_bonus += 65.0 * early_mult
                survival_draw_val += 0.85
            if cm.is_hologram and ctx.discard_pile_count > 0:
                setup_bonus += (32.0 + 7.0 * min(rem_energy, 5)) * early_mult
                survival_draw_val += 1.3 * rem_e_factor
                if sandpit_desperate_dig and rem_energy >= 1:
                    score_bonus += 3000.0
            if cm.is_all_for_one and ctx.discard_pile_count > 0:
                setup_bonus += 38.0
        elif cm.is_reboot:
            hand_cleared = True
            score_bonus -= 200.0
            turn_ended = True
        if cm.is_frantic_escape and ctx.sandpit_amount > 0:
            eff_sandpit = ctx.sandpit_amount + frantic_escapes_played
            # Always prefer cheaper Frantic Escapes first (order-independent cost escalation penalty!)
            if cm.cost >= 2:
                score_bonus -= 45.0 * (cm.cost - 1)
            # Never overpay at Sandpit >= 4 (wastes energy & escalates cost permanently)
            if eff_sandpit >= 4:
                score_bonus -= 80.0 + 30.0 * cm.cost
            frantic_escapes_played += 1
        if cm.lightning_rod_turns > 0:
            setup_bonus += (32.0 + 4.0 * max(0, focus)) * cm.lightning_rod_turns * ctx.fight_mult * ctx.round_mult
        if cm.is_compact:
            rem_mask = ~(s.played_mask | (1 << cm.hand_pos))
            statuses_in_hand = bin(ctx.status_card_mask & rem_mask).count("1")
            harmful_in_hand = bin(ctx.harmful_status_curse_mask & ctx.status_card_mask & rem_mask).count("1")
            if statuses_in_hand > 0:
                setup_bonus += 45.0 * statuses_in_hand + 25.0 * harmful_in_hand
        if cm.key == "ADAPTIVE_STRIKE":
            setup_bonus += 18.0
        elif cm.key == "MOMENTUM_STRIKE" and cm.cost > 0:
            setup_bonus += 12.0
        elif cm.key == "UPROAR" and ctx.draw_pile_count > 0:
            setup_bonus += 35.0
        elif cm.key == "FLAK_CANNON" and cm.base_hits > 0:
            score_bonus += 10.0 * cm.base_hits
        elif cm.key == "BOOST_AWAY" and smokestack_dmg <= 0 and trash_to_treasure_stacks <= 0:
            score_bonus -= 4.0
        elif cm.key == "FIGHT_THROUGH" and smokestack_dmg <= 0 and trash_to_treasure_stacks <= 0:
            # Avoid shuffling 2 permanent Wounds into deck in long Boss fights just to save 2-3 HP at high HP!
            if ctx.room_type == "Boss" and total_alive_hp_before > 100 and ctx.player_hp >= 45:
                score_bonus -= 68.0
            else:
                score_bonus -= 14.0
        elif cm.key == "GUNK_UP" and smokestack_dmg <= 0 and trash_to_treasure_stacks <= 0:
            score_bonus -= 6.0
        if cm.is_genetic:
            score_bonus += 45.0
            genetic_scaled += 1
        if cm.is_claw:
            score_bonus += 22.0
        if cm.is_retain_hand:
            score_bonus += 16.0
        if cm.is_bulk_up:
            score_bonus += -75.0 if len(orbs_list) >= 2 or orb_slots >= 3 else 45.0
        if cm.key == "TURBO":
            # Mild cost for adding a Void to discard; easily offset if energy enables more plays!
            score_bonus -= 4.0
        if cm.key in ("TURBO", "SUPERCRITICAL"):
            rem_unplayed_mask = ~(s.played_mask | (1 << cm.hand_pos))
            if cm.has_bound or s.bound_played:
                rem_unplayed_mask &= ~ctx.bound_mask
            if (ctx.info_draw_mask & rem_unplayed_mask) != 0 and avail_deck > 0:
                score_bonus += 6.0
        if cm.is_status_or_curse and cm.is_exhaust:
            # Exhausting Slimed/Debris is good if we have spare energy after real plays
            score_bonus += 8.0
        if cm.ends_turn or ctx.ringing_active:
            turn_ended = True

    # Draw-before-Strike/Defend ordering bonus: resolve information-gathering draw cards
    # before committing energy to basic Strikes/Defends (when rem_energy >= cost + 1 and hand < 9).
    # Lethal plans return early without score_bonus, so lethal is unaffected.
    if (
        not ctx.ringing_active
        and ctx.basic_sd_mask != 0
        and (s.played_mask & ctx.basic_sd_mask) == 0
        and ctx.hand_size < 9
    ):
        avail_deck_ord = ctx.draw_pile_count + ctx.discard_pile_count
        if (
            cm.key in _INFO_DRAW_CARDS
            and s.rem_energy >= eff_cost + 1
            and (ctx.draw_pile_count > 0 if cm.key == "SEEK" else avail_deck_ord > 0)
            and (not bullet_time or cm.key == "SEEK")
        ):
            score_bonus += 12.0
        elif cm.key == "REBOOT" and s.rem_energy >= 2 and avail_deck_ord > 0:
            score_bonus += 12.0

    # Small energy-spent tie-breaker for playing beneficial cards when rem_energy > 0
    # and no Enrage / Tainted / Thorns / Orichalcum penalty applies.
    if (
        eff_cost > 0
        and s.rem_energy > 0
        and not ctx.has_ice_cream
        and not cm.is_status_or_curse
        and not cm.is_harmful_status_or_curse
        and not cm.is_reboot
        and not cm.is_bulk_up
        and not cm.ends_turn
        and t_gain_any == 0
        and not enrage_triggered
        and ctx.withering_threshold == 0
    ):
        has_thorns_pen = ctx.has_any_thorns_or_sharp_hide and cm.card_type == "Attack" and any(
            s.enemies[p][0] > 0 and (em.has_thorns > 0 or em.sharp_hide > 0)
            for p, em in enumerate(ctx.enemies_meta)
        )
        has_orichalcum_pen = ctx.has_orichalcum and s.block == 0 and block > 0 and block < 6
        if not (has_thorns_pen or has_orichalcum_pen):
            score_bonus += 3.0 * float(eff_cost)

    if ctx.is_surrounded and back_attack_pos >= 0 and cm.target_type == "AnyEnemy" and target_pos is not None:
        if target_pos == back_attack_pos:
            other_alive = [
                p for p, em in enumerate(ctx.enemies_meta)
                if p != target_pos and enemies[p][0] > 0 and em.has_back_attack
            ]
            if not other_alive:
                other_alive = [p for p in range(len(enemies)) if p != target_pos and enemies[p][0] > 0]
            if other_alive:
                back_attack_pos = other_alive[0]

    return _SimState(
        rem_energy=rem_energy,
        energy_spent=energy_spent,
        block=block,
        hp_lost_self=hp_lost_self,
        focus=focus,
        orb_slots=orb_slots,
        orbs=tuple(orbs_list),
        enemies=tuple(tuple(e) for e in enemies),
        played_mask=s.played_mask | (1 << cm.hand_pos),
        cards_played=s.cards_played + 1,
        turn_ended=turn_ended,
        buffer=buffer,
        free_power_next=next_free_power,
        double_power_next=next_double_power,
        double_next_card=next_double_card,
        echo_remaining=next_echo_remaining,
        echo_form_stacks=echo_form_stacks,
        loop_stacks=loop_stacks,
        coolant_stacks=coolant_stacks,
        attacks_played_turn=attacks_played_turn,
        skills_played_turn=skills_played_turn,
        tuning_fork_counter=tuning_fork_counter,
        pen_nib_counter=pen_nib_counter,
        vambrace_available=vambrace_available,
        permafrost_available=permafrost_available,
        str_gained=str_gained,
        dex_gained=dex_gained,
        energy_next_turn_gained=energy_next_turn_gained,
        triple_next_attack=triple_attack,
        bullet_time=bullet_time,
        electrodynamics=electrodynamics,
        storm_stacks=storm_stacks,
        thunder_stacks=thunder_stacks,
        consuming_shadow=consuming_shadow,
        score_bonus=score_bonus,
        setup_bonus=setup_bonus,
        frost_focus_power_bonus=frost_focus_power_bonus,
        random_evoke_dmg=random_dmg,
        self_repair_heal=self_repair_heal,
        genetic_scaled=genetic_scaled,
        first_action=first_action,
        first_priority=first_prio,
        tainted_added=tainted_added,
        hailstorm_dmg=hailstorm_dmg,
        subroutine_stacks=subroutine_stacks,
        smokestack_dmg=smokestack_dmg,
        trash_to_treasure_stacks=trash_to_treasure_stacks,
        lightning_channeled=lightning_channeled,
        frantic_escapes_played=frantic_escapes_played,
        back_attack_pos=back_attack_pos,
        bound_played=s.bound_played or cm.has_bound,
        hand_cleared=hand_cleared,
        survival_draw_val=survival_draw_val,
    )

def _candidate_targets(
    s: _SimState, cm: _CardMeta, ctx: _TurnContext
) -> list[int]:
    """Return candidate enemy positions for an AnyEnemy card (pruned when >3 enemies)."""
    alive = [pos for pos, e in enumerate(s.enemies) if e[0] > 0]
    if len(alive) <= 3:
        return alive

    chosen: list[int] = []
    seen: set[int] = set()

    def _add(pos: int) -> None:
        if pos not in seen:
            seen.add(pos)
            chosen.append(pos)

    # 1. Any enemy killable by this card
    for pos in alive:
        per_hit, hits = cm.dmg_by_target.get(pos, (cm.base_damage, cm.base_hits))
        if s.enemies[pos][4] and not ctx.enemies_meta[pos].already_vuln:
            per_hit = int(math.floor(per_hit * 1.5))
        if len(s.enemies[pos]) > 6 and s.enemies[pos][6]:
            per_hit = min(per_hit, 1)
        eff_dmg = per_hit * max(1, hits)
        if eff_dmg >= s.enemies[pos][0] + (0 if cm.melter else s.enemies[pos][1]):
            _add(pos)
    # 1b. Lowest-HP non-minion enemy (never prune leader behind 3+ minions)
    non_minion_alive = [p for p in alive if not ctx.enemies_meta[p].is_minion]
    if non_minion_alive and len(non_minion_alive) < len(alive):
        _add(min(non_minion_alive, key=lambda p: s.enemies[p][0] + s.enemies[p][1]))
    # 2. Lowest HP alive enemy (prefer attacking ones on tie)
    _add(min(alive, key=lambda p: (s.enemies[p][0] + s.enemies[p][1], -ctx.enemies_meta[p].inc_dmg)))

    # 3. Highest incoming damage enemy
    _add(max(alive, key=lambda p: (ctx.enemies_meta[p].inc_dmg, -s.enemies[p][0])))

    # 4. Highest damage_by_target enemy (e.g. Vulnerable target)
    if cm.dmg_by_target:
        _add(max(alive, key=lambda p: cm.dmg_by_target.get(p, (0, 1))[0] * cm.dmg_by_target.get(p, (0, 1))[1]))

    return chosen[:4]


def _run_beam_search(
    init_state: _SimState,
    cards_meta: list[_CardMeta],
    ctx: _TurnContext,
    state: Optional[dict[str, Any]] = None,
) -> tuple[float, Optional[tuple[str, dict[str, Any]]], _SimState]:
    """Run depth-bounded beam search followed by rollout/lookahead over top 5 plans.
    Returns (best_score, best_first_action_or_None, best_terminal_state).
    """
    best_score = _score_terminal_state(init_state, ctx)
    best_action: Optional[tuple[str, dict[str, Any]]] = None
    best_prio = -1e9
    best_state = init_state

    # Track best terminal plan per distinct first action for top-5 2-turn refinement
    best_by_first: dict[Any, tuple[float, float, Optional[tuple[str, dict[str, Any]]], _SimState]] = {
        None: (best_score, -1e9, None, init_state),
    }

    candidate_cards = [cm for cm in cards_meta if cm.potentially_playable]
    if not any(cm.can_play for cm in candidate_cards):
        return best_score, None, best_state

    beam: list[_SimState] = [init_state]

    for step in range(ctx.max_search_depth):
        next_by_sig: dict[tuple[Any, ...], tuple[float, _SimState]] = {}

        for s in beam:
            if s.turn_ended:
                continue
            # Stop expanding if all enemies already dead AND no Self Repair/Genetic left
            all_dead = (not ctx.has_adaptable_init and not ctx.has_infested_init) and (
                all(e[0] <= 0 for e in s.enemies)
                or (
                    ctx.has_non_minion_init
                    and all(s.enemies[pos][0] <= 0 for pos, em in enumerate(ctx.enemies_meta) if not em.is_minion)
                )
            )
            seen_card_sigs: set[tuple[Any, ...]] = set()

            for cm in candidate_cards:
                if s.first_action is None and not cm.can_play:
                    continue
                if s.played_mask & (1 << cm.hand_pos):
                    continue
                if cm.has_bound and s.bound_played:
                    continue
                if all_dead and not (cm.is_self_repair or cm.is_genetic):
                    continue
                if cm.dedup_sig in seen_card_sigs:
                    continue
                seen_card_sigs.add(cm.dedup_sig)

                # Quick energy check
                if cm.is_x_cost:
                    if cm.key == "ERADICATE" and s.rem_energy <= 0:
                        continue
                    if cm.key == "MULTI_CAST" and (not s.orbs or (s.rem_energy <= 0 and not cm.upgraded)):
                        continue
                else:
                    eff_cost = 0 if (s.bullet_time or (s.free_power_next and cm.is_power)) else cm.cost
                    if eff_cost > s.rem_energy:
                        continue

                if cm.target_type == "AnyEnemy":
                    targets: list[Optional[int]] = list(_candidate_targets(s, cm, ctx))
                    if not targets:
                        continue
                else:
                    targets = [None]

                for tpos in targets:
                    ns = _apply_card(s, cm, tpos, ctx, step)
                    if ns is None:
                        continue

                    t_score = _score_terminal_state(ns, ctx)
                    if (
                        t_score > best_score + 1e-6
                        or (abs(t_score - best_score) <= 1e-6 and ns.first_priority > best_prio)
                    ):
                        best_score = t_score
                        best_action = ns.first_action
                        best_prio = ns.first_priority
                        best_state = ns

                    fa = ns.first_action
                    fa_key = (
                        (fa[1].get("card_index"), fa[1].get("target_index"))
                        if fa is not None
                        else None
                    )
                    prev_fa = best_by_first.get(fa_key)
                    if (
                        prev_fa is None
                        or t_score > prev_fa[0] + 1e-6
                        or (abs(t_score - prev_fa[0]) <= 1e-6 and ns.first_priority > prev_fa[1])
                    ):
                        best_by_first[fa_key] = (t_score, ns.first_priority, fa, ns)

                    # Beam ranking heuristic: terminal score + potential for remaining energy
                    h_score = t_score + (0.0 if ns.turn_ended else 18.0 * min(ns.rem_energy, 6))
                    sig = (
                        ns.played_mask,
                        ns.rem_energy,
                        ns.block,
                        ns.hp_lost_self,
                        ns.tainted_added,
                        ns.focus,
                        ns.orb_slots,
                        ns.orbs,
                        ns.enemies,
                        ns.buffer,
                        ns.turn_ended,
                        ns.hailstorm_dmg,
                        ns.subroutine_stacks,
                        ns.frantic_escapes_played,
                        ns.back_attack_pos,
                        ns.bound_played,
                        ns.echo_remaining,
                        ns.double_next_card,
                        ns.double_power_next,
                        ns.free_power_next,
                        ns.echo_form_stacks,
                        ns.loop_stacks,
                        ns.coolant_stacks,
                        ns.attacks_played_turn,
                        ns.skills_played_turn,
                        ns.str_gained,
                        ns.dex_gained,
                        ns.vambrace_available,
                        ns.permafrost_available,
                        ns.pen_nib_counter,
                    )
                    prev = next_by_sig.get(sig)
                    if prev is None or h_score > prev[0] + 1e-6 or (
                        abs(h_score - prev[0]) <= 1e-6 and ns.first_priority > prev[1].first_priority
                    ):
                        next_by_sig[sig] = (h_score, ns)

        if not next_by_sig:
            break

        # Select top BEAM_WIDTH states
        ranked = sorted(
            next_by_sig.values(),
            key=lambda item: (item[0], item[1].first_priority),
            reverse=True,
        )
        beam = [item[1] for item in ranked[:BEAM_WIDTH]]

    # Optional CombatValueNet reranking over top-K non-lethal candidate turn-1 states
    if (
        state is not None
        and best_score < 900000.0
        and len(best_by_first) >= 2
        and _use_net_enabled()
    ):
        top_net_items = sorted(
            best_by_first.items(),
            key=lambda kv: (kv[1][0], kv[1][1]),
            reverse=True,
        )[:_COMBAT_NET_TOP_K]
        net_bonuses = _score_candidates_with_combat_net(top_net_items, state, ctx)
        if net_bonuses is not None:
            heur_best_key, (heur_best_sc, _, _, heur_best_st) = top_net_items[0]
            heur_rem_sp = ctx.sandpit_amount + heur_best_st.frantic_escapes_played
            base_bonus = net_bonuses[0]
            net_best_score = -1e18
            net_best_prio = -1e9
            net_best_action = best_action
            net_best_state = best_state
            for (fa_key, (t_sc, f_prio, f_act, f_st)), bonus in zip(top_net_items, net_bonuses):
                # Guard 1: Never override a surviving plan with a lethal/Sandpit-death plan
                if heur_best_sc > -100000.0 and t_sc <= -100000.0:
                    adj_sc = t_sc
                # Guard 2: Never let net drop Sandpit <= 2 when heuristic keeps Sandpit >= 3 (boss HP > 60)
                elif (
                    ctx.sandpit_amount > 0
                    and ctx.total_init_enemy_hp > 60
                    and heur_rem_sp >= 3
                    and (ctx.sandpit_amount + f_st.frantic_escapes_played) <= 2
                ):
                    adj_sc = t_sc
                # Guard 3: Never override a clearly better card play with end_turn (None)
                elif heur_best_key is not None and fa_key is None and t_sc < heur_best_sc - 15.0:
                    adj_sc = t_sc
                else:
                    rel_bonus = bonus - base_bonus
                    adj_sc = t_sc + rel_bonus
                best_by_first[fa_key] = (adj_sc, f_prio, f_act, f_st)
                if (
                    adj_sc > net_best_score + 1e-6
                    or (abs(adj_sc - net_best_score) <= 1e-6 and f_prio > net_best_prio)
                ):
                    net_best_score = adj_sc
                    net_best_prio = f_prio
                    net_best_action = f_act
                    net_best_state = f_st
            best_score = net_best_score
            best_prio = net_best_prio
            best_action = net_best_action
            best_state = net_best_state

    # Multi-turn Monte Carlo rollout evaluator for Elite & Boss fights (non-lethal)
    if (
        _ROLLOUT_ENABLED
        and state is not None
        and ctx.room_type in ("Elite", "Boss")
        and best_score < 900000.0
        and len(best_by_first) >= 2
    ):
        top_cands = sorted(
            best_by_first.values(),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )[:5]
        if len(top_cands) >= 2:
            from .rollout import evaluate_candidates_rollout
            win_idx = evaluate_candidates_rollout(
                state,
                ctx,
                top_cands,
                k_samples=_ROLLOUT_SAMPLES,
                horizon=_ROLLOUT_HORIZON,
            )
            if 0 <= win_idx < len(top_cands):
                best_score, _, best_action, best_state = top_cands[win_idx]
    # Fast 2-turn heuristic lookahead refinement (optional env-gated fallback)
    elif _TWO_TURN_LOOKAHEAD > 0.0 and best_score < 900000.0 and len(best_by_first) >= 2:
        top_cands = sorted(
            best_by_first.values(),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )[:5]
        ref_best_score = -1e18
        ref_best_prio = -1e9
        ref_best_action = best_action
        ref_best_state = best_state
        for t_sc, f_prio, f_act, f_st in top_cands:
            adj = _two_turn_lookahead_delta(f_st, ctx) * _TWO_TURN_LOOKAHEAD
            r_sc = t_sc + adj
            if (
                r_sc > ref_best_score + 1e-6
                or (abs(r_sc - ref_best_score) <= 1e-6 and f_prio > ref_best_prio)
            ):
                ref_best_score = r_sc
                ref_best_prio = f_prio
                ref_best_action = f_act
                ref_best_state = f_st
        best_score = ref_best_score
        best_action = ref_best_action
        best_state = ref_best_state

    return best_score, best_action, best_state


# ---------------------------------------------------------------------------
# Potion Evaluation
# ---------------------------------------------------------------------------

def _make_potion_action(
    potion: dict[str, Any], target_index: Optional[int] = None
) -> tuple[str, dict[str, Any]]:
    args: dict[str, Any] = {"potion_index": _safe_int(potion.get("index"), 0)}
    tt = _text(potion.get("target_type", ""))
    if tt == "AnyEnemy" and target_index is not None:
        args["target_index"] = target_index
    return ("use_potion", args)


def _evaluate_potions(
    state: dict[str, Any],
    player: dict[str, Any],
    ctx: _TurnContext,
    cards_meta: list[_CardMeta],
    best_card_state: _SimState,
    best_card_score: float,
    init_orbs: tuple[tuple[str, int, int], ...],
    init_energy: int,
    init_block: int,
    potions_used_this_turn: int = 0,
    combat_potions_used: int = 0,
    rust_eot: Optional[dict[str, Any]] = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    potions = player.get("potions")
    if not potions:
        potions = state.get("potions") or []
    if not potions:
        return None

    alive_enemies = [em for em in ctx.enemies_meta if em.hp > 0]
    if not alive_enemies:
        return None

    # Build normalized list of usable potions
    usable: list[tuple[str, dict[str, Any], dict[str, int]]] = []
    for i, p in enumerate(potions):
        if not isinstance(p, dict):
            continue
        pkey = _norm_key(p.get("id", ""), p.get("name", ""))
        if not pkey or pkey in _NEVER_USE_POTIONS:
            continue
        pvars_raw = p.get("vars") or {}
        pvars: dict[str, int] = {}
        if isinstance(pvars_raw, dict):
            for k, v in pvars_raw.items():
                pvars[str(k).lower()] = _safe_int(v, 0)
        # Ensure index field exists
        if "index" not in p:
            p = dict(p)
            p["index"] = i
        usable.append((pkey, p, pvars))

    if not usable:
        return None

    # 0. Always-beneficial free permanent potion (Fruit Juice)
    for pkey, p, _pvars in usable:
        if pkey in _IMMEDIATE_FREE_POTIONS:
            return _make_potion_action(p)

    # Check if card-only plan already achieves combat lethal safely!
    card_plan_is_lethal = best_card_score >= 900000.0
    if card_plan_is_lethal:
        return None

    # Compute exact unblocked HP loss AFTER our best card-only turn plan
    if rust_eot is not None:
        post_hp_loss = max(0, int(rust_eot.get("turn1_hp_lost", 0)))
        post_raw_inc = sum(em.inc_dmg for em in alive_enemies)
        r_ehp = rust_eot.get("turn1_enemy_hp") or []
        r_eblk = rust_eot.get("turn1_enemy_block") or []
        post_enemies = tuple(
            (
                int(r_ehp[pos]) if pos < len(r_ehp) else em.hp,
                int(r_eblk[pos]) if pos < len(r_eblk) else em.block,
                0,
                em.already_weak,
                em.already_vuln,
                em.slippery,
                em.is_intangible,
            )
            for pos, em in enumerate(ctx.enemies_meta)
        )
    else:
        post_enemies, _post_orbs, post_block, _ = _simulate_eot(best_card_state, ctx)
        post_eot_hits, post_eot_hploss_hits, _ = _collect_eot_hand_effects(
            best_card_state, post_enemies, ctx
        )
        post_unblocked, post_raw_inc, _ = _calc_unblocked_damage(
            post_enemies, ctx.enemies_meta, post_block, best_card_state.buffer, ctx.intangible,
            tainted_added=best_card_state.tainted_added,
            init_back_pos=ctx.init_back_attack_pos,
            cur_back_pos=best_card_state.back_attack_pos,
            eot_hits=post_eot_hits,
            eot_hploss_hits=post_eot_hploss_hits,
            tungsten_rod=ctx.tungsten_rod,
        )
        post_hp_loss = post_unblocked + best_card_state.hp_lost_self
    is_boss = ctx.room_type == "Boss"
    is_elite = ctx.room_type == "Elite"
    is_elite_or_boss = is_boss or is_elite
    max_potions = _safe_int(
        player.get("max_potions")
        or player.get("potion_slots")
        or state.get("max_potions")
        or state.get("potion_slots"),
        3,
    )
    if max_potions <= 0:
        max_potions = 3
    num_held_potions = sum(1 for p in potions if isinstance(p, dict))
    has_full_potion_slots = num_held_potions >= max_potions
    total_enemy_hp = sum(em.hp for em in alive_enemies)
    avail_deck = ctx.draw_pile_count + ctx.discard_pile_count
    status_curse_in_hand = sum(1 for cm in cards_meta if cm.is_status_or_curse)
    can_redraw = avail_deck > 0 and len(cards_meta) > 0
    usable_by_key: dict[str, tuple[dict[str, Any], dict[str, int]]] = {}
    for pkey, p, pvars in usable:
        usable_by_key.setdefault(pkey, (p, pvars))

    # Helper to pick best enemy target for damage or debuff potions
    def _pick_damage_target(dmg: int) -> Optional[int]:
        # Prefer killing the highest-incoming-damage enemy (respecting Intangible and Slippery)!
        killable = [
            em for em in alive_enemies
            if em.hp + em.block <= (min(dmg, 1) if (em.is_intangible or em.slippery > 0) else dmg)
        ]
        if killable:
            best = max(killable, key=lambda e: (e.inc_dmg, -e.hp))
            return best.orig_index
        # Or killing an enemy that survives our card plan with <= dmg HP!
        post_killable = [
            ctx.enemies_meta[pos]
            for pos, pe in enumerate(post_enemies)
            if pe[0] > 0 and (
                pe[0] + pe[1] <= (
                    min(dmg, 1)
                    if (ctx.enemies_meta[pos].is_intangible or (len(pe) > 5 and pe[5] > 0))
                    else dmg
                )
            )
        ]
        if post_killable:
            best = max(post_killable, key=lambda e: (e.inc_dmg, -e.hp))
            return best.orig_index
        clean_targets = [em for em in alive_enemies if not em.is_intangible and em.slippery <= 0]
        pool = clean_targets if clean_targets else [em for em in alive_enemies if not em.is_intangible]
        if not pool:
            pool = alive_enemies
        return max(pool, key=lambda e: (e.inc_dmg, e.hp)).orig_index

    def _pick_weak_target() -> Optional[int]:
        attackers = [em for em in alive_enemies if em.inc_dmg > 0 and not em.already_weak and not em.has_artifact]
        if attackers:
            return max(attackers, key=lambda e: e.inc_dmg).orig_index
        return None

    is_ts_phase1 = any(em.has_adaptable and em.enrage > 0 for em in alive_enemies)
    is_ts_late_phase = any(
        (em.has_adaptable and em.has_painful_stabs) or em.has_nemesis
        for em in alive_enemies
    )

    def _is_dying_adaptable(em: _EnemyMeta) -> bool:
        if not em.has_adaptable:
            return False
        return em.hp <= 55 or post_enemies[em.pos][0] <= 0 or (em.enrage > 0)

    def _pick_vuln_target() -> Optional[int]:
        candidates = [
            em for em in alive_enemies
            if not em.already_vuln
            and not em.has_artifact
            and em.hp > 20
            and not _is_dying_adaptable(em)
        ]
        if candidates:
            return max(candidates, key=lambda e: (e.hp, e.inc_dmg)).orig_index
        return None

    def _pick_debuff_boss_target() -> Optional[int]:
        candidates = [
            em for em in alive_enemies
            if not em.has_artifact and not _is_dying_adaptable(em)
        ]
        if candidates:
            return max(candidates, key=lambda e: (e.hp, e.inc_dmg)).orig_index
        return None

    def _pick_boss_target() -> int:
        return max(alive_enemies, key=lambda e: (e.hp, e.inc_dmg)).orig_index

    is_sandpit_lethal = (
        ctx.sandpit_amount > 0
        and (ctx.sandpit_amount + best_card_state.frantic_escapes_played) <= 1
    )
    is_lethal_threat = (post_hp_loss >= ctx.player_hp) or is_sandpit_lethal
    is_act3_elite = is_elite and ctx.act >= 3
    if is_boss:
        heavy_threshold = 14
        if ctx.player_hp <= 25:
            heavy_threshold = min(heavy_threshold, 10)
        is_heavy_threat = post_hp_loss >= heavy_threshold
    elif is_act3_elite:
        # Act 3 Elites (Mecha Knight / Soul Nexus / 3 Knights) hit for 30-50+ and have 300 HP:
        # allow defensive/survival potions whenever post_hp_loss >= 18 or dropping below 22 HP!
        is_heavy_threat = (
            is_lethal_threat
            or post_hp_loss >= 18
            or (post_hp_loss > 0 and (ctx.player_hp - post_hp_loss) < 22)
            or (has_full_potion_slots and post_hp_loss >= 14)
        )
    elif is_elite:
        # Act 1-2 Elites: reserve potions for Bosses unless preventing death, <15 HP, or full slots.
        elite_survival_trigger = (
            is_lethal_threat
            or (post_hp_loss > 0 and (ctx.player_hp - post_hp_loss) < 15)
            or (has_full_potion_slots and post_hp_loss >= 18)
        )
        is_heavy_threat = elite_survival_trigger
    else:
        heavy_threshold = 28
        is_heavy_threat = post_hp_loss >= heavy_threshold
    if is_sandpit_lethal:
        for spkey in (
            "DROPLET_OF_PRECOGNITION",
            "SWIFT_POTION",
            "ENERGY_POTION",
            "TOUCH_OF_INSANITY",
            "GAMBLERS_BREW",
            "GAMBLER_S_BREW",
            "BOTTLED_POTENTIAL",
            "LIQUID_MEMORIES",
            "SNECKO_OIL",
            "CLARITY",
            "CLARITY_EXTRACT",
            "DISTILLED_CHAOS",
        ):
            if spkey not in usable_by_key:
                continue
            p, _pvars = usable_by_key[spkey]
            if spkey == "DROPLET_OF_PRECOGNITION" and ctx.draw_pile_count <= 0:
                continue
            if spkey in ("SWIFT_POTION", "GAMBLERS_BREW", "GAMBLER_S_BREW", "BOTTLED_POTENTIAL", "DISTILLED_CHAOS") and avail_deck <= 0:
                continue
            if spkey == "LIQUID_MEMORIES" and ctx.discard_pile_count <= 0:
                continue
            if spkey == "TOUCH_OF_INSANITY" and not any(not cm.is_status_or_curse and cm.cost >= 1 for cm in cards_meta):
                continue
            return _make_potion_action(p)

    # 0.5. GAMBLER'S BREW / BOTTLED POTENTIAL for bricked hands (>= 2 Status/Curse cards) in Boss or Act 3 Elite
    if (is_boss or (is_act3_elite and status_curse_in_hand >= 3)) and status_curse_in_hand >= 2 and can_redraw:
        for gkey in ("GAMBLERS_BREW", "GAMBLER_S_BREW", "BOTTLED_POTENTIAL"):
            if gkey in usable_by_key:
                return _make_potion_action(usable_by_key[gkey][0])
    # Act 1-2 Elite rooms: strictly gate potion use to survival emergencies / full-slots heavy damage
    if is_elite and not is_act3_elite and not (is_lethal_threat or is_heavy_threat):
        return None
    if is_lethal_threat or is_heavy_threat:
        # Check offensive damage potions first if they KILL an attacking enemy and save us!
        for pkey, p, pvars in usable:
            if pkey in ("FIRE_POTION", "POTION_SHAPED_ROCK"):
                dmg = pvars.get("damage", 20 if pkey == "FIRE_POTION" else 15)
                for pos, pe in enumerate(post_enemies):
                    em = ctx.enemies_meta[pos]
                    eff_dmg = min(dmg, 1) if (em.is_intangible or (len(pe) > 5 and pe[5] > 0)) else dmg
                    if pe[0] > 0 and em.inc_dmg > 0 and pe[0] + pe[1] <= eff_dmg:
                        return _make_potion_action(p, em.orig_index)
            elif pkey in ("EXPLOSIVE_AMPOULE", "EXPLOSIVE_POTION"):
                dmg = pvars.get("damage", 10)
                kills_attacker = any(
                    post_enemies[pos][0] > 0
                    and ctx.enemies_meta[pos].inc_dmg > 0
                    and post_enemies[pos][0] + post_enemies[pos][1] <= (
                        min(dmg, 1)
                        if (ctx.enemies_meta[pos].is_intangible or (len(post_enemies[pos]) > 5 and post_enemies[pos][5] > 0))
                        else dmg
                    )
                    for pos in range(len(post_enemies))
                )
                if kills_attacker:
                    return _make_potion_action(p)

        # Survival potions ranked by effectiveness (no narrow fight-type gates!)
        survival_order = [
            "GHOST_IN_A_JAR",
            "LUCKY_TONIC",
            "BLOCK_POTION",
            "SHIP_IN_A_BOTTLE",
            "FORTIFIER",
            "SHACKLING_POTION",
            "BEETLE_JUICE",
            "POTION_OF_BINDING",
            "WEAK_POTION",
            "FOCUS_POTION",
            "DEXTERITY_POTION",
            "SPEED_POTION",
            "HEART_OF_IRON",
            "FYSH_OIL",
            "BLOOD_POTION",
            "AMBERGRIS",
            "REGEN_POTION",
            "GAMBLERS_BREW",
            "GAMBLER_S_BREW",
            "BOTTLED_POTENTIAL",
            "DROPLET_OF_PRECOGNITION",
            "ESSENCE_OF_DARKNESS",
            "ENERGY_POTION",
            "TOUCH_OF_INSANITY",
            "CURE_ALL",
            "RADIANT_TINCTURE",
            "SKILL_POTION",
            "POWER_POTION",
            "SWIFT_POTION",
            "CLARITY",
            "CLARITY_EXTRACT",
            "LIQUID_MEMORIES",
            "STABLE_SERUM",
            "DUPLICATOR",
            "DUPLICATION_POTION",
            "BLESSING_OF_THE_FORGE",
            "DISTILLED_CHAOS",
            "SNECKO_OIL",
            "LIQUID_BRONZE",
            "ENTROPIC_BREW",
        ]
        has_block_card = any(cm.can_play and cm.block > 0 for cm in cards_meta)

        for skey in survival_order:
            if skey not in usable_by_key:
                continue
            p, _pvars = usable_by_key[skey]
            if skey == "FORTIFIER":
                # Triple block once we have block; if currently 0 and we have a block card,
                # let the card planner play block first, then pop Fortifier on the next action.
                if init_block >= 5:
                    return _make_potion_action(p)
                if init_block >= 1 and (is_lethal_threat or not has_block_card):
                    return _make_potion_action(p)
                continue
            if skey in ("WEAK_POTION", "BEETLE_JUICE"):
                tgt = _pick_weak_target()
                if tgt is not None:
                    return _make_potion_action(p, tgt)
                continue
            if skey == "SHACKLING_POTION":
                if not any(em.inc_dmg > 0 and not em.has_artifact for em in alive_enemies):
                    continue
                return _make_potion_action(p)
            if skey == "POTION_OF_BINDING":
                if not any(not em.has_artifact for em in alive_enemies):
                    continue
                return _make_potion_action(p)
            if skey in ("GAMBLERS_BREW", "GAMBLER_S_BREW", "BOTTLED_POTENTIAL"):
                # Don't wipe a healthy hand (e.g. Echo Form at 69/82 HP) unless lethal, bricked, or no block vs >=24 dmg
                if can_redraw and (
                    is_lethal_threat
                    or status_curse_in_hand >= 2
                    or (not has_block_card and post_hp_loss >= 24)
                ):
                    return _make_potion_action(p)
                continue
            if skey == "DROPLET_OF_PRECOGNITION":
                if ctx.draw_pile_count > 0:
                    return _make_potion_action(p)
                continue
            if skey == "TOUCH_OF_INSANITY":
                if any(not cm.is_status_or_curse and cm.cost >= 1 for cm in cards_meta):
                    return _make_potion_action(p)
                continue
            if skey == "STABLE_SERUM":
                if any(not cm.is_status_or_curse for cm in cards_meta):
                    return _make_potion_action(p)
                continue
            if skey == "LIQUID_MEMORIES":
                if ctx.discard_pile_count > 0:
                    return _make_potion_action(p)
                continue
            if skey == "DISTILLED_CHAOS":
                if avail_deck > 0:
                    return _make_potion_action(p)
                continue
            if skey == "SNECKO_OIL":
                if avail_deck > 0 or len(cards_meta) > 0:
                    return _make_potion_action(p)
                continue
            if skey == "BLESSING_OF_THE_FORGE":
                if any(not cm.upgraded and not cm.is_status_or_curse for cm in cards_meta):
                    return _make_potion_action(p)
                continue
            if skey in ("DUPLICATOR", "DUPLICATION_POTION"):
                if any(cm.can_play and cm.cost <= init_energy and not cm.is_status_or_curse for cm in cards_meta):
                    return _make_potion_action(p)
                continue
            return _make_potion_action(p)

        # Desperation lethal fallback: NEVER die holding a usable potion!
        if is_lethal_threat:
            for dkey in (
                "POTION_OF_CAPACITY",
                "ATTACK_POTION",
                "COLORLESS_POTION",
                "STRENGTH_POTION",
                "GIGANTIFICATION_POTION",
                "FLEX_POTION",
                "FIRE_POTION",
                "POTION_SHAPED_ROCK",
                "EXPLOSIVE_AMPOULE",
                "EXPLOSIVE_POTION",
            ):
                if dkey not in usable_by_key:
                    continue
                p, _pvars = usable_by_key[dkey]
                if dkey in ("FIRE_POTION", "POTION_SHAPED_ROCK"):
                    default_dmg = 15 if dkey == "POTION_SHAPED_ROCK" else 20
                    return _make_potion_action(p, _pick_damage_target(_pvars.get("damage", default_dmg)))
                return _make_potion_action(p)

    # Act 3 Elite proactive budget: allow 1 high-impact scaling/offensive potion on R1-4
    # when holding >=2 potions, HP <= 50, or taking >= 16 damage (preserves rest for Act 3 Boss!)
    if is_act3_elite:
        allow_act3_elite_proactive = (
            combat_potions_used == 0
            and ctx.round_num <= 4
            and (num_held_potions >= 2 or ctx.player_hp <= 50 or post_hp_loss >= 16)
        )
        if not allow_act3_elite_proactive:
            return None
        for ekey in (
            "FOCUS_POTION",
            "DEXTERITY_POTION",
            "POTION_OF_CAPACITY",
            "POWER_POTION",
            "CLARITY",
            "CLARITY_EXTRACT",
            "HEART_OF_IRON",
            "ESSENCE_OF_DARKNESS",
            "STRENGTH_POTION",
            "FYSH_OIL",
            "LIQUID_BRONZE",
            "BLESSING_OF_THE_FORGE",
            "CURE_ALL",
            "RADIANT_TINCTURE",
        ):
            if ekey not in usable_by_key:
                continue
            p, _pvars = usable_by_key[ekey]
            if ekey == "BLESSING_OF_THE_FORGE" and not any(
                not cm.upgraded and not cm.is_status_or_curse for cm in cards_meta
            ):
                continue
            return _make_potion_action(p)
        # High-value offensive burst on Act 3 Elite (e.g. Gigantification + Sunder/Shatter on Mecha Knight!)
        has_unprot = any(not em.is_intangible and em.slippery <= 0 for em in alive_enemies)
        if has_unprot and total_enemy_hp > 40:
            if "GIGANTIFICATION_POTION" in usable_by_key and any(
                cm.can_play and cm.card_type == "Attack" and cm.cost <= init_energy and cm.base_damage >= 14
                for cm in cards_meta
            ):
                return _make_potion_action(usable_by_key["GIGANTIFICATION_POTION"][0])
            if "FLEX_POTION" in usable_by_key:
                p_atk = sum(
                    cm.base_damage * cm.base_hits
                    for cm in cards_meta
                    if cm.can_play and cm.card_type == "Attack" and cm.cost <= init_energy
                )
                if p_atk >= 14:
                    return _make_potion_action(usable_by_key["FLEX_POTION"][0])
            if num_held_potions >= 2:
                for okey in ("FIRE_POTION", "POTION_SHAPED_ROCK", "EXPLOSIVE_AMPOULE", "EXPLOSIVE_POTION"):
                    if okey in usable_by_key:
                        p, pvars = usable_by_key[okey]
                        if okey in ("FIRE_POTION", "POTION_SHAPED_ROCK"):
                            default_dmg = 15 if okey == "POTION_SHAPED_ROCK" else 20
                            return _make_potion_action(p, _pick_damage_target(pvars.get("damage", default_dmg)))
                        return _make_potion_action(p)
        return None

    # Reserve non-emergency scaling/utility/offensive potions strictly for Boss rooms!
    if not is_boss:
        return None

    # 1.5. HEAL / REGEN POTIONS when wounded (any room type)
    if ctx.player_hp <= int(ctx.player_max_hp * 0.55):
        for hkey in ("REGEN_POTION", "BLOOD_POTION", "AMBERGRIS"):
            if hkey in usable_by_key:
                return _make_potion_action(usable_by_key[hkey][0])

    # 1.75. Multi-turn defensive debuff potions (Weak Potion / Beetle Juice) on heavy Boss/Elite attacks (>= 18 raw)
    big_unweak_attackers = [
        em for em in alive_enemies
        if em.inc_dmg >= 18 and not em.already_weak and not em.has_artifact and not (em.has_adaptable and em.enrage > 0)
    ]
    if big_unweak_attackers and (post_hp_loss >= 6 or post_raw_inc >= 20):
        best_big = max(big_unweak_attackers, key=lambda e: e.inc_dmg)
        for dkey in ("BEETLE_JUICE", "WEAK_POTION"):
            if dkey in usable_by_key:
                return _make_potion_action(usable_by_key[dkey][0], best_big.orig_index)

    # 2. SCALING / UTILITY POTIONS ON ROUND 1-3 OF ANY BOSS OR ELITE FIGHT
    if is_elite_or_boss and (ctx.round_num <= 3 or is_ts_late_phase):
        scaling_priority = [
            "FOCUS_POTION",
            "POTION_OF_CAPACITY",
            "POWER_POTION",
            "ESSENCE_OF_DARKNESS",
            "DEXTERITY_POTION",
            "STRENGTH_POTION",
            "FYSH_OIL",
            "HEART_OF_IRON",
            "LIQUID_BRONZE",
            "BLESSING_OF_THE_FORGE",
            "ENTROPIC_BREW",
            "RADIANT_TINCTURE",
            "CURE_ALL",
            "CLARITY",
            "CLARITY_EXTRACT",
            "POTION_OF_BINDING",
            "POWDERED_DEMISE",
            "MAZALETHS_GIFT",
            "MAZALETH_S_GIFT",
            "OROBIC_ACID",
            "COSMIC_CONCOCTION",
            "SOLDIERS_STEW",
            "SOLDIER_S_STEW",
            "TOUCH_OF_INSANITY",
            "DROPLET_OF_PRECOGNITION",
            "PRECISION_POTION",
            "CRYSTALLINE_EUPHORIA",
            "POT_OF_GHOULS",
            "STABLE_SERUM",
            "DISTILLED_CHAOS",
            "DUPLICATOR",
            "DUPLICATION_POTION",
            "ENERGY_POTION",
            "SWIFT_POTION",
            "SKILL_POTION",
            "ATTACK_POTION",
            "COLORLESS_POTION",
            "LIQUID_MEMORIES",
            "SNECKO_OIL",
        ]

        for skey in scaling_priority:
            if skey not in usable_by_key:
                continue
            p, _pvars = usable_by_key[skey]
            if skey == "BLESSING_OF_THE_FORGE":
                if not any(not cm.upgraded and not cm.is_status_or_curse for cm in cards_meta):
                    continue
            elif skey in ("CURE_ALL", "ENERGY_POTION"):
                if is_ts_phase1 and init_energy >= 5:
                    continue
            elif skey == "POWDERED_DEMISE":
                tgt = _pick_debuff_boss_target()
                if tgt is None:
                    continue
                return _make_potion_action(p, tgt)
            elif skey == "POTION_OF_BINDING":
                if is_ts_phase1 or not any(not em.has_artifact and not em.is_intangible for em in alive_enemies):
                    continue
            elif skey == "TOUCH_OF_INSANITY":
                has_cost2 = any(not cm.is_status_or_curse and cm.cost >= 2 for cm in cards_meta)
                has_cost1 = any(not cm.is_status_or_curse and cm.cost >= 1 for cm in cards_meta)
                if not (has_cost2 or (ctx.round_num >= 2 and has_cost1)):
                    continue
            elif skey == "STABLE_SERUM":
                has_retainable = any((not cm.is_status_or_curse) or cm.is_frantic_escape for cm in cards_meta)
                if not has_retainable:
                    continue
            elif skey == "DROPLET_OF_PRECOGNITION":
                if ctx.draw_pile_count <= 0:
                    continue
            elif skey == "LIQUID_MEMORIES":
                if ctx.discard_pile_count <= 0:
                    continue
            elif skey == "DISTILLED_CHAOS":
                if avail_deck <= 0:
                    continue
            elif skey == "SNECKO_OIL":
                # Use Snecko Oil once cheap cards are spent (0 energy -> free 0-cost draws),
                # when hand has statuses/no playable cards, or when hand is already expensive.
                playable_now = [cm for cm in cards_meta if cm.can_play and cm.cost <= init_energy and not cm.is_status_or_curse]
                avg_cost = (sum(cm.cost for cm in playable_now) / len(playable_now)) if playable_now else 99.0
                if avail_deck <= 0 or (init_energy > 0 and playable_now and avg_cost < 1.5 and status_curse_in_hand == 0):
                    continue
            elif skey in ("DUPLICATOR", "DUPLICATION_POTION"):
                if not any(cm.can_play and cm.cost <= init_energy and not cm.is_status_or_curse for cm in cards_meta):
                    continue
            elif skey == "SWIFT_POTION":
                if avail_deck <= 0:
                    continue
            return _make_potion_action(p)

    # 2.5. Late-round utility potions in Boss/Elite (e.g. Touch of Insanity / Stable Serum drawn after R3)
    if is_elite_or_boss and ctx.round_num > 3:
        if "TOUCH_OF_INSANITY" in usable_by_key and any(not cm.is_status_or_curse and cm.cost >= 1 for cm in cards_meta):
            return _make_potion_action(usable_by_key["TOUCH_OF_INSANITY"][0])
        if "STABLE_SERUM" in usable_by_key and any((not cm.is_status_or_curse) or cm.is_frantic_escape for cm in cards_meta):
            return _make_potion_action(usable_by_key["STABLE_SERUM"][0])
    # 3. OFFENSIVE POTIONS (Kill-securing in any fight, or Boss/Elite when enemies have > 20 HP)
    playable_attack_dmg = sum(
        cm.base_damage * cm.base_hits
        for cm in cards_meta
        if cm.can_play and cm.card_type == "Attack" and cm.cost <= init_energy
    )
    has_enemy_over_20 = any(em.hp > 20 for em in alive_enemies)
    surviving_after_cards = [
        (pos, pe) for pos, pe in enumerate(post_enemies) if pe[0] > 0
    ]

    has_unprotected_target = any(
        not em.is_intangible and em.slippery <= 0 and not (em.is_asleep and em.inc_dmg == 0)
        for em in alive_enemies
    )
    for pkey, p, pvars in usable:
        if pkey in ("FIRE_POTION", "POTION_SHAPED_ROCK"):
            dmg = pvars.get("damage", 20 if pkey == "FIRE_POTION" else 15)
            # Secures total combat lethal (respecting Intangible / Slippery!)
            if len(surviving_after_cards) == 1:
                pos, pe = surviving_after_cards[0]
                eff_dmg = min(dmg, 1) if (ctx.enemies_meta[pos].is_intangible or (len(pe) > 5 and pe[5] > 0)) else dmg
                if pe[0] + pe[1] <= eff_dmg:
                    return _make_potion_action(p, ctx.enemies_meta[pos].orig_index)
            # Secures a kill on any attacking enemy
            for pos, pe in surviving_after_cards:
                em = ctx.enemies_meta[pos]
                eff_dmg = min(dmg, 1) if (em.is_intangible or (len(pe) > 5 and pe[5] > 0)) else dmg
                if em.inc_dmg > 0 and pe[0] + pe[1] <= eff_dmg:
                    return _make_potion_action(p, em.orig_index)
            # Boss/Elite push ONLY when an enemy is not Slippery/Intangible and not Test Subject Phase 1
            if is_elite_or_boss and not is_ts_phase1 and has_unprotected_target and (has_enemy_over_20 or total_enemy_hp > 20):
                return _make_potion_action(p, _pick_damage_target(dmg))
        elif pkey in ("EXPLOSIVE_AMPOULE", "EXPLOSIVE_POTION"):
            dmg = pvars.get("damage", 10)
            def _eff_aoe(pos: int, pe: list[Any]) -> int:
                return min(dmg, 1) if (ctx.enemies_meta[pos].is_intangible or (len(pe) > 5 and pe[5] > 0)) else dmg
            kills_all = bool(surviving_after_cards) and all(
                pe[0] + pe[1] <= _eff_aoe(pos, pe) for pos, pe in surviving_after_cards
            )
            kills = sum(
                1 for pos, pe in surviving_after_cards
                if pe[0] + pe[1] <= _eff_aoe(pos, pe)
            )
            kills_attacker = any(
                ctx.enemies_meta[pos].inc_dmg > 0 and pe[0] + pe[1] <= _eff_aoe(pos, pe)
                for pos, pe in surviving_after_cards
            )
            if kills_all or kills >= 2 or kills_attacker or (is_elite_or_boss and not is_ts_phase1 and has_unprotected_target and total_enemy_hp > 20):
                return _make_potion_action(p)

        elif pkey == "VULNERABLE_POTION":
            tgt = _pick_vuln_target()
            if tgt is not None:
                tgt_em = next((e for e in alive_enemies if e.orig_index == tgt), None)
                if tgt_em is not None and (tgt_em.is_intangible or tgt_em.slippery >= 3):
                    continue
                if is_elite_or_boss:
                    return _make_potion_action(p, tgt)
                if playable_attack_dmg >= 10:
                    return _make_potion_action(p, tgt)

        elif pkey == "GIGANTIFICATION_POTION":
            rust_act = (rust_eot or {}).get("best_card_action")
            rust_will_attack = True
            if isinstance(rust_act, tuple):
                if rust_act[0] != "play_card":
                    rust_will_attack = False
                else:
                    rci = rust_act[1].get("card_index")
                    rcm = next((c for c in cards_meta if c.card_index == rci), None)
                    if rcm is not None and rcm.card_type != "Attack":
                        rust_will_attack = False
            has_atk = any(
                cm.can_play and cm.card_type == "Attack" and cm.cost <= init_energy and cm.base_damage >= 8
                for cm in cards_meta
            )
            if has_atk and rust_will_attack and not is_ts_phase1 and has_unprotected_target and (is_elite_or_boss and total_enemy_hp > 20):
                return _make_potion_action(p)

        elif pkey == "FLEX_POTION":
            rust_act = (rust_eot or {}).get("best_card_action")
            rust_will_attack = True
            if isinstance(rust_act, tuple):
                if rust_act[0] != "play_card":
                    rust_will_attack = False
                else:
                    rci = rust_act[1].get("card_index")
                    rcm = next((c for c in cards_meta if c.card_index == rci), None)
                    if rcm is not None and rcm.card_type != "Attack":
                        rust_will_attack = False
            if playable_attack_dmg >= 10 and rust_will_attack and not is_ts_phase1 and has_unprotected_target and (is_elite_or_boss and total_enemy_hp > 20):
                return _make_potion_action(p)
        elif pkey == "POISON_POTION":
            if is_elite_or_boss and total_enemy_hp > 20:
                tgt = _pick_debuff_boss_target()
                if tgt is not None:
                    return _make_potion_action(p, tgt)
    return None


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
# Lightweight per-combat tracker for cross-action state not directly exposed in JSON:
# - Surrounded / Back Attack facing (RunSimulator.cs shows "Back Attack" on both enemies;
#   STS2 starts facing right = highest-index enemy and flips on targeted cards/potions).
# - Potions used on the current turn (for Elite Turn 1 potion conservation).
_COMBAT_TRACKER: dict[str, Any] = {
    "combat_key": None,
    "last_round": 0,
    "last_total_hp": 0,
    "last_state_sig": None,
    "facing_before_action": None,
    "facing_after_action": None,
    "potions_used_before_action": 0,
    "potions_used_after_action": 0,
    "combat_potions_used_before_action": 0,
    "combat_potions_used_after_action": 0,
    "cards_played_before_action": 0,
    "cards_played_after_action": 0,
    "combat_cards_played_before_action": 0,
    "combat_cards_played_after_action": 0,
    "attacks_played_before_action": 0,
    "attacks_played_after_action": 0,
    "skills_played_before_action": 0,
    "skills_played_after_action": 0,
    "combat_skills_played_before_action": 0,
    "combat_skills_played_after_action": 0,
    "combat_powers_played_before_action": 0,
    "combat_powers_played_after_action": 0,
    "combat_block_cards_played_before_action": 0,
    "combat_block_cards_played_after_action": 0,
    "once_ench_used_before_action": set(),
    "once_ench_used_after_action": set(),
}
def choose_combat_action(
    state: dict[str, Any],
    card_info_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
    rust_override: Optional[tuple[tuple[str, dict[str, Any]], Any]] = None,
) -> tuple[str, dict[str, Any]]:
    """Choose the best single combat action for the current `combat_play` state.

    Returns:
        `(action_name, args)` where `action_name` is `"play_card"`,
        `"use_potion"`, or `"end_turn"`.
    """
    enemies_raw = state.get("enemies") or []
    if not enemies_raw:
        if rust_override is not None:
            return rust_override[0]
        return ("end_turn", {})

    if rust_override is None and _use_entity_v2_enabled():
        v2_policy = _get_entity_v2_policy()
        if v2_policy is not None:
            return v2_policy(state, card_info_fn)

    player = state.get("player") or {}
    context = state.get("context") or {}

    energy = max(0, _safe_int(state.get("energy"), 0))
    round_num = max(1, _safe_int(state.get("round"), 1))
    player_hp = max(1, _safe_int(player.get("hp"), 50))
    player_max_hp = max(player_hp, _safe_int(player.get("max_hp"), player_hp))
    player_block = max(0, _safe_int(player.get("block"), 0))
    room_type = _text(context.get("room_type", "Monster")) or "Monster"
    draw_pile_raw = state.get("draw_pile")
    discard_pile_raw = state.get("discard_pile")
    draw_pile_count = max(
        0,
        _safe_int(state.get("draw_pile_count"), 0),
        len(draw_pile_raw) if isinstance(draw_pile_raw, list) else 0,
    )
    discard_pile_count = max(
        0,
        _safe_int(state.get("discard_pile_count"), 0),
        len(discard_pile_raw) if isinstance(discard_pile_raw, list) else 0,
    )

    # Parse player powers & relics
    p_powers = _parse_powers(state.get("player_powers"))
    relics, relic_vars, relic_counters = _parse_relics(player)

    focus = _has_power(p_powers, "FOCUS")
    buffer = _has_power(p_powers, "BUFFER")
    intangible = _has_power(p_powers, "INTANGIBLE") > 0
    has_artifact = _has_power(p_powers, "ARTIFACT") > 0
    electrodynamics = _has_power(p_powers, "ELECTRODYNAMICS") > 0
    storm_stacks = _has_power(p_powers, "STORM")
    thunder_stacks = _has_power(p_powers, "THUNDER")
    consuming_shadow = _has_power(p_powers, "CONSUMING_SHADOW") > 0
    hailstorm_dmg = _has_power(p_powers, "HAILSTORM")
    subroutine_stacks = _has_power(p_powers, "SUBROUTINE")
    smokestack_dmg = _has_power(p_powers, "SMOKESTACK")
    trash_to_treasure_stacks = _has_power(p_powers, "TRASH_TO_TREASURE")
    sandpit_amount = _has_power(p_powers, "SANDPIT")
    is_surrounded = _has_power(p_powers, "SURROUNDED") > 0
    loop_stacks = max(0, _has_power(p_powers, "LOOP"))
    coolant_stacks = max(0, _has_power(p_powers, "COOLANT"))
    echo_form_stacks = max(0, _has_power(p_powers, "ECHO_FORM"))
    retains_block = (
        _has_power(p_powers, "BARRICADE", "BLUR") > 0
        or "CALIPERS" in relics
    )
    passive_block_extra = (
        _has_power(p_powers, "PLATING", "PLATED_ARMOR")
        + _has_power(p_powers, "METALLICIZE")
    )
    double_next_card = max(0, _has_power(p_powers, "DUPLICATION", "DUPLICATOR"))
    double_power_next = _has_power(p_powers, "AMPLIFY", "SIGNAL_BOOST") > 0
    free_power_next = _has_power(p_powers, "SYNTHESIS", "FREE_POWER") > 0
    triple_next_attack = _has_power(p_powers, "GIGANTIFICATION") > 0
    bullet_time = False
    # Parse orbs & orb slots
    init_orbs, orb_slots = _parse_orbs(state, player, focus)

    # Parse enemies
    enemies_meta: list[_EnemyMeta] = []
    for pos, e in enumerate(enemies_raw):
        if not isinstance(e, dict):
            continue
        ehp = max(0, _safe_int(e.get("hp"), 0))
        emhp = max(ehp, _safe_int(e.get("max_hp"), ehp))
        eblk = max(0, _safe_int(e.get("block"), 0))
        eidx = _safe_int(e.get("index"), pos)
        raw_epowers = e.get("powers") or []
        epowers = _parse_powers(raw_epowers)
        tainted_on_skill = 0
        tainted_on_power = 0
        tainted_on_attack = 0
        for pw in raw_epowers:
            if not isinstance(pw, dict):
                continue
            pkey = _norm_key(pw.get("id", ""), pw.get("name", ""))
            pdesc = _text(pw.get("description", "")).lower()
            pamt = max(1, _safe_int(pw.get("amount"), 1))
            if pkey in ("VITAL_SPARK", "VITAL_SPARK_POWER"):
                tainted_on_skill += pamt
            elif "TAINTED" in pkey or "tainted" in pdesc:
                if "skill" in pdesc and "power" not in pdesc and "attack" not in pdesc:
                    tainted_on_skill += pamt
                elif "power" in pdesc and "skill" not in pdesc:
                    tainted_on_power += pamt
                elif "attack" in pdesc and "skill" not in pdesc:
                    tainted_on_attack += pamt
                else:
                    tainted_on_skill += pamt
                    tainted_on_power += pamt
                    tainted_on_attack += pamt
        inc_dmg, attacks = _parse_enemy_intents(e, intangible=intangible)
        e_is_buffing = any(
            isinstance(it, dict) and "buff" in _text(it.get("type", "")).lower()
            for it in (e.get("intents") or [])
        )
        enemies_meta.append(
            _EnemyMeta(
                pos=len(enemies_meta),
                orig_index=eidx,
                name=_text(e.get("name", "")),
                hp=ehp,
                max_hp=emhp,
                block=eblk,
                inc_dmg=inc_dmg,
                attacks=attacks,
                already_weak=_has_power(epowers, "WEAK") > 0,
                already_vuln=_has_power(epowers, "VULNERABLE") > 0,
                is_minion=_has_power(epowers, "MINION") > 0,
                has_thorns=_has_power(epowers, "THORNS"),
                has_artifact=_has_power(epowers, "ARTIFACT") > 0,
                sharp_hide=_has_power(epowers, "SHARP_HIDE"),
                withering_presence=_has_power(epowers, "WITHERING_PRESENCE"),
                tainted_on_skill=tainted_on_skill,
                tainted_on_power=tainted_on_power,
                tainted_on_attack=tainted_on_attack,
                has_illusion=_has_power(epowers, "ILLUSION") > 0,
                plow_amount=(
                    (_has_power(epowers, "PLOW") or 150)
                    if ("PLOW" in epowers or "PLOW_POWER" in epowers)
                    else 0
                ),
                has_infested=_has_power(epowers, "INFESTED") > 0,
                slippery=max(0, _has_power(epowers, "SLIPPERY")),
                has_slow=("SLOW" in epowers or "SLOW_POWER" in epowers),
                is_intangible=_has_power(epowers, "INTANGIBLE") > 0,
                has_nemesis=("NEMESIS" in epowers or "NEMESIS_POWER" in epowers),
                has_crab_rage=_has_power(epowers, "CRAB_RAGE") > 0,
                enrage=max(0, _has_power(epowers, "ENRAGE")),
                has_back_attack=_has_power(epowers, "BACK_ATTACK", "BACK_ATTACK_LEFT", "BACK_ATTACK_RIGHT") > 0,
                has_adaptable=("ADAPTABLE" in epowers or "ADAPTABLE_POWER" in epowers),
                has_painful_stabs=("PAINFUL_STABS" in epowers or "PAINFUL_STABS_POWER" in epowers),
                is_buffing=e_is_buffing,
                strength=_has_power(epowers, "STRENGTH"),
                is_asleep=_has_power(epowers, "ASLEEP", "SLUMBER") > 0,
                steam_eruption=max(0, _has_power(epowers, "STEAM_ERUPTION")),
            )
        )
        if ehp > 0:
            e_sandpit = _has_power(epowers, "SANDPIT")
            if e_sandpit > 0:
                sandpit_amount = min(sandpit_amount, e_sandpit) if sandpit_amount > 0 else e_sandpit

    alive_meta = [em for em in enemies_meta if em.hp > 0]
    if not alive_meta:
        return ("end_turn", {})

    # Build TurnContext
    ctx = _TurnContext()
    ctx.player_hp = player_hp
    ctx.player_max_hp = player_max_hp
    ctx.room_type = room_type
    ctx.round_num = round_num
    ctx.act = _safe_int(context.get("act") or state.get("act"), 1)
    if room_type == "Boss":
        ctx.fight_mult = 1.45
    elif room_type == "Elite":
        ctx.fight_mult = 1.25
    else:
        ctx.fight_mult = 1.0
    ctx.round_mult = 1.15 if round_num <= 2 else (1.0 if round_num <= 4 else 0.75)
    ctx.intangible = intangible
    ctx.has_artifact = has_artifact
    ctx.passive_block_extra = passive_block_extra
    ctx.has_orichalcum = "ORICHALCUM" in relics or any("ORICHALCUM" in rk for rk in relics)
    ctx.has_cables = "GOLD_PLATED_CABLES" in relics or "CABLES" in relics
    ctx.retains_block = retains_block
    ctx.draw_pile_count = draw_pile_count
    ctx.discard_pile_count = discard_pile_count
    ctx.enemies_meta = enemies_meta
    ctx.total_init_enemy_hp = sum(em.hp for em in alive_meta)
    ctx.sandpit_amount = sandpit_amount
    ctx.has_non_minion_init = any(not em.is_minion for em in alive_meta)
    ctx.has_adaptable_init = any(em.has_adaptable for em in alive_meta)
    ctx.has_infested_init = any(em.has_infested for em in alive_meta)
    ctx.is_surrounded = is_surrounded and len(alive_meta) >= 2
    ctx.init_focus = focus
    ctx.init_buffer = buffer
    ctx.init_orb_slots = orb_slots
    ctx.init_echo_form_stacks = echo_form_stacks
    ctx.init_loop_stacks = loop_stacks
    ctx.init_coolant_stacks = coolant_stacks

    # Parse top STS2 combat relics
    if "TUNGSTEN_ROD" in relics:
        tr_vars = relic_vars.get("TUNGSTEN_ROD", {})
        ctx.tungsten_rod = max(1, tr_vars.get("hplossreduction", 1))
    ctx.has_ice_cream = "ICE_CREAM" in relics
    ctx.has_mummified_hand = "MUMMIFIED_HAND" in relics
    ctx.has_art_of_war = "ART_OF_WAR" in relics
    if "STURDY_CLAMP" in relics:
        ctx.sturdy_clamp_block = max(1, relic_vars.get("STURDY_CLAMP", {}).get("block", 10))
    if "PARRYING_SHIELD" in relics:
        ps_vars = relic_vars.get("PARRYING_SHIELD", {})
        ctx.parrying_shield_block = max(1, ps_vars.get("block", 10))
        ctx.parrying_shield_dmg = max(1, ps_vars.get("damage", 6))
    if "ORNAMENTAL_FAN" in relics:
        of_vars = relic_vars.get("ORNAMENTAL_FAN", {})
        ctx.has_ornamental_fan = True
        ctx.fan_cards = max(1, of_vars.get("cards", 3))
        ctx.fan_block = max(1, of_vars.get("block", 4))
    if "KUNAI" in relics:
        ku_vars = relic_vars.get("KUNAI", {})
        ctx.has_kunai = True
        ctx.kunai_cards = max(1, ku_vars.get("cards", 3))
        ctx.kunai_dex = max(1, ku_vars.get("dexteritypower", 1))
    if "SHURIKEN" in relics:
        sh_vars = relic_vars.get("SHURIKEN", {})
        ctx.has_shuriken = True
        ctx.shuriken_cards = max(1, sh_vars.get("cards", 3))
        ctx.shuriken_str = max(1, sh_vars.get("strengthpower", 1))
    if "LETTER_OPENER" in relics:
        lo_vars = relic_vars.get("LETTER_OPENER", {})
        ctx.has_letter_opener = True
        ctx.letter_opener_cards = max(1, lo_vars.get("cards", 3))
        ctx.letter_opener_dmg = max(1, lo_vars.get("damage", 5))
    if "TUNING_FORK" in relics:
        tf_vars = relic_vars.get("TUNING_FORK", {})
        ctx.has_tuning_fork = True
        ctx.tuning_fork_cards = max(1, tf_vars.get("cards", 10))
        ctx.tuning_fork_block = max(1, tf_vars.get("block", 7))
    if "PERMAFROST" in relics:
        pf_vars = relic_vars.get("PERMAFROST", {})
        ctx.has_permafrost = True
        ctx.permafrost_block = max(1, pf_vars.get("block", 6))
    ctx.has_pen_nib = "PEN_NIB" in relics
    init_pen_nib_counter = relic_counters.get("PEN_NIB", -1) if ctx.has_pen_nib else -1
    ctx.pen_nib_ready = ctx.has_pen_nib and init_pen_nib_counter == 9
    ctx.has_vambrace = "VAMBRACE" in relics

    deck_raw = player.get("deck") or []
    hand_raw_for_powers = state.get("hand") or []
    ctx.deck_power_count = max(
        sum(1 for c in deck_raw if isinstance(c, dict) and _text(c.get("type", "")) == "Power"),
        sum(1 for c in hand_raw_for_powers if isinstance(c, dict) and _text(c.get("type", "")) == "Power"),
    )
    # Update lightweight per-combat tracker (idempotent if called twice on identical state)
    hand_raw = state.get("hand") or []
    potions_raw = player.get("potions") or state.get("potions") or []
    combat_key = (
        context.get("act"),
        context.get("floor"),
        _text(context.get("encounter", "")),
        room_type,
        tuple((em.name, em.max_hp) for em in enemies_meta),
    )
    cur_state_sig = (
        combat_key,
        round_num,
        energy,
        player_block,
        ctx.total_init_enemy_hp,
        tuple(em.inc_dmg for em in alive_meta),
        len(hand_raw),
        len(potions_raw),
    )
    is_same_combat = (
        combat_key == _COMBAT_TRACKER["combat_key"]
        and round_num >= _COMBAT_TRACKER["last_round"]
        and not (
            round_num == 1
            and _COMBAT_TRACKER["last_round"] == 1
            and ctx.total_init_enemy_hp > _COMBAT_TRACKER["last_total_hp"]
        )
    )
    if is_same_combat and cur_state_sig == _COMBAT_TRACKER["last_state_sig"]:
        cur_facing_orig = _COMBAT_TRACKER["facing_before_action"]
        potions_used_this_turn = _COMBAT_TRACKER["potions_used_before_action"]
        combat_potions_used = _COMBAT_TRACKER["combat_potions_used_before_action"]
        cards_played_this_turn = _COMBAT_TRACKER["cards_played_before_action"]
        combat_cards_played = _COMBAT_TRACKER["combat_cards_played_before_action"]
        attacks_played_this_turn = _COMBAT_TRACKER["attacks_played_before_action"]
        skills_played_this_turn = _COMBAT_TRACKER["skills_played_before_action"]
        combat_skills_played = _COMBAT_TRACKER["combat_skills_played_before_action"]
        combat_powers_played = _COMBAT_TRACKER["combat_powers_played_before_action"]
        combat_block_cards_played = _COMBAT_TRACKER["combat_block_cards_played_before_action"]
        once_ench_used = set(_COMBAT_TRACKER["once_ench_used_before_action"])
    elif is_same_combat:
        cur_facing_orig = _COMBAT_TRACKER["facing_after_action"]
        combat_potions_used = _COMBAT_TRACKER["combat_potions_used_after_action"]
        combat_cards_played = _COMBAT_TRACKER["combat_cards_played_after_action"]
        combat_skills_played = _COMBAT_TRACKER["combat_skills_played_after_action"]
        combat_powers_played = _COMBAT_TRACKER["combat_powers_played_after_action"]
        combat_block_cards_played = _COMBAT_TRACKER["combat_block_cards_played_after_action"]
        once_ench_used = set(_COMBAT_TRACKER["once_ench_used_after_action"])
        if round_num != _COMBAT_TRACKER["last_round"]:
            potions_used_this_turn = 0
            cards_played_this_turn = 0
            attacks_played_this_turn = 0
            skills_played_this_turn = 0
        else:
            potions_used_this_turn = _COMBAT_TRACKER["potions_used_after_action"]
            cards_played_this_turn = _COMBAT_TRACKER["cards_played_after_action"]
            attacks_played_this_turn = _COMBAT_TRACKER["attacks_played_after_action"]
            skills_played_this_turn = _COMBAT_TRACKER["skills_played_after_action"]
    else:
        cur_facing_orig = alive_meta[-1].orig_index if ctx.is_surrounded else None
        potions_used_this_turn = 0
        combat_potions_used = 0
        cards_played_this_turn = 0
        combat_cards_played = 0
        attacks_played_this_turn = 0
        skills_played_this_turn = 0
        combat_skills_played = 0
        combat_powers_played = 0
        combat_block_cards_played = 0
        once_ench_used = set()

    # Respect explicit turn counters when provided in state or relic counters
    if state.get("cards_played_this_turn") is not None:
        cards_played_this_turn = max(0, _safe_int(state.get("cards_played_this_turn"), 0))
    if state.get("attacks_played_this_turn") is not None:
        attacks_played_this_turn = max(0, _safe_int(state.get("attacks_played_this_turn"), 0))
    else:
        for rk in ("ORNAMENTAL_FAN", "KUNAI", "SHURIKEN"):
            if rk in relic_counters:
                attacks_played_this_turn = max(attacks_played_this_turn, relic_counters[rk])
    if state.get("skills_played_this_turn") is not None:
        skills_played_this_turn = max(0, _safe_int(state.get("skills_played_this_turn"), 0))
    elif "LETTER_OPENER" in relic_counters:
        skills_played_this_turn = max(skills_played_this_turn, relic_counters["LETTER_OPENER"])

    ctx.prev_cards_played = cards_played_this_turn
    ctx.prev_attacks_played = attacks_played_this_turn
    ctx.prev_skills_played = skills_played_this_turn
    ctx.combat_cards_played = combat_cards_played
    echo_remaining = max(0, echo_form_stacks - cards_played_this_turn)
    init_tuning_fork_counter = (
        relic_counters.get("TUNING_FORK", combat_skills_played % ctx.tuning_fork_cards)
        if ctx.has_tuning_fork
        else 0
    )
    init_permafrost_available = ctx.has_permafrost and combat_powers_played == 0
    init_vambrace_available = ctx.has_vambrace and combat_block_cards_played == 0
    ctx.vambrace_preview_active = init_vambrace_available
    if ctx.is_surrounded:
        back_enemies = [em for em in alive_meta if em.has_back_attack]
        if len(back_enemies) == 1:
            ctx.init_back_attack_pos = back_enemies[0].pos
            other_for_facing = [em for em in alive_meta if em.pos != ctx.init_back_attack_pos]
            if other_for_facing:
                cur_facing_orig = other_for_facing[0].orig_index
        else:
            alive_origs = {em.orig_index for em in alive_meta}
            if cur_facing_orig not in alive_origs:
                cur_facing_orig = alive_meta[-1].orig_index
            behind_candidates = [em for em in alive_meta if em.orig_index != cur_facing_orig]
            if behind_candidates:
                ctx.init_back_attack_pos = behind_candidates[0].pos
    # Focus-fire target: exclude truly passive minions when any leader is alive;
    # keep Kin Followers and other low-HP scaling/attacking minions in the focus pool even on Buff turns!
    non_minions_alive = [em for em in alive_meta if not em.is_minion]
    queen_alive_em = next((em for em in non_minions_alive if "queen" in em.name.lower()), None)
    queen_minions = [em for em in alive_meta if em.is_minion] if queen_alive_em is not None else []
    queen_kill_amalgam_focus = (
        queen_alive_em is not None
        and bool(queen_minions)
        and min(em.hp for em in queen_minions) <= 65
        and (queen_alive_em.hp + queen_alive_em.block) > 140
    )
    has_queen_rush_focus = queen_alive_em is not None and not queen_kill_amalgam_focus
    if queen_kill_amalgam_focus:
        focus_pool = queen_minions
    elif non_minions_alive:
        low_hp_leaders = [em for em in non_minions_alive if em.hp + em.block <= 55]
        if low_hp_leaders and len(non_minions_alive) == 1:
            # Killing the sole leader makes all Minions abandon combat immediately!
            focus_pool = low_hp_leaders
        else:
            focus_pool = [
                em for em in alive_meta
                if not em.is_minion
                or (
                    not has_queen_rush_focus
                    and not (room_type == "Boss" and (em.max_hp > 120 or em.hp > 120))
                    and (
                        em.inc_dmg > 0
                        or "kin follower" in em.name.lower()
                        or em.strength > 0
                        or (em.is_buffing and em.max_hp <= 90)
                        or (em.hp < em.max_hp and em.max_hp <= 90)
                    )
                )
            ]
    else:
        focus_pool = alive_meta
    crab_alive = [em for em in alive_meta if em.has_crab_rage]
    if len(crab_alive) >= 2 and max(em.hp for em in crab_alive) > 60:
        ctx.focus_target_pos = max(crab_alive, key=lambda e: (e.hp + e.block, e.inc_dmg)).pos
    else:
        # Prefer finishing already-damaged or low-HP focus targets (never flip-flop away from an 8-HP Kin Follower!)
        low_focus = [em for em in focus_pool if em.hp + em.block <= 75]
        if low_focus:
            ctx.focus_target_pos = min(low_focus, key=lambda e: (e.hp + e.block, -e.strength, -e.inc_dmg)).pos
        else:
            attacking_pool = [em for em in focus_pool if em.inc_dmg > 0]
            if attacking_pool:
                ctx.focus_target_pos = min(attacking_pool, key=lambda e: (e.hp + e.block, -e.inc_dmg)).pos
            else:
                ctx.focus_target_pos = min(focus_pool, key=lambda e: e.hp + e.block).pos
    # Precompute turn-invariant enemy scoring weights & fast guards (computed once per turn!)
    has_non_minion_alive_p = any(em.hp > 0 and not em.is_minion for em in enemies_meta)
    queen_em_p = next(
        (em for em in enemies_meta if em.hp > 0 and not em.is_minion and "queen" in em.name.lower()),
        None,
    )
    has_queen_alive_p = queen_em_p is not None
    queen_minions_p = [em for em in enemies_meta if em.hp > 0 and em.is_minion] if has_queen_alive_p else []
    queen_kill_amalgam_p = (
        has_queen_alive_p
        and bool(queen_minions_p)
        and min(em.hp for em in queen_minions_p) <= 65
        and (queen_em_p.hp + queen_em_p.block) > 140
    )
    queen_rush_boss_p = has_queen_alive_p and bool(queen_minions_p) and not queen_kill_amalgam_p
    has_tanky_minion_p = any(
        em.hp > 0 and em.is_minion and (em.max_hp > 120 or em.hp > 120)
        for em in enemies_meta
    )
    queen_boss_minion_fight_p = (
        has_non_minion_alive_p
        and any(em.hp > 0 and em.is_minion for em in enemies_meta)
        and (queen_rush_boss_p or (not has_queen_alive_p and room_type == "Boss" and has_tanky_minion_p))
    )

    def _is_dangerous_minion_p(em: _EnemyMeta) -> bool:
        if not em.is_minion:
            return False
        if queen_boss_minion_fight_p and (queen_rush_boss_p or em.max_hp > 120 or em.hp > 120):
            return False
        return (
            em.inc_dmg > 0
            or "kin follower" in em.name.lower()
            or em.strength > 0
            or (em.is_buffing and em.max_hp <= 90)
            or (em.hp < em.max_hp and em.max_hp <= 90)
        )

    has_passive_minion_p = any(
        em.hp > 0 and em.is_minion and not _is_dangerous_minion_p(em)
        for em in enemies_meta
    )
    has_dangerous_minion_p = any(
        em.hp > 0 and _is_dangerous_minion_p(em)
        for em in enemies_meta
    )
    alive_init_count_p = len(alive_meta)
    init_frost_passive = 0
    for _idx_o, (_ot, _pv, _ev) in enumerate(init_orbs):
        if _ot == "Frost" and _pv > 0:
            init_frost_passive += _pv
            if _idx_o == 0 and ctx.has_cables:
                init_frost_passive += _pv
            if _idx_o == 0 and loop_stacks > 0:
                init_frost_passive += _pv * loop_stacks
    init_total_inc_dmg = sum(em.inc_dmg for em in alive_meta)
    hp_w_list: list[float] = []
    blk_w_list: list[float] = []
    kill_b_list: list[float] = []
    glass_w_list: list[float] = []
    for pos, em in enumerate(enemies_meta):
        queen_minion_discount = (
            queen_boss_minion_fight_p
            and em.is_minion
            and (queen_rush_boss_p or em.max_hp > 120 or em.hp > 120)
        )
        queen_leader_boost = queen_boss_minion_fight_p and not em.is_minion
        minion_discount = (
            not queen_minion_discount
            and not queen_kill_amalgam_p
            and em.is_minion
            and has_non_minion_alive_p
            and not _is_dangerous_minion_p(em)
        )
        leader_boost = (
            not queen_leader_boost
            and not queen_kill_amalgam_p
            and has_non_minion_alive_p
            and has_passive_minion_p
            and not has_dangerous_minion_p
            and not em.is_minion
        )
        w = _DMG_WEIGHT
        if pos == ctx.focus_target_pos:
            w += 2.2 if (alive_init_count_p >= 2 and em.hp <= 80) else 1.2
        if em.inc_dmg > 0:
            w += 0.8
        bw = 0.7 * _DMG_WEIGHT
        if queen_kill_amalgam_p:
            w *= 1.35 if em.is_minion else 0.85
            bw *= 1.35 if em.is_minion else 0.45
        elif queen_minion_discount:
            w *= 0.15
            bw *= 0.15
        elif queen_leader_boost:
            w *= 1.5
            bw *= 1.5
        elif minion_discount:
            w *= 0.2
            bw *= 0.2
        elif leader_boost:
            w *= 1.4
            bw *= 1.4
        # The Insatiable (Sandpit): scaling +3 Str every 4t + escalating Frantic Escape tax — race DPS!
        if ctx.sandpit_amount > 0:
            w *= 1.35
        # Test Subject Phase 1 (Adaptable + Enrage): burst before Turn 3 42+ nuke!
        elif em.has_adaptable and em.enrage > 0:
            w *= 1.25
        # Test Subject Phase 2 (Adaptable + Painful Stabs): escalating +11 dmg/turn DPS race!
        elif em.has_adaptable and em.has_painful_stabs:
            w *= 1.60
        # Test Subject Phase 3 (Nemesis) & Soul Fysh: capitalize on non-Intangible damage windows!
        elif (em.has_nemesis or "soul fysh" in em.name.lower() or "soulfysh" in em.name.lower().replace("_", "")) and not em.is_intangible:
            w *= 1.45
        # Escalating-clock DPS races (Test Subject Phase 2, Mecha Knight, Aeonglass):
        # When passive Frost block < incoming damage + 10, apply 1.85x enemy HP damage weight
        # so we actively race their escalating damage clocks instead of turtling with Defends.
        em_name_low = em.name.lower()
        is_hard_clock_em = (
            (em.has_adaptable and em.has_painful_stabs)
            or ("mecha knight" in em_name_low)
            or ("mechaknight" in em_name_low.replace("_", ""))
            or (em.withering_presence > 0)
        )
        if is_hard_clock_em and init_frost_passive < init_total_inc_dmg + 10:
            w *= 1.85
        elif em.withering_presence > 0 and init_total_inc_dmg == 0:
            # Aeonglass Buff/StatusCard turn (inc_dmg == 0) with established Frost wall: reward burst DPS
            w *= 1.30
        elif (em.steam_eruption > 0 or "waterfall" in em_name_low) and init_frost_passive < init_total_inc_dmg + 10:
            # Waterfall Giant: race Pressure/Explode clock when passive Frost isn't already walling it
            w *= 1.35
        eff_threat = em.inc_dmg
        if em.is_buffing and not minion_discount and not queen_minion_discount:
            eff_threat = max(eff_threat, 6 + em.strength)
        kb = 80.0 + 2.5 * min(em.max_hp, 120) + 35.0 * eff_threat
        if queen_kill_amalgam_p and em.is_minion:
            kb += 220.0
        if em.has_adaptable and em.has_painful_stabs:
            kb += 350.0
        if em.has_illusion:
            kb *= 0.4
        if queen_minion_discount:
            kb *= 0.15
        elif minion_discount:
            kb *= 0.2
        gw = (
            0.15
            if (queen_boss_minion_fight_p and em.is_minion and (has_queen_alive_p or em.max_hp > 120 or em.hp > 120))
            else 1.0
        )
        hp_w_list.append(w)
        blk_w_list.append(bw)
        kill_b_list.append(kb)
        glass_w_list.append(gw)
    ctx.enemy_hp_weights = hp_w_list
    ctx.enemy_blk_weights = blk_w_list
    ctx.enemy_kill_bonuses = kill_b_list
    ctx.enemy_glass_weights = glass_w_list
    ctx.crab_init = [pos for pos, em in enumerate(enemies_meta) if em.hp > 0 and em.has_crab_rage]
    ctx.non_minion_positions = [pos for pos, em in enumerate(enemies_meta) if not em.is_minion]
    ctx.has_any_intangible = any(em.hp > 0 and em.is_intangible for em in enemies_meta)
    ctx.has_any_tainted = any(
        em.hp > 0 and (em.tainted_on_skill > 0 or em.tainted_on_power > 0 or em.tainted_on_attack > 0)
        for em in enemies_meta
    )
    ctx.has_any_enrage = any(em.hp > 0 and em.enrage > 0 for em in enemies_meta)
    ctx.has_any_sharp_hide = any(em.hp > 0 and em.sharp_hide > 0 for em in enemies_meta)
    ctx.has_any_thorns_or_sharp_hide = any(
        em.hp > 0 and (em.has_thorns > 0 or em.sharp_hide > 0) for em in enemies_meta
    )
    # Compile hand cards
    # hand_raw already extracted above
    ctx.hand_size = len(hand_raw)
    cards_meta: list[_CardMeta] = []
    for hpos, card in enumerate(hand_raw):
        if not isinstance(card, dict):
            continue
        cards_meta.append(
            _compile_card(
                hand_pos=hpos,
                card=card,
                enemies_meta=enemies_meta,
                draw_pile_count=draw_pile_count,
                discard_pile_count=discard_pile_count,
                initial_energy=energy,
                card_info_fn=card_info_fn,
                once_ench_used=once_ench_used,
                has_mummified_hand=ctx.has_mummified_hand,
            )
        )

    real_card_mask = 0
    harmful_status_curse_mask = 0
    status_card_mask = 0
    basic_sd_mask = 0
    info_draw_mask = 0
    bound_mask = 0
    cost_gt0_mask = 0
    eot_dmg_cards: list[_CardMeta] = []
    wither_hand_dmg = 0
    for cm in cards_meta:
        if cm.card_type == "Status":
            status_card_mask |= 1 << cm.hand_pos
        if cm.is_harmful_status_or_curse:
            harmful_status_curse_mask |= 1 << cm.hand_pos
        elif not cm.is_status_or_curse and not cm.is_reboot:
            real_card_mask |= 1 << cm.hand_pos
        if _is_basic_strike_or_defend(cm.key):
            basic_sd_mask |= 1 << cm.hand_pos
        if cm.key in _INFO_DRAW_CARDS:
            info_draw_mask |= 1 << cm.hand_pos
        if cm.has_bound:
            bound_mask |= 1 << cm.hand_pos
        if cm.cost > 0 and not cm.is_x_cost and not cm.is_status_or_curse:
            cost_gt0_mask |= 1 << cm.hand_pos
        if cm.eot_hand_dmg > 0 or cm.eot_hand_hploss > 0 or cm.is_regret:
            eot_dmg_cards.append(cm)
            if cm.key == "WITHER" and cm.eot_hand_dmg > wither_hand_dmg:
                wither_hand_dmg = cm.eot_hand_dmg
    ctx.real_card_mask = real_card_mask
    ctx.harmful_status_curse_mask = harmful_status_curse_mask
    ctx.status_card_mask = status_card_mask
    ctx.basic_sd_mask = basic_sd_mask
    ctx.info_draw_mask = info_draw_mask
    ctx.bound_mask = bound_mask
    ctx.cost_gt0_mask = cost_gt0_mask
    ctx.eot_dmg_cards = eot_dmg_cards
    withering_vals = [em.withering_presence for em in alive_meta if em.withering_presence > 0]
    ctx.withering_threshold = min(withering_vals) if withering_vals else 0
    ctx.withering_safe_turn = ctx.withering_threshold > 0 and init_total_inc_dmg == 0
    if wither_hand_dmg > 0:
        ctx.wither_est_dmg = wither_hand_dmg
    elif ctx.act >= 3:
        ctx.wither_est_dmg = 9
    else:
        ctx.wither_est_dmg = 3 * (1 + max(0, (round_num - 1) // 3))
    ringing_from_hand = any(cm.can_play and cm.has_ringing for cm in cards_meta)
    ringing_from_power = any("RINGING" in k for k in p_powers) or any(
        isinstance(pw, dict)
        and (
            "ringing" in _text(pw.get("name", "")).lower()
            or "ringing" in _text(pw.get("id", "")).lower()
            or "only play 1 card" in _text(pw.get("description", "")).lower()
            or "1 card per turn" in _text(pw.get("description", "")).lower()
            or "1 card this turn" in _text(pw.get("description", "")).lower()
        )
        for pw in (state.get("player_powers") or [])
    )
    ctx.ringing_active = ringing_from_hand or ringing_from_power
    ctx.max_search_depth = 1 if ctx.ringing_active else MAX_SEARCH_DEPTH
    if any(cm.key == "NORMALITY" for cm in cards_meta):
        ctx.max_search_depth = min(ctx.max_search_depth, max(0, 3 - ctx.prev_cards_played))

    # Build initial simulation state
    init_enemies = tuple(
        (em.hp, em.block, 0, False, False, em.slippery, em.is_intangible)
        for em in enemies_meta
    )
    init_state = _SimState(
        rem_energy=energy,
        energy_spent=0,
        block=player_block,
        hp_lost_self=0,
        focus=focus,
        orb_slots=orb_slots,
        orbs=init_orbs,
        enemies=init_enemies,
        played_mask=0,
        cards_played=0,
        turn_ended=False,
        buffer=buffer,
        free_power_next=free_power_next,
        double_power_next=double_power_next,
        double_next_card=double_next_card,
        echo_remaining=echo_remaining,
        echo_form_stacks=echo_form_stacks,
        loop_stacks=loop_stacks,
        coolant_stacks=coolant_stacks,
        attacks_played_turn=attacks_played_this_turn,
        skills_played_turn=skills_played_this_turn,
        tuning_fork_counter=init_tuning_fork_counter,
        pen_nib_counter=init_pen_nib_counter,
        vambrace_available=init_vambrace_available,
        permafrost_available=init_permafrost_available,
        str_gained=0,
        dex_gained=0,
        energy_next_turn_gained=0,
        triple_next_attack=triple_next_attack,
        bullet_time=bullet_time,
        electrodynamics=electrodynamics,
        storm_stacks=storm_stacks,
        thunder_stacks=thunder_stacks,
        consuming_shadow=consuming_shadow,
        score_bonus=0.0,
        setup_bonus=0.0,
        frost_focus_power_bonus=0.0,
        random_evoke_dmg=0.0,
        self_repair_heal=0,
        genetic_scaled=0,
        first_action=None,
        first_priority=-1e9,
        tainted_added=0,
        hailstorm_dmg=hailstorm_dmg,
        subroutine_stacks=subroutine_stacks,
        smokestack_dmg=smokestack_dmg,
        trash_to_treasure_stacks=trash_to_treasure_stacks,
        lightning_channeled=0,
        frantic_escapes_played=0,
        back_attack_pos=ctx.init_back_attack_pos,
        bound_played=(
            not any(cm.has_bound and cm.can_play for cm in cards_meta)
            and any(
                cm.has_bound and not cm.can_play and not cm.is_x_cost
                and cm.cost <= energy and not cm.is_status_or_curse
                for cm in cards_meta
            )
        ),
    )

    # 1. Run multi-card beam search planner (or use native Rust MCTS override)
    rust_eot_dict: Optional[dict[str, Any]] = None
    if rust_override is not None:
        best_card_action, rust_res = rust_override
        is_rust_lethal = bool(getattr(rust_res, "is_lethal", 0))
        best_score = 1000000.0 if is_rust_lethal else float(getattr(rust_res, "expected_value", 0.0))
        best_card_state = init_state
        rust_eot_dict = {
            "turn1_hp_lost": int(getattr(rust_res, "turn1_hp_lost", 0)),
            "turn1_enemy_hp": [int(x) for x in getattr(rust_res, "turn1_enemy_hp", [])],
            "turn1_enemy_block": [int(x) for x in getattr(rust_res, "turn1_enemy_block", [])],
            "best_card_action": best_card_action,
        }
    else:
        best_score, best_card_action, best_card_state = _run_beam_search(
            init_state, cards_meta, ctx, state=state
        )
    def _record_and_return(act: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        next_facing = cur_facing_orig
        if ctx.is_surrounded and act in ("play_card", "use_potion") and "target_index" in args:
            next_facing = args["target_index"]
        next_potions_used = potions_used_this_turn
        next_combat_potions_used = combat_potions_used
        next_cards_played = cards_played_this_turn + (1 if act == "play_card" else 0)
        next_combat_cards_played = combat_cards_played + (1 if act == "play_card" else 0)
        next_attacks_played = attacks_played_this_turn
        next_skills_played = skills_played_this_turn
        next_combat_skills_played = combat_skills_played
        next_combat_powers_played = combat_powers_played
        next_combat_block_cards_played = combat_block_cards_played
        next_once_ench_used = set(once_ench_used)
        if act == "play_card":
            cidx = _safe_int(args.get("card_index"), -1)
            played_cm = next((c for c in cards_meta if c.card_index == cidx), None)
            if played_cm is not None:
                if played_cm.card_type == "Attack":
                    next_attacks_played += 1
                elif played_cm.card_type == "Skill":
                    next_skills_played += 1
                    next_combat_skills_played += 1
                elif played_cm.card_type == "Power":
                    next_combat_powers_played += 1
                if played_cm.block > 0:
                    next_combat_block_cards_played += 1
                if played_cm.enchantment in ("GLAM", "SOWN", "SWIFT"):
                    next_once_ench_used.add((played_cm.key, played_cm.upgraded, played_cm.enchantment))
        if act == "use_potion":
            pidx = _safe_int(args.get("potion_index"), -1)
            is_free_pot = False
            for i, p in enumerate(potions_raw):
                if isinstance(p, dict) and _safe_int(p.get("index"), i) == pidx:
                    if _norm_key(p.get("id", ""), p.get("name", "")) in _IMMEDIATE_FREE_POTIONS:
                        is_free_pot = True
                    break
            if not is_free_pot:
                next_potions_used += 1
                next_combat_potions_used += 1
        _COMBAT_TRACKER["combat_key"] = combat_key
        _COMBAT_TRACKER["last_round"] = round_num
        _COMBAT_TRACKER["last_total_hp"] = ctx.total_init_enemy_hp
        _COMBAT_TRACKER["last_state_sig"] = cur_state_sig
        _COMBAT_TRACKER["facing_before_action"] = cur_facing_orig
        _COMBAT_TRACKER["facing_after_action"] = next_facing
        _COMBAT_TRACKER["potions_used_before_action"] = potions_used_this_turn
        _COMBAT_TRACKER["potions_used_after_action"] = next_potions_used
        _COMBAT_TRACKER["combat_potions_used_before_action"] = combat_potions_used
        _COMBAT_TRACKER["combat_potions_used_after_action"] = next_combat_potions_used
        _COMBAT_TRACKER["cards_played_before_action"] = cards_played_this_turn
        _COMBAT_TRACKER["cards_played_after_action"] = next_cards_played
        _COMBAT_TRACKER["combat_cards_played_before_action"] = combat_cards_played
        _COMBAT_TRACKER["combat_cards_played_after_action"] = next_combat_cards_played
        _COMBAT_TRACKER["attacks_played_before_action"] = attacks_played_this_turn
        _COMBAT_TRACKER["attacks_played_after_action"] = next_attacks_played
        _COMBAT_TRACKER["skills_played_before_action"] = skills_played_this_turn
        _COMBAT_TRACKER["skills_played_after_action"] = next_skills_played
        _COMBAT_TRACKER["combat_skills_played_before_action"] = combat_skills_played
        _COMBAT_TRACKER["combat_skills_played_after_action"] = next_combat_skills_played
        _COMBAT_TRACKER["combat_powers_played_before_action"] = combat_powers_played
        _COMBAT_TRACKER["combat_powers_played_after_action"] = next_combat_powers_played
        _COMBAT_TRACKER["combat_block_cards_played_before_action"] = combat_block_cards_played
        _COMBAT_TRACKER["combat_block_cards_played_after_action"] = next_combat_block_cards_played
        _COMBAT_TRACKER["once_ench_used_before_action"] = set(once_ench_used)
        _COMBAT_TRACKER["once_ench_used_after_action"] = next_once_ench_used
        return (act, args)
    potion_action = _evaluate_potions(
        state=state,
        player=player,
        ctx=ctx,
        cards_meta=cards_meta,
        best_card_state=best_card_state,
        best_card_score=best_score,
        init_orbs=init_orbs,
        init_energy=energy,
        init_block=player_block,
        potions_used_this_turn=potions_used_this_turn,
        combat_potions_used=combat_potions_used,
        rust_eot=rust_eot_dict,
    )
    if potion_action is not None:
        return _record_and_return(potion_action[0], potion_action[1])

    # 3. Return first action of best card plan, or end_turn
    if best_card_action is not None:
        return _record_and_return(best_card_action[0], best_card_action[1])

    return _record_and_return("end_turn", {})
