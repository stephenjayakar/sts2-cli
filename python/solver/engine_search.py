"""Zero-Rust parallel in-engine combat search pool (`Sts2Headless` sidecar workers).

Evaluates deduplicated combat first-action candidates via Common Random Numbers (CRN)
rollouts directly inside a persistent pool of `N` `Sts2Headless` worker processes using
in-process C# `InRustAzNet` (`STS2AZ01`) + Triple 16-Head `RichAzNet` (`STS2RAZ3`).

Zero `rust_sim` / `sts2_sim` imports or runtime dependencies.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import threading
from typing import Any, Sequence
import weakref


# ---------------------------------------------------------------------------
# Active Pool Registry (atexit zombie-process guard)
# ---------------------------------------------------------------------------

_ACTIVE_POOLS: list[weakref.ReferenceType[EngineSearchPool]] = []
_ACTIVE_POOLS_LOCK = threading.Lock()


def _cleanup_all_pools() -> None:
    with _ACTIVE_POOLS_LOCK:
        refs = list(_ACTIVE_POOLS)
        _ACTIVE_POOLS.clear()
    for ref in refs:
        pool = ref()
        if pool is not None:
            try:
                pool.close()
            except Exception:
                pass


atexit.register(_cleanup_all_pools)


# ---------------------------------------------------------------------------
# Env Helpers & Constants
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    val = default
    if raw:
        try:
            val = int(raw)
        except ValueError:
            val = default
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _env_float(name: str, default: float, fallback_name: str | None = None) -> float:
    for key in (name, fallback_name):
        if not key:
            continue
        raw = os.environ.get(key, "").strip()
        if raw:
            try:
                return float(raw)
            except ValueError:
                pass
    return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _norm_key(raw: Any) -> str:
    s = str(raw or "").strip()
    if " / " in s:
        s = s.split(" / ", 1)[0].strip()
    for prefix in ("CARD.", "POTION.", "RELIC.", "POWER.", "ENEMY.", "MONSTER."):
        if s.upper().startswith(prefix):
            s = s[len(prefix):]
            break
    return re.sub(r"[^a-z0-9]+", "_", s.lower().replace("'", "").replace("\u2019", "")).strip("_").upper()


# Exact boss IDs matching `rust_sim/src/rich_feats.rs` & `Sts2Headless` `RichAzNet` 16-head dispatch:
# 0=random/none, 1=CeremonialBeast, 2=KinPriest, 3=Vantom, 4=LagavulinMatriarch,
# 5=SoulFysh, 6=WaterfallGiant, 7=KaiserCrab, 8=KnowledgeDemon, 9=TheInsatiable,
# 10=Aeonglass, 11=Queen, 12=TestSubject
BOSS_ID_MAP: dict[str, int] = {
    "ceremonial_beast": 1,
    "kin_priest": 2,
    "vantom": 3,
    "lagavulin_matriarch": 4,
    "soul_fysh": 5,
    "waterfall_giant": 6,
    "kaiser_crab": 7,
    "knowledge_demon": 8,
    "the_insatiable": 9,
    "aeonglass": 10,
    "queen": 11,
    "test_subject": 12,
}


def boss_id_from_name(raw: Any) -> int:
    """Map a boss name/id string or dict to `boss_id` in `0..12` matching `rich_feats.rs`."""
    if isinstance(raw, dict):
        text = f"{raw.get('id') or ''} {raw.get('name') or ''}".lower()
    elif isinstance(raw, str):
        text = raw.lower()
    else:
        return 0
    norm = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not norm:
        return 0
    if "ceremonial" in norm or "beast" in norm:
        return 1
    if "kin_priest" in norm or "the_kin" in norm or "thekin" in norm or "kin" in norm.split("_"):
        return 2
    if "vantom" in norm:
        return 3
    if "lagavulin" in norm or "matriarch" in norm:
        return 4
    if "soul_fysh" in norm or "fysh" in norm:
        return 5
    if "waterfall" in norm:
        return 6
    if "kaiser" in norm or "crab" in norm:
        return 7
    if "knowledge" in norm:
        return 8
    if "insatiable" in norm:
        return 9
    if "aeonglass" in norm:
        return 10
    if "queen" in norm or "torch_head" in norm:
        return 11
    if "test_subject" in norm:
        return 12
    return 0


def room_type_from_state(state: dict[str, Any]) -> int:
    """Map state room type to `0=Monster, 1=Elite, 2=Boss`."""
    ctx = state.get("context") or {}
    raw = str(ctx.get("room_type") or state.get("room_type") or "").strip().lower()
    if "boss" in raw:
        return 2
    if "elite" in raw:
        return 1
    return 0


def boss_id_from_state(state: dict[str, Any]) -> int:
    """Resolve `boss_id` (`0..12`) from `state['context']['boss']`, `state['boss']`, or enemy names."""
    ctx = state.get("context") or {}
    bid = boss_id_from_name(ctx.get("boss"))
    if bid > 0:
        return bid
    bid = boss_id_from_name(state.get("boss"))
    if bid > 0:
        return bid
    if room_type_from_state(state) == 2:
        for e in state.get("enemies") or []:
            if isinstance(e, dict):
                bid = boss_id_from_name(e)
                if bid > 0:
                    return bid
    return 0


def normalize_action_entry(entry: Any) -> dict[str, Any]:
    """Normalize `(action, args)` tuple or `{'action': ..., 'args': ...}` dict to RPC dict."""
    if isinstance(entry, dict):
        action = str(entry.get("action") or "")
        args = entry.get("args")
        return {"action": action, "args": dict(args) if isinstance(args, dict) else {}}
    if isinstance(entry, (tuple, list)) and len(entry) >= 1:
        action = str(entry[0])
        args = entry[1] if len(entry) >= 2 and isinstance(entry[1], dict) else {}
        return {"action": action, "args": dict(args)}
    return {"action": str(entry or ""), "args": {}}


def normalize_action_list(items: Sequence[Any] | None) -> list[dict[str, Any]]:
    if not items:
        return []
    return [normalize_action_entry(x) for x in items if x is not None]


# ---------------------------------------------------------------------------
# Smart Deduplicated Candidate Generation
# ---------------------------------------------------------------------------

_PASSIVE_OR_SKIP_POTIONS: frozenset[str] = frozenset({
    "FAIRY_IN_A_BOTTLE",
    "POTION_SLOT",
    "EMPTY",
})

_FREE_PERMANENT_POTIONS: frozenset[str] = frozenset({
    "FRUIT_JUICE",
})

_DAMAGE_POTIONS: frozenset[str] = frozenset({
    "FIRE_POTION",
    "POTION_SHAPED_ROCK",
    "EXPLOSIVE_POTION",
    "EXPLOSIVE_AMPOULE",
})

_DEBUFF_POTIONS: frozenset[str] = frozenset({
    "WEAK_POTION",
    "FEAR_POTION",
    "BEETLE_JUICE",
    "POISON_POTION",
})

_DEBUFF_CARD_KEYS: frozenset[str] = frozenset({
    "BEAM_CELL",
    "GO_FOR_THE_EYES",
    "LOCK_ON",
    "BULLSEYE",
    "BLIND",
    "TRIP",
    "DARK_SHACKLES",
    "MELTER",
})

_ENGINE_STALL_CARDS: frozenset[str] = frozenset({"ROLLING_BOULDER"})


def _enemy_power_set(enemy: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for pw in enemy.get("powers") or []:
        if isinstance(pw, dict):
            s = f"{pw.get('id') or ''} {pw.get('name') or ''}".lower()
        else:
            s = str(pw or "").lower()
        if s:
            out.add(s)
    return out


def _has_power_substr(pkeys: set[str], needle: str) -> bool:
    return any(needle in k for k in pkeys)


def _enemy_incoming_damage(enemy: dict[str, Any]) -> int:
    """Estimate raw incoming attack damage from an enemy's serialized intent(s)."""
    total = 0
    intents = enemy.get("intents")
    if isinstance(intents, list) and intents:
        for it in intents:
            if not isinstance(it, dict):
                continue
            itype = str(it.get("type") or it.get("intent") or "").lower()
            dmg = _safe_int(it.get("damage", it.get("single_damage", 0)), 0)
            hits = max(1, _safe_int(it.get("repeats", it.get("hits", it.get("count", 1))), 1))
            if dmg > 0 or "attack" in itype:
                total += max(0, dmg) * hits
        if total > 0:
            return total
    intent = enemy.get("intent")
    if isinstance(intent, dict):
        dmg = _safe_int(intent.get("damage", intent.get("single_damage", 0)), 0)
        hits = max(1, _safe_int(intent.get("repeats", intent.get("hits", intent.get("count", 1))), 1))
        total += max(0, dmg) * hits
    else:
        dmg = _safe_int(enemy.get("intent_damage", enemy.get("damage", 0)), 0)
        hits = max(1, _safe_int(enemy.get("intent_hits", enemy.get("hits", 1)), 1))
        if dmg > 0:
            total += dmg * hits
    return total


def _is_potion_shaped_rock(potion: dict[str, Any]) -> bool:
    pid = _norm_key(potion.get("id") or "")
    pname = _norm_key(potion.get("name") or "")
    return "POTION_SHAPED_ROCK" in pid or "POTION_SHAPED_ROCK" in pname


def _potion_key(potion: dict[str, Any]) -> str:
    return _norm_key(potion.get("id") or potion.get("name") or "")


def _count_real_potions(potions: Sequence[Any]) -> int:
    count = 0
    for p in potions:
        if not isinstance(p, dict):
            continue
        pkey = _potion_key(p)
        if not pkey or pkey in _PASSIVE_OR_SKIP_POTIONS or "EMPTY" in pkey:
            continue
        if _is_potion_shaped_rock(p):
            continue
        count += 1
    return count


def _card_playability(card: dict[str, Any], energy: int) -> bool:
    if "can_play" in card:
        return bool(card.get("can_play"))
    if "playable" in card:
        return bool(card.get("playable"))
    kws = {str(k).lower() for k in (card.get("keywords") or [])}
    if "unplayable" in kws:
        return False
    ctype = str(card.get("type") or "").lower()
    if ctype in ("status", "curse"):
        return False
    raw_cost = _safe_int(card.get("cost"), 0)
    if raw_cost < 0:
        return energy >= 0
    return raw_cost <= energy


def _card_stat(card: dict[str, Any], key: str) -> int:
    stats = card.get("stats")
    if isinstance(stats, dict):
        val = _safe_int(stats.get(key), 0)
        if val > 0:
            return val
    return _safe_int(card.get(key, card.get(f"base_{key}", 0)), 0)


def _card_dedup_signature(card: dict[str, Any]) -> tuple[Any, ...]:
    key = _norm_key(card.get("id") or card.get("name") or "")
    cost = _safe_int(card.get("cost"), 0)
    target_type = str(card.get("target_type") or "None")
    upgraded = bool(card.get("upgraded", False)) or str(card.get("name") or "").strip().endswith("+")
    ench = str(card.get("enchantment") or "")
    ench_amt = _safe_int(card.get("enchantment_amount"), 0)
    dmg = _card_stat(card, "damage")
    blk = _card_stat(card, "block")
    aff = str(card.get("affliction") or "")
    return (key, cost, target_type, upgraded, ench, ench_amt, dmg, blk, aff)

def _select_smart_targets(
    alive_meta: list[dict[str, Any]],
    *,
    is_debuff: bool = False,
    max_targets: int = 3,
) -> list[int]:
    """Select up to `max_targets` distinct, smart enemy `orig_index` values."""
    if not alive_meta:
        return []
    if len(alive_meta) == 1:
        return [alive_meta[0]["orig_index"]]

    has_queen = any("queen" in m["name_low"] for m in alive_meta)
    valid = [
        m for m in alive_meta
        if m["hp"] < 999999
        and not m["invincible"]
        and not (
            has_queen
            and "amalgam" in m["name_low"]
            and not (is_debuff and m["inc_dmg"] > 0 and not m["artifact"])
        )
    ]
    if not valid:
        valid = list(alive_meta)

    if len(valid) <= max_targets:
        # Order: highest threat / lowest eff_hp first for clean tie-breaking
        ordered = sorted(
            valid,
            key=lambda m: (
                1 if (m["intangible"] or m["asleep"]) else 0,
                1 if m["minion"] else 0,
                -m["inc_dmg"],
                m["eff_hp"],
                m["orig_index"],
            ),
        )
        return [m["orig_index"] for m in ordered]

    chosen: list[int] = []

    def _add(m: dict[str, Any]) -> None:
        idx = m["orig_index"]
        if idx not in chosen and len(chosen) < max_targets:
            chosen.append(idx)

    unprot = [m for m in valid if not m["intangible"] and not m["asleep"]]
    pool = unprot if unprot else valid

    if is_debuff:
        # 1) Highest incoming damage enemy without Artifact (best Weak/debuff value)
        no_art = [m for m in pool if not m["artifact"]]
        deb_pool = no_art if no_art else pool
        _add(max(deb_pool, key=lambda m: (m["inc_dmg"], not m["minion"], m["eff_hp"], -m["orig_index"])))
        # 2) Highest HP primary threat (e.g. Boss/Elite for Vulnerable/Lock-On)
        _add(max(deb_pool, key=lambda m: (not m["minion"], m["eff_hp"], m["inc_dmg"], -m["orig_index"])))
        # 3) Lowest eff_hp kill target
        _add(min(pool, key=lambda m: (m["eff_hp"], -m["inc_dmg"], m["orig_index"])))
    else:
        # 1) Lowest effective HP kill/focus target (prefer non-minion ties or attacking minions)
        _add(min(pool, key=lambda m: (m["eff_hp"], -m["inc_dmg"], m["orig_index"])))
        # 2) Highest incoming-damage threat
        _add(max(pool, key=lambda m: (m["inc_dmg"], not m["minion"], -m["eff_hp"], -m["orig_index"])))
        # 3) Primary high-HP non-minion target (boss/elite body)
        _add(max(pool, key=lambda m: (not m["minion"], m["hp"], m["inc_dmg"], -m["orig_index"])))

    return chosen


def _can_use_potion_sensibly(
    pkey: str,
    state: dict[str, Any],
    player: dict[str, Any],
    alive_meta: list[dict[str, Any]],
    hand: Sequence[Any],
    energy: int,
    player_hp: int,
    player_max_hp: int,
    player_block: int,
    unblocked_inc: int,
) -> bool:
    """Filter zero-value / nonsensical potion plays matching `rust_sim::can_use_potion_sensibly`."""
    if pkey in ("BLOCK_POTION", "SHIP_IN_A_BOTTLE"):
        return unblocked_inc > 0
    if pkey == "FORTIFIER":
        return player_block >= 4 and unblocked_inc > 0
    if pkey == "REGEN_POTION":
        return player_hp < player_max_hp
    if pkey == "WEAK_POTION":
        return any(m["inc_dmg"] > 0 and not m["artifact"] for m in alive_meta)
    if pkey == "SHACKLING_POTION":
        return any(m["inc_dmg"] > 0 and not m["artifact"] for m in alive_meta)
    if pkey in ("POWDERED_DEMISE", "POTION_OF_BINDING", "VULNERABLE_POTION", "FEAR_POTION"):
        return any(not m["artifact"] for m in alive_meta)
    if pkey in ("FLEX_POTION", "GIGANTIFICATION_POTION"):
        return any(
            isinstance(c, dict) and _card_playability(c, energy)
            and str(c.get("type") or "").lower() == "attack"
            for c in hand
        )
    if pkey == "SPEED_POTION":
        return any(
            isinstance(c, dict) and _card_playability(c, energy)
            and _card_stat(c, "block") > 0
            for c in hand
        )
    if pkey == "DUPLICATOR":
        return any(isinstance(c, dict) and _card_playability(c, energy) for c in hand)
    if pkey == "BLESSING_OF_THE_FORGE":
        return any(
            isinstance(c, dict)
            and not bool(c.get("upgraded", False))
            and not str(c.get("name") or "").strip().endswith("+")
            and str(c.get("type") or "").lower() not in ("status", "curse")
            for c in hand
        )
    if pkey == "SWIFT_POTION":
        return energy > 0 and len(hand) < 10
    if pkey == "GAMBLERS_BREW":
        return energy > 0 and len(hand) > 0
    if pkey == "POTION_SHAPED_ROCK":
        return any((not m["intangible"]) and m["eff_hp"] >= 5 for m in alive_meta)
    if pkey in _DAMAGE_POTIONS and not alive_meta:
        return False
    return True


def build_combat_candidates(
    state: dict[str, Any],
    *,
    max_candidates: int | None = None,
    potions_used_this_combat: int = 0,
) -> list[dict[str, Any]]:
    """Build smart, deduplicated candidate first actions from a `combat_play` state.

    Always includes `{"action": "end_turn", "args": {}}`.
    """
    if max_candidates is None:
        max_candidates = _env_int("STS2_ENGINE_SEARCH_MAX_CANDS", 20, min_val=2, max_val=64)

    enemies_raw = state.get("enemies") or []
    alive_meta: list[dict[str, Any]] = []
    for i, e in enumerate(enemies_raw):
        if not isinstance(e, dict):
            continue
        hp = _safe_int(e.get("hp"), 0)
        if hp <= 0 or bool(e.get("is_dead", False)):
            continue
        pkeys = _enemy_power_set(e)
        blk = _safe_int(e.get("block"), 0)
        alive_meta.append(
            {
                "orig_index": _safe_int(e.get("index"), i),
                "hp": hp,
                "block": blk,
                "eff_hp": hp + blk,
                "inc_dmg": _enemy_incoming_damage(e),
                "name_low": f"{e.get('id') or ''} {e.get('name') or ''}".lower(),
                "intangible": _has_power_substr(pkeys, "intangible"),
                "slippery": _has_power_substr(pkeys, "slippery"),
                "invincible": _has_power_substr(pkeys, "invincible") or _has_power_substr(pkeys, "barricade_immune"),
                "asleep": _has_power_substr(pkeys, "asleep") or _has_power_substr(pkeys, "slumber"),
                "minion": _has_power_substr(pkeys, "minion"),
                "artifact": _has_power_substr(pkeys, "artifact"),
            }
        )


    player = state.get("player") or {}
    ctx = state.get("context") or {}
    act = max(1, _safe_int(ctx.get("act", state.get("act")), 1))
    room_type = room_type_from_state(state)
    energy = _safe_int(state.get("energy", player.get("energy")), 0)
    player_hp = max(0, _safe_int(player.get("hp", state.get("hp")), 50))
    player_max_hp = max(1, _safe_int(player.get("max_hp", state.get("max_hp")), 75))
    player_block = max(0, _safe_int(player.get("block", state.get("block")), 0))
    hp_ratio = float(player_hp) / float(player_max_hp)
    total_inc_dmg = sum(m["inc_dmg"] for m in alive_meta)
    unblocked_inc = max(0, total_inc_dmg - player_block)

    hand = state.get("hand") or []
    seen_card_sigs: set[tuple[Any, ...]] = set()
    card_candidates: list[dict[str, Any]] = []

    # When holding many distinct targeted cards in a multi-enemy fight, limit targets per card
    # so we keep all distinct cards represented within `max_candidates`.
    distinct_playable_count = 0
    for c in hand:
        if isinstance(c, dict) and _card_playability(c, energy):
            distinct_playable_count += 1
    max_targets_per_card = 3 if distinct_playable_count <= 5 else 2

    for i, c in enumerate(hand):
        if not isinstance(c, dict):
            continue
        if not _card_playability(c, energy):
            continue
        ckey_pre = _norm_key(c.get("id") or c.get("name") or "")
        if ckey_pre in _ENGINE_STALL_CARDS or any(ckey_pre.endswith(sc) for sc in _ENGINE_STALL_CARDS):
            continue
        sig = _card_dedup_signature(c)
        if sig in seen_card_sigs:
            continue
        seen_card_sigs.add(sig)

        cidx = _safe_int(c.get("index"), i)
        target_type = str(c.get("target_type") or "None")
        ckey = _norm_key(c.get("id") or c.get("name") or "")
        if target_type == "AnyEnemy":
            if not alive_meta:
                continue
            is_debuff = ckey in _DEBUFF_CARD_KEYS
            targets = _select_smart_targets(alive_meta, is_debuff=is_debuff, max_targets=max_targets_per_card)
            for tidx in targets:
                card_candidates.append(
                    {"action": "play_card", "args": {"card_index": cidx, "target_index": tidx}}
                )
        else:
            if (
                not alive_meta
                and target_type in ("AllEnemies", "RandomEnemy")
                and str(c.get("type") or "").lower() == "attack"
                and ckey not in ("SWEEPING_BEAM", "DOOM_AND_GLOOM")
            ):
                continue
            card_candidates.append({"action": "play_card", "args": {"card_index": cidx}})

    # Usable potions
    potions_raw = player.get("potions")
    if not potions_raw:
        potions_raw = state.get("potions") or []
    real_potions = _count_real_potions(potions_raw)
    non_empty_potions = sum(
        1 for p in potions_raw
        if isinstance(p, dict) and _potion_key(p) and "EMPTY" not in _potion_key(p) and _potion_key(p) != "POTION_SLOT"
    )
    max_potions = max(1, _safe_int(player.get("max_potions", player.get("potion_slots", 2)), 2))
    belt_full = non_empty_potions >= max_potions

    # Check player/enemy Sandpit == 1 (The Insatiable emergency)
    player_sandpit = 0
    for pw in (player.get("powers") or []):
        if isinstance(pw, dict) and "sandpit" in f"{pw.get('id') or ''} {pw.get('name') or ''}".lower():
            amt = _safe_int(pw.get("amount"), 0)
            if amt > 0:
                player_sandpit = amt if player_sandpit == 0 else min(player_sandpit, amt)

    # Calibrated potion gating matching `rust_sim::should_search_potions` (strictly preserves
    # potions for Act 1/2/3 Bosses instead of burning them on Act 1-2 Elites / Monsters!)
    a3e_last_pot_emg = player_hp <= 22 or (player_hp - unblocked_inc) <= 12
    a12e_emg = player_hp <= 26 or (player_hp - unblocked_inc) <= 16
    a12e_full_belt = belt_full and potions_used_this_combat == 0 and (player_hp <= 55 or unblocked_inc >= 18)
    monster_emg = (
        player_hp <= 22
        or (player_hp - unblocked_inc) <= 14
        or unblocked_inc >= 28
        or player_sandpit == 1
    )

    potion_candidates: list[dict[str, Any]] = []
    seen_pot_sigs: set[tuple[str, str]] = set()
    for i, p in enumerate(potions_raw):
        if not isinstance(p, dict):
            continue
        pkey = _potion_key(p)
        if not pkey or pkey in _PASSIVE_OR_SKIP_POTIONS or "EMPTY" in pkey:
            continue
        if p.get("usable", True) is False or p.get("can_use", True) is False:
            continue

        is_free = pkey in _FREE_PERMANENT_POTIONS
        is_rock = _is_potion_shaped_rock(p)

        allow_potion = False
        if is_free:
            allow_potion = True
        elif room_type == 2:
            # Boss: always consider sensible potions
            allow_potion = True
        elif room_type == 1:
            if act >= 3:
                # Act 3 Elite: protect last real potion for Act 3 Boss unless emergency
                allow_potion = is_rock or (real_potions >= 2) or a3e_last_pot_emg
            else:
                # Act 1-2 Elite: strictly preserve potions for Act 1/2 Boss unless emergency or full-belt relief
                allow_potion = is_rock or a12e_emg or a12e_full_belt
        else:
            # Normal Monster: strictly survival emergency only (never burn on healthy full-belt!)
            allow_potion = is_rock or monster_emg

        if not allow_potion:
            continue
        if not is_free and not _can_use_potion_sensibly(
            pkey, state, player, alive_meta, hand, energy, player_hp, player_max_hp, player_block, unblocked_inc
        ):
            continue
        tt = str(p.get("target_type") or "None")
        psig = (pkey, tt)
        if psig in seen_pot_sigs:
            continue
        seen_pot_sigs.add(psig)

        pidx = _safe_int(p.get("index"), i)
        if tt == "AnyEnemy":
            is_deb = pkey in _DEBUFF_POTIONS
            targets = _select_smart_targets(alive_meta, is_debuff=is_deb, max_targets=2)
            for tidx in targets:
                potion_candidates.append(
                    {"action": "use_potion", "args": {"potion_index": pidx, "target_index": tidx}}
                )
        else:
            potion_candidates.append({"action": "use_potion", "args": {"potion_index": pidx}})

    # Assemble bounded candidate list, ALWAYS keeping `end_turn`
    budget_non_end = max(1, max_candidates - 1)
    combined: list[dict[str, Any]] = []
    if len(card_candidates) + len(potion_candidates) <= budget_non_end:
        combined.extend(card_candidates)
        combined.extend(potion_candidates)
    else:
        # Reserve room for up to 4 potion candidates if present
        pot_cap = min(len(potion_candidates), min(4, budget_non_end // 3))
        card_cap = budget_non_end - pot_cap
        combined.extend(card_candidates[:card_cap])
        combined.extend(potion_candidates[:pot_cap])

    combined.append({"action": "end_turn", "args": {}})
    return combined


# ---------------------------------------------------------------------------
# CRN Seed Generation, Splitting & Score Aggregation
# ---------------------------------------------------------------------------

def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def generate_crn_seeds(
    num_rollouts: int,
    *,
    act: int = 1,
    floor: int = 1,
    round_num: int = 1,
    history_len: int = 0,
    energy: int = 0,
    player_hp: int = 0,
    base_seed: int | None = None,
) -> list[int]:
    """Generate `num_rollouts` deterministic positive 63-bit CRN rollout seeds."""
    n = max(1, int(num_rollouts))
    if base_seed is None:
        sig = f"es:{act}:{floor}:{round_num}:{history_len}:{energy}:{player_hp}".encode("utf-8")
        st = int.from_bytes(hashlib.blake2b(sig, digest_size=8).digest(), "little")
    else:
        st = int(base_seed) & 0xFFFFFFFFFFFFFFFF

    seeds: list[int] = []
    for _ in range(n):
        st = _splitmix64(st)
        # Keep positive signed 64-bit safe (1 .. 2^63-1) for strict C# long/ulong JSON parsing
        val = (st & 0x7FFFFFFFFFFFFFFF) or 1
        seeds.append(val)
    return seeds


def split_crn_seeds(crn_seeds: Sequence[int], num_workers: int) -> list[list[int]]:
    """Evenly partition `crn_seeds` across up to `num_workers` non-empty shards."""
    seeds = [int(s) for s in crn_seeds]
    if not seeds:
        return []
    w = max(1, min(int(num_workers), len(seeds)))
    q, r = divmod(len(seeds), w)
    shards: list[list[int]] = []
    pos = 0
    for i in range(w):
        size = q + (1 if i < r else 0)
        shards.append(seeds[pos : pos + size])
        pos += size
    return shards


def _candidate_tie_priority(cand: dict[str, Any], hand: Sequence[Any] | None) -> int:
    """Deterministic Turn-1 tie-breaker priority (never leftmost hand index!)."""
    action = str(cand.get("action") or "")
    if action == "end_turn":
        return 0
    if action == "use_potion":
        return 15
    if action == "play_card" and hand:
        cidx = _safe_int((cand.get("args") or {}).get("card_index"), -1)
        if 0 <= cidx < len(hand) and isinstance(hand[cidx], dict):
            card = hand[cidx]
            ckey = _norm_key(card.get("id") or card.get("name") or "")
            ctype = str(card.get("type") or "").strip().lower()
            if ckey == "SIGNAL_BOOST":
                return 100
            if ckey == "ECHO_FORM":
                return 90
            if ckey in ("DEFRAGMENT", "CAPACITOR", "COOLANT", "LOOP"):
                return 80
            if ctype == "power":
                return 70
            if ckey in (
                "GLACIER", "CHILL", "COLD_SNAP", "COOLHEADED", "GO_FOR_THE_EYES",
                "BLIND", "SHOCKWAVE", "SKIM", "SEEK", "HOLOGRAM", "COMPACT",
            ):
                return 60
            if ckey in ("DEFEND_DEFECT", "DEFEND"):
                return 20
            if ctype == "attack":
                return 40
            return 45
    return 30


def aggregate_candidate_results(
    candidates: Sequence[dict[str, Any]],
    worker_responses: Sequence[dict[str, Any]],
    *,
    hand: Sequence[Any] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Aggregate CRN rollout totals across parallel worker responses and pick winning index.

    Returns `(best_candidate_idx, per_candidate_summary_list)`.
    Raises `RuntimeError` if zero valid rollout evaluations succeeded across all candidates.
    """
    n_cands = len(candidates)
    agg: list[dict[str, Any]] = [
        {
            "candidate_idx": i,
            "sum_score": 0.0,
            "count": 0,
            "wins": 0,
            "errors": 0,
            "lethal_shards": 0,
            "valid_shards": 0,
            "lethal_hp": None,
            "mean_score": float("-inf"),
            "lethal": False,
        }
        for i in range(n_cands)
    ]

    for resp in worker_responses:
        if not isinstance(resp, dict) or resp.get("type") == "error":
            continue
        rows = resp.get("results")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            cidx = _safe_int(row.get("candidate_idx"), -1)
            if not (0 <= cidx < n_cands):
                continue
            slot = agg[cidx]
            cnt = max(0, _safe_int(row.get("count"), 0))
            errs = max(0, _safe_int(row.get("errors"), 0))
            wins = max(0, _safe_int(row.get("wins"), 0))
            if "sum_score" in row and row["sum_score"] is not None:
                s_score = float(row["sum_score"])
            elif "mean_score" in row and row["mean_score"] is not None and cnt > 0:
                s_score = float(row["mean_score"]) * cnt
            else:
                s_score = 0.0

            slot["sum_score"] += s_score
            slot["count"] += cnt
            slot["wins"] += wins
            slot["errors"] += errs
            if cnt > 0:
                slot["valid_shards"] += 1
                if bool(row.get("lethal", False)):
                    slot["lethal_shards"] += 1
                    lhp = _safe_int(row.get("lethal_hp"), 0)
                    slot["lethal_hp"] = lhp if slot["lethal_hp"] is None else min(slot["lethal_hp"], lhp)

    valid_indices: list[int] = []
    lethal_indices: list[int] = []
    for slot in agg:
        cnt = slot["count"]
        if cnt > 0:
            slot["mean_score"] = slot["sum_score"] / float(cnt)
            valid_indices.append(slot["candidate_idx"])
            if slot["valid_shards"] > 0 and slot["lethal_shards"] == slot["valid_shards"]:
                slot["lethal"] = True
                slot["lethal_hp"] = int(slot["lethal_hp"] or 0)
                lethal_indices.append(slot["candidate_idx"])
            else:
                slot["lethal_hp"] = int(slot["lethal_hp"] or 0)
        else:
            slot["lethal_hp"] = 0

    if not valid_indices:
        first_errs = []
        for resp in worker_responses:
            if isinstance(resp, dict):
                for row in resp.get("results") or []:
                    if isinstance(row, dict) and row.get("first_error"):
                        first_errs.append(str(row["first_error"]))
                        break
            if first_errs:
                break
        err_detail = f" ({first_errs[0]})" if first_errs else ""
        raise RuntimeError(f"No valid rollout results returned by EngineSearchPool workers{err_detail}")

    if lethal_indices:
        card_lethal = [i for i in lethal_indices if candidates[i].get("action") != "use_potion"]
        pool_lethal = card_lethal if card_lethal else lethal_indices
        best_idx = max(
            pool_lethal,
            key=lambda i: (
                agg[i]["lethal_hp"],
                round(agg[i]["mean_score"], 3),
                _candidate_tie_priority(candidates[i], hand),
                -i,
            ),
        )
    else:
        best_idx = max(
            valid_indices,
            key=lambda i: (
                round(agg[i]["mean_score"], 3),
                agg[i]["wins"],
                _candidate_tie_priority(candidates[i], hand),
                -i,
            ),
        )
    return best_idx, agg


# ---------------------------------------------------------------------------
# EngineSearchPool
# ---------------------------------------------------------------------------

class EngineSearchPool:
    """Persistent pool of `N` sidecar `Sts2Headless` workers for parallel CRN combat search."""

    def __init__(
        self,
        num_workers: int | None = None,
        *,
        engine_cmd: list[str] | None = None,
        engine_env: dict[str, str] | None = None,
        timeout: float | None = None,
        workers: list[Any] | None = None,
    ) -> None:
        if workers is not None:
            self._num_workers = max(1, len(workers))
            self._workers: list[Any] = list(workers)
            self._custom_workers = True
        else:
            self._num_workers = (
                max(1, min(16, int(num_workers)))
                if num_workers is not None
                else _env_int("STS2_ENGINE_SEARCH_WORKERS", 8, min_val=1, max_val=16)
            )
            self._workers = []
            self._custom_workers = False

        self._engine_cmd = engine_cmd
        self._engine_env = engine_env
        self._timeout = float(timeout) if timeout is not None else _env_float("STS2_ENGINE_SEARCH_TIMEOUT", 120.0)
        self._executor: ThreadPoolExecutor | None = None
        self._worker_ckpt_keys: list[str | None] = [None] * self._num_workers
        self._cached_ckpt_key: str | None = None
        self._cached_state_json: str | None = None
        self._cached_transitions: list[dict[str, Any]] = []
        self._queued_ckpt_key: str | None = None
        self._queued_actions: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self._pool_stats: dict[str, int] = {
            "queue_hits": 0,
            "beam_lethals": 0,
            "beam_calls": 0,
            "stage2_calls": 0,
            "beam_node_evals": 0,
        }
        self._lock = threading.RLock()
        self._closed = False

        with _ACTIVE_POOLS_LOCK:
            _ACTIVE_POOLS.append(weakref.ref(self))

    def clear_action_queue(self) -> None:
        """Flush any cached deterministic Turn-1 follow-up actions."""
        with self._lock:
            self._queued_ckpt_key = None
            self._queued_actions.clear()

    def get_pool_stats(self) -> dict[str, int]:
        """Return pool-level beam/queue counters."""
        with self._lock:
            return dict(self._pool_stats)

    def reset_pool_stats(self) -> None:
        with self._lock:
            for k in self._pool_stats:
                self._pool_stats[k] = 0

    @staticmethod
    def _norm_card_entry(card: dict[str, Any]) -> str:
        raw = str(card.get("id") or card.get("name") or "").strip().upper()
        if "." in raw:
            raw = raw.rsplit(".", 1)[-1]
        return raw

    @classmethod
    def _state_matches_expected(
        cls,
        state: dict[str, Any],
        action_dict: dict[str, Any],
        expected: dict[str, Any],
    ) -> bool:
        if not isinstance(expected, dict) or not expected:
            return False
        player = state.get("player") or {}
        cur_round = _safe_int(state.get("round"), 0)
        cur_energy = _safe_int(state.get("energy", player.get("energy")), -1)
        cur_hp = _safe_int(player.get("hp", state.get("hp")), -1)
        if cur_round != _safe_int(expected.get("round"), -999):
            return False
        if cur_energy != _safe_int(expected.get("energy"), -999):
            return False
        if cur_hp != _safe_int(expected.get("player_hp"), -999):
            return False

        hand = state.get("hand") or []
        cur_hand_ids = [cls._norm_card_entry(c) for c in hand if isinstance(c, dict)]
        exp_hand_ids = [str(x).strip().upper() for x in (expected.get("hand_ids") or [])]
        if cur_hand_ids != exp_hand_ids:
            return False

        enemies_raw = state.get("enemies") or []
        cur_enemy_hps = [
            _safe_int(e.get("hp"), 0)
            for e in enemies_raw
            if isinstance(e, dict) and not bool(e.get("is_dead", False)) and _safe_int(e.get("hp"), 0) > 0
        ]
        exp_enemy_hps = [_safe_int(x, -1) for x in (expected.get("enemy_hps") or [])]
        if cur_enemy_hps != exp_enemy_hps:
            return False

        act_name = str(action_dict.get("action") or "")
        act_args = action_dict.get("args") or {}
        if act_name == "play_card":
            ci = _safe_int(act_args.get("card_index"), -1)
            if ci < 0 or ci >= len(hand):
                return False
            if not _card_playability(hand[ci], cur_energy):
                return False
        elif act_name == "use_potion":
            potions = player.get("potions") or state.get("potions") or []
            pi = _safe_int(act_args.get("potion_index"), -1)
            if pi < 0 or pi >= len(potions) or not isinstance(potions[pi], dict):
                return False
            pkey = _potion_key(potions[pi])
            if not pkey or "EMPTY" in pkey:
                return False
        elif act_name != "end_turn":
            return False
        return True

    def _try_pop_queued_action(
        self,
        state: dict[str, Any],
        ckpt_key: str | None,
    ) -> tuple[str, dict[str, Any]] | None:
        if not self._queued_actions or ckpt_key is None or ckpt_key != self._queued_ckpt_key:
            self._queued_actions.clear()
            self._queued_ckpt_key = None
            return None
        next_act, exp_state = self._queued_actions[0]
        if not self._state_matches_expected(state, next_act, exp_state):
            self._queued_actions.clear()
            self._queued_ckpt_key = None
            return None
        self._queued_actions.pop(0)
        if not self._queued_actions:
            self._queued_ckpt_key = None
        self._pool_stats["queue_hits"] += 1
        return (str(next_act["action"]), dict(next_act.get("args") or {}))

    def _queue_follow_up_steps(
        self,
        ckpt_key: str | None,
        actions: Sequence[dict[str, Any]],
        step_states: Sequence[dict[str, Any]],
    ) -> None:
        self._queued_actions.clear()
        self._queued_ckpt_key = None
        if ckpt_key is None or len(actions) <= 1 or len(step_states) != len(actions):
            return
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for act, snap in zip(actions[1:], step_states[1:]):
            if isinstance(act, dict) and isinstance(snap, dict):
                pairs.append((normalize_action_entry(act), dict(snap)))
        if pairs:
            self._queued_ckpt_key = ckpt_key
            self._queued_actions = pairs
    @property
    def num_workers(self) -> int:
        return self._num_workers

    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("EngineSearchPool is closed")
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._num_workers,
                thread_name_prefix="sts2-eng-search",
            )
        if not self._workers:
            from solver.eval_parallel import HeadlessEngine, _engine_env, resolve_engine_cmd

            cmd = self._engine_cmd or resolve_engine_cmd()
            env = dict(self._engine_env) if self._engine_env is not None else _engine_env()
            env.setdefault("DOTNET_gcServer", "0")
            env.setdefault("DOTNET_GCHeapCount", "1")
            env.setdefault("COMPlus_gcServer", "0")
            self._workers = [
                HeadlessEngine(cmd=cmd, env=env, default_timeout=self._timeout)
                for _ in range(self._num_workers)
            ]
            self._worker_ckpt_keys = [None] * self._num_workers

            # Start all sidecar Sts2Headless workers in parallel
            futs = [self._executor.submit(w.start) for w in self._workers]
            for fut in futs:
                fut.result()

    def _compute_checkpoint_key(self, state_json: str, transitions: list[dict[str, Any]]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(state_json.encode("utf-8"))
        h.update(b"\x00")
        h.update(json.dumps(transitions, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()

    def _send_with_retry(
        self,
        worker_idx: int,
        payload: dict[str, Any],
        *,
        resend_ckpt_on_restart: bool = False,
    ) -> dict[str, Any]:
        worker = self._workers[worker_idx]
        try:
            if hasattr(worker, "is_alive") and not worker.is_alive():
                worker.start()
                self._worker_ckpt_keys[worker_idx] = None
                if resend_ckpt_on_restart and self._cached_state_json is not None:
                    ckpt_resp = worker.send(
                        {
                            "cmd": "cache_combat_checkpoint",
                            "state_json": self._cached_state_json,
                            "transitions": self._cached_transitions,
                        },
                        timeout=self._timeout,
                    )
                    if ckpt_resp.get("type") != "error":
                        self._worker_ckpt_keys[worker_idx] = self._cached_ckpt_key
            return worker.send(payload, timeout=self._timeout)
        except Exception:
            if self._custom_workers or not hasattr(worker, "restart"):
                raise
            worker.restart()
            self._worker_ckpt_keys[worker_idx] = None
            if resend_ckpt_on_restart and self._cached_state_json is not None:
                ckpt_resp = worker.send(
                    {
                        "cmd": "cache_combat_checkpoint",
                        "state_json": self._cached_state_json,
                        "transitions": self._cached_transitions,
                    },
                    timeout=self._timeout,
                )
                if ckpt_resp.get("type") == "error":
                    raise RuntimeError(f"Checkpoint re-sync failed: {ckpt_resp.get('message')}")
                self._worker_ckpt_keys[worker_idx] = self._cached_ckpt_key
            return worker.send(payload, timeout=self._timeout)

    def cache_combat_checkpoint(
        self,
        pre_combat_save_json: str,
        pre_combat_transitions: Sequence[Any] | None = None,
    ) -> bool:
        """Lazily broadcast `cache_combat_checkpoint` ONCE per combat to all `N` workers in parallel."""
        norm_transitions = normalize_action_list(pre_combat_transitions)
        ckpt_key = self._compute_checkpoint_key(pre_combat_save_json, norm_transitions)

        with self._lock:
            self._ensure_started()
            assert self._executor is not None

            stale_indices = [
                i for i in range(self._num_workers)
                if self._worker_ckpt_keys[i] != ckpt_key
            ]
            self._cached_ckpt_key = ckpt_key
            self._cached_state_json = pre_combat_save_json
            self._cached_transitions = norm_transitions

            if not stale_indices:
                return True

            payload = {
                "cmd": "cache_combat_checkpoint",
                "state_json": pre_combat_save_json,
                "transitions": norm_transitions,
            }
            futs = [
                (i, self._executor.submit(self._send_with_retry, i, payload, resend_ckpt_on_restart=False))
                for i in stale_indices
            ]
            all_ok = True
            for i, fut in futs:
                resp = fut.result()
                if isinstance(resp, dict) and resp.get("type") != "error":
                    self._worker_ckpt_keys[i] = ckpt_key
                else:
                    # Retry once after restarting the worker on transient checkpoint error
                    w = self._workers[i]
                    retry_ok = False
                    if not self._custom_workers and hasattr(w, "restart"):
                        try:
                            w.restart()
                            r2 = w.send(payload, timeout=self._timeout)
                            if isinstance(r2, dict) and r2.get("type") != "error":
                                self._worker_ckpt_keys[i] = ckpt_key
                                retry_ok = True
                        except Exception:
                            retry_ok = False
                    if not retry_ok:
                        self._worker_ckpt_keys[i] = None
                        all_ok = False
            return all_ok

    def rollout_budget_for_state(self, state: dict[str, Any]) -> tuple[int, int]:
        """Return `(num_rollouts, horizon)` for the current combat tier."""
        ctx = state.get("context") or {}
        act = max(1, _safe_int(ctx.get("act", state.get("act")), 1))
        room_type = room_type_from_state(state)
        boss_id = boss_id_from_state(state)

        if room_type == 2 and act >= 3:
            def_h = 10 if boss_id in (10, 12) else 9
            return (
                _env_int("STS2_ENGINE_SEARCH_A3B_ROLLOUTS", 48, min_val=1, max_val=4096),
                _env_int("STS2_ENGINE_SEARCH_A3B_HORIZON", def_h, min_val=1, max_val=20),
            )
        if room_type == 2:
            def_h = 9 if boss_id in (4, 6) else 8
            return (
                _env_int("STS2_ENGINE_SEARCH_BOSS_ROLLOUTS", 36, min_val=1, max_val=4096),
                _env_int("STS2_ENGINE_SEARCH_BOSS_HORIZON", def_h, min_val=1, max_val=20),
            )
        if room_type == 1:
            return (
                _env_int("STS2_ENGINE_SEARCH_ELITE_ROLLOUTS", 24, min_val=1, max_val=4096),
                _env_int("STS2_ENGINE_SEARCH_ELITE_HORIZON", 6, min_val=1, max_val=20),
            )
        return (
            _env_int("STS2_ENGINE_SEARCH_MONSTER_ROLLOUTS", 16, min_val=1, max_val=4096),
            _env_int("STS2_ENGINE_SEARCH_MONSTER_HORIZON", 4, min_val=1, max_val=20),
        )
    def choose_combat_action(
        self,
        state: dict[str, Any],
        combat_history: Sequence[Any] | None = None,
        *,
        pre_combat_save_json: str | None = None,
        pre_combat_transitions: Sequence[Any] | None = None,
        num_rollouts: int | None = None,
        horizon: int | None = None,
        potions_used_this_combat: int = 0,
        rich_az_w: float | None = None,
        rich_hp_w: float | None = None,
        rich_run_w: float | None = None,
        az_pol_w: float | None = None,
        return_stats: bool = False,
    ) -> tuple[str, dict[str, Any]] | tuple[tuple[str, dict[str, Any]], dict[str, Any]]:
        """Evaluate complete Turn-1 lines via Stage-1 Beam Search + Stage-2 parallel CRN rollouts."""
        candidates = build_combat_candidates(state, potions_used_this_combat=potions_used_this_combat)
        if len(candidates) <= 1:
            self.clear_action_queue()
            only = candidates[0] if candidates else {"action": "end_turn", "args": {}}
            act_tuple = (str(only["action"]), dict(only.get("args") or {}))
            if return_stats:
                return act_tuple, {"candidates": candidates, "summary": [], "short_circuit": True}
            return act_tuple

        with self._lock:
            self._ensure_started()
            assert self._executor is not None

            if pre_combat_save_json is not None:
                ok = self.cache_combat_checkpoint(pre_combat_save_json, pre_combat_transitions)
                if not ok:
                    raise RuntimeError("Failed to broadcast combat checkpoint to EngineSearchPool workers")
            elif self._cached_state_json is None:
                raise RuntimeError("No cached combat checkpoint available for EngineSearchPool")

            # Fast-path: pop validated deterministic Turn-1 follow-up from our action queue!
            queued_act = self._try_pop_queued_action(state, self._cached_ckpt_key)
            if queued_act is not None:
                if return_stats:
                    return queued_act, {
                        "candidates": candidates,
                        "summary": [],
                        "queue_hit": True,
                        "short_circuit": True,
                    }
                return queued_act

            ctx = state.get("context") or {}
            player = state.get("player") or {}
            act = max(1, _safe_int(ctx.get("act", state.get("act")), 1))
            floor = max(1, _safe_int(ctx.get("floor", state.get("floor")), 1))
            room_type = room_type_from_state(state)
            boss_id = boss_id_from_state(state)
            round_num = max(1, _safe_int(state.get("round"), 1))
            energy = _safe_int(state.get("energy", player.get("energy")), 0)
            player_hp = _safe_int(player.get("hp", state.get("hp")), 50)

            def_rollouts, def_horizon = self.rollout_budget_for_state(state)
            n_rollouts = max(1, int(num_rollouts)) if num_rollouts is not None else def_rollouts
            hor = max(1, int(horizon)) if horizon is not None else def_horizon

            norm_history = normalize_action_list(combat_history)
            crn_seeds = generate_crn_seeds(
                n_rollouts,
                act=act,
                floor=floor,
                round_num=round_num,
                history_len=len(norm_history),
                energy=energy,
                player_hp=player_hp,
            )
            w_rich_az = (
                float(rich_az_w)
                if rich_az_w is not None
                else _env_float("STS2_ENGINE_SEARCH_RICH_AZ_W", 4200.0, "STS2_RICH_AZ_WEIGHT")
            )
            w_rich_hp = (
                float(rich_hp_w)
                if rich_hp_w is not None
                else _env_float("STS2_ENGINE_SEARCH_RICH_HP_W", 40.0, "STS2_RICH_AZ_HP_WEIGHT")
            )
            w_rich_run = (
                float(rich_run_w)
                if rich_run_w is not None
                else _env_float("STS2_ENGINE_SEARCH_RICH_RUN_W", 1100.0, "STS2_RICH_AZ_RUN_WEIGHT")
            )
            w_az_pol = (
                float(az_pol_w)
                if az_pol_w is not None
                else _env_float("STS2_ENGINE_SEARCH_AZ_POL_W", 35.0, "STS2_AZ_POL_W")
            )

            hand_cards = state.get("hand") or []
            use_beam = (_env_int("STS2_ENGINE_SEARCH_BEAM", 1, min_val=0, max_val=1) == 1) and (not self._custom_workers)

            # ------------------------------------------------------------------
            # Stage 1: Parallel In-Engine Complete-Turn Beam Search
            # ------------------------------------------------------------------
            if use_beam:
                if room_type >= 2:
                    beam_w = _env_int("STS2_ENGINE_BEAM_WIDTH_BOSS", 5, min_val=2, max_val=12)
                    beam_d = _env_int("STS2_ENGINE_BEAM_DEPTH_BOSS", 8, min_val=2, max_val=10)
                    beam_evals = _env_int("STS2_ENGINE_BEAM_EVALS_BOSS", 46, min_val=8, max_val=120)
                    top_k_lines = _env_int("STS2_ENGINE_BEAM_TOPK_BOSS", 6, min_val=2, max_val=10)
                elif room_type == 1:
                    beam_w = _env_int("STS2_ENGINE_BEAM_WIDTH_ELITE", 4, min_val=2, max_val=12)
                    beam_d = _env_int("STS2_ENGINE_BEAM_DEPTH_ELITE", 7, min_val=2, max_val=10)
                    beam_evals = _env_int("STS2_ENGINE_BEAM_EVALS_ELITE", 34, min_val=8, max_val=120)
                    top_k_lines = _env_int("STS2_ENGINE_BEAM_TOPK_ELITE", 6, min_val=2, max_val=10)
                else:
                    beam_w = _env_int("STS2_ENGINE_BEAM_WIDTH_MONSTER", 4, min_val=2, max_val=12)
                    beam_d = _env_int("STS2_ENGINE_BEAM_DEPTH_MONSTER", 6, min_val=2, max_val=10)
                    beam_evals = _env_int("STS2_ENGINE_BEAM_EVALS_MONSTER", 26, min_val=6, max_val=100)
                    top_k_lines = _env_int("STS2_ENGINE_BEAM_TOPK_MONSTER", 5, min_val=2, max_val=10)

                # Round-robin shard root candidates across workers so Stage 1 runs in parallel!
                n_beam_workers = min(self._num_workers, len(candidates))
                cand_shards: list[list[dict[str, Any]]] = [[] for _ in range(n_beam_workers)]
                for idx_c, c_item in enumerate(candidates):
                    cand_shards[idx_c % n_beam_workers].append(c_item)

                beam_seed = int(crn_seeds[0]) if crn_seeds else 1
                beam_base: dict[str, Any] = {
                    "cmd": "eval_combat_turn_beam",
                    "history": norm_history,
                    "beam_seed": beam_seed,
                    "beam_width": beam_w,
                    "max_depth": beam_d,
                    "max_node_evals": beam_evals,
                    "max_return_lines": top_k_lines,
                    "act": act,
                    "floor": floor,
                    "room_type": room_type,
                    "boss_id": boss_id,
                    "rich_az_w": w_rich_az,
                    "rich_hp_w": w_rich_hp,
                    "rich_run_w": w_rich_run,
                    "az_pol_w": w_az_pol,
                    "potions_used_this_combat": max(0, int(potions_used_this_combat)),
                }
                self._pool_stats["beam_calls"] += 1
                beam_futs = [
                    self._executor.submit(
                        self._send_with_retry,
                        w_idx,
                        {**beam_base, "root_candidates": shard},
                        resend_ckpt_on_restart=True,
                    )
                    for w_idx, shard in enumerate(cand_shards)
                ]
                beam_resps = [fut.result() for fut in beam_futs]

                # Collect lethal shortcut & all completed Turn-1 lines across workers
                best_lethal: dict[str, Any] | None = None
                merged_by_sig: dict[str, dict[str, Any]] = {}
                for resp in beam_resps:
                    if not isinstance(resp, dict) or resp.get("type") == "error":
                        continue
                    self._pool_stats["beam_node_evals"] += max(0, _safe_int(resp.get("node_evals"), 0))
                    leth = resp.get("lethal")
                    if isinstance(leth, dict) and leth.get("actions"):
                        if best_lethal is None:
                            best_lethal = leth
                        else:
                            cand_key = (
                                -_safe_int(leth.get("potions_used"), 99),
                                _safe_int(leth.get("lethal_hp"), 0),
                                -len(leth.get("actions") or []),
                            )
                            cur_key = (
                                -_safe_int(best_lethal.get("potions_used"), 99),
                                _safe_int(best_lethal.get("lethal_hp"), 0),
                                -len(best_lethal.get("actions") or []),
                            )
                            if cand_key > cur_key:
                                best_lethal = leth
                    for line in resp.get("lines") or []:
                        if not isinstance(line, dict) or not line.get("actions"):
                            continue
                        sig = str(line.get("eot_sig") or "")
                        if not sig:
                            sig = json.dumps(line.get("actions"), sort_keys=True, separators=(",", ":"))
                        prev = merged_by_sig.get(sig)
                        if prev is None:
                            merged_by_sig[sig] = line
                        else:
                            sc_new = float(line.get("eot_score", -1e9))
                            sc_old = float(prev.get("eot_score", -1e9))
                            better = sc_new > sc_old + 1e-3
                            if not better and abs(sc_new - sc_old) <= 1e-3:
                                new_key = (
                                    -_safe_int(line.get("potions_used"), 0),
                                    1 if bool(line.get("is_complete_turn", False)) else 0,
                                    len(line.get("actions") or []),
                                )
                                old_key = (
                                    -_safe_int(prev.get("potions_used"), 0),
                                    1 if bool(prev.get("is_complete_turn", False)) else 0,
                                    len(prev.get("actions") or []),
                                )
                                better = new_key > old_key
                            if better:
                                merged_by_sig[sig] = line

                # Instant Exact Turn-1 Lethal Shortcut (0 multi-turn rollouts!)
                if best_lethal is not None:
                    self._pool_stats["beam_lethals"] += 1
                    l_acts = [normalize_action_entry(a) for a in (best_lethal.get("actions") or [])]
                    l_snaps = list(best_lethal.get("step_states") or [])
                    self._queue_follow_up_steps(self._cached_ckpt_key, l_acts, l_snaps)
                    first_act = l_acts[0]
                    act_tuple = (str(first_act["action"]), dict(first_act.get("args") or {}))
                    if return_stats:
                        return act_tuple, {
                            "candidates": candidates,
                            "lethal_shortcut": True,
                            "lethal_hp": _safe_int(best_lethal.get("lethal_hp"), 0),
                            "seq_len": len(l_acts),
                            "short_circuit": True,
                        }
                    return act_tuple

                # Merge & pick top K diverse Turn-1 lines for Stage-2 CRN rollouts
                all_lines = sorted(
                    merged_by_sig.values(),
                    key=lambda ln: (
                        float(ln.get("eot_score", -1e9)),
                        -_safe_int(ln.get("potions_used"), 0),
                    ),
                    reverse=True,
                )
                if all_lines:
                    def _first_action_key(ln: dict[str, Any]) -> str:
                        a0 = (ln.get("actions") or [{}])[0]
                        return json.dumps(normalize_action_entry(a0), sort_keys=True, separators=(",", ":"))

                    selected_lines: list[dict[str, Any]] = []
                    selected_ids: set[int] = set()
                    seen_first: set[str] = set()

                    # Pass 1: top lines with distinct first actions (ensures rich Turn-1 diversity!)
                    for idx_l, ln in enumerate(all_lines):
                        if len(selected_lines) >= top_k_lines:
                            break
                        fk = _first_action_key(ln)
                        if idx_l == 0 or fk not in seen_first:
                            selected_lines.append(ln)
                            selected_ids.add(idx_l)
                            seen_first.add(fk)

                    # Pass 2: fill remaining top_k_lines by highest EOT score (captures distinct multi-card endings!)
                    for idx_l, ln in enumerate(all_lines):
                        if len(selected_lines) >= top_k_lines:
                            break
                        if idx_l not in selected_ids:
                            selected_lines.append(ln)
                            selected_ids.add(idx_l)

                    # Always guarantee best no-potion line, best potion line (if present), and end_turn (if present)
                    # while keeping total lines bounded cleanly at `top_k_lines` (or `top_k_lines + 1` for end_turn)
                    if not any(_safe_int(ln.get("potions_used"), 0) == 0 for ln in selected_lines):
                        for idx_l, ln in enumerate(all_lines):
                            if _safe_int(ln.get("potions_used"), 0) == 0:
                                if len(selected_lines) >= top_k_lines:
                                    selected_lines[-1] = ln
                                else:
                                    selected_lines.append(ln)
                                selected_ids.add(idx_l)
                                break
                    if not any(_safe_int(ln.get("potions_used"), 0) > 0 for ln in selected_lines):
                        for idx_l, ln in enumerate(all_lines):
                            if _safe_int(ln.get("potions_used"), 0) > 0:
                                if len(selected_lines) >= top_k_lines and len(selected_lines) >= 2:
                                    selected_lines[-1] = ln
                                else:
                                    selected_lines.append(ln)
                                selected_ids.add(idx_l)
                                break
                    if not any(
                        len(ln.get("actions") or []) == 1 and (ln["actions"][0].get("action") == "end_turn")
                        for ln in selected_lines
                    ):
                        for idx_l, ln in enumerate(all_lines):
                            acts_l = ln.get("actions") or []
                            if len(acts_l) == 1 and acts_l[0].get("action") == "end_turn":
                                selected_lines.append(ln)
                                selected_ids.add(idx_l)
                                break

                    # Single-line shortcut
                    if len(selected_lines) == 1:
                        ln0 = selected_lines[0]
                        s_acts = [normalize_action_entry(a) for a in (ln0.get("actions") or [])]
                        if not bool(ln0.get("had_random_target", False)):
                            self._queue_follow_up_steps(self._cached_ckpt_key, s_acts, ln0.get("step_states") or [])
                        first_act = s_acts[0]
                        act_tuple = (str(first_act["action"]), dict(first_act.get("args") or {}))
                        if return_stats:
                            return act_tuple, {"candidates": candidates, "selected_lines": 1, "short_circuit": True}
                        return act_tuple

                    # ----------------------------------------------------------
                    # Stage 2: Parallel CRN Multi-Turn Rollouts over top K lines
                    # (with 2-stage CRN halving when K >= 4 and R >= 24 for ~2x speedup!)
                    # ----------------------------------------------------------
                    seq_payload_list = [
                        {
                            "actions": [normalize_action_entry(a) for a in (ln.get("actions") or [])],
                            "is_complete_turn": bool(ln.get("is_complete_turn", False)),
                        }
                        for ln in selected_lines
                    ]
                    first_action_reps = [sp["actions"][0] for sp in seq_payload_list]

                    def _run_seq_batch(batch_seqs: list[dict[str, Any]], batch_seeds: list[int]) -> list[dict[str, Any]]:
                        batch_shards = split_crn_seeds(batch_seeds, self._num_workers)
                        seq_base: dict[str, Any] = {
                            "cmd": "eval_combat_sequences",
                            "history": norm_history,
                            "sequences": batch_seqs,
                            "horizon": hor,
                            "act": act,
                            "floor": floor,
                            "room_type": room_type,
                            "boss_id": boss_id,
                            "rich_az_w": w_rich_az,
                            "rich_hp_w": w_rich_hp,
                            "rich_run_w": w_rich_run,
                            "az_pol_w": w_az_pol,
                            "potions_used_this_combat": max(0, int(potions_used_this_combat)),
                        }
                        futs = [
                            self._executor.submit(
                                self._send_with_retry,
                                w_idx,
                                {**seq_base, "crn_seeds": shard},
                                resend_ckpt_on_restart=True,
                            )
                            for w_idx, shard in enumerate(batch_shards)
                        ]
                        return [fut.result() for fut in futs]

                    self._pool_stats["stage2_calls"] += 1
                    if len(seq_payload_list) >= 4 and len(crn_seeds) >= 24:
                        stage_a_n = 8 if len(crn_seeds) <= 24 else 12
                        stage_a_seeds = crn_seeds[:stage_a_n]
                        stage_b_seeds = crn_seeds[stage_a_n:]
                        resp_2a = _run_seq_batch(seq_payload_list, stage_a_seeds)
                        best_2a, summ_2a = aggregate_candidate_results(
                            first_action_reps, resp_2a, hand=hand_cards
                        )
                        if summ_2a[best_2a]["lethal"] and _safe_int(selected_lines[best_2a].get("potions_used"), 0) == 0:
                            best_seq_idx, seq_summary = best_2a, summ_2a
                        else:
                            ranked_2a = sorted(
                                [s for s in summ_2a if s["count"] > 0],
                                key=lambda s: (
                                    1 if s["lethal"] else 0,
                                    round(s["mean_score"], 3),
                                    s["wins"],
                                    _candidate_tie_priority(first_action_reps[s["candidate_idx"]], hand_cards),
                                    -s["candidate_idx"],
                                ),
                                reverse=True,
                            )
                            fin_idx: list[int] = [s["candidate_idx"] for s in ranked_2a[:3]]
                            # Keep best potion line if in top 5 so potion decisions get full Stage-2B CRN seeds
                            for s in ranked_2a[3:5]:
                                ci_s = s["candidate_idx"]
                                if ci_s not in fin_idx and _safe_int(selected_lines[ci_s].get("potions_used"), 0) > 0:
                                    fin_idx.append(ci_s)
                                    break
                            fin_seqs = [seq_payload_list[i] for i in fin_idx]
                            resp_2b_raw = _run_seq_batch(fin_seqs, stage_b_seeds)
                            remapped_2b: list[dict[str, Any]] = []
                            for r in resp_2b_raw:
                                if not isinstance(r, dict) or r.get("type") == "error":
                                    continue
                                new_rows = []
                                for row in r.get("results") or []:
                                    if not isinstance(row, dict):
                                        continue
                                    fi = _safe_int(row.get("candidate_idx"), -1)
                                    if 0 <= fi < len(fin_idx):
                                        new_rows.append({**row, "candidate_idx": fin_idx[fi]})
                                remapped_2b.append({**r, "results": new_rows})
                            best_seq_idx, seq_summary = aggregate_candidate_results(
                                first_action_reps, list(resp_2a) + remapped_2b, hand=hand_cards
                            )
                            fin_set = set(fin_idx)
                            if best_seq_idx not in fin_set:
                                valid_fin = [i for i in fin_idx if seq_summary[i]["count"] > 0]
                                if valid_fin:
                                    best_seq_idx = max(
                                        valid_fin,
                                        key=lambda i: (
                                            1 if seq_summary[i]["lethal"] else 0,
                                            round(seq_summary[i]["mean_score"], 3),
                                            seq_summary[i]["wins"],
                                            _candidate_tie_priority(first_action_reps[i], hand_cards),
                                            -i,
                                        ),
                                    )
                    else:
                        seq_resps = _run_seq_batch(seq_payload_list, crn_seeds)
                        best_seq_idx, seq_summary = aggregate_candidate_results(
                            first_action_reps, seq_resps, hand=hand_cards
                        )
                    win_line = selected_lines[best_seq_idx]
                    win_acts = seq_payload_list[best_seq_idx]["actions"]
                    win_snaps = list(win_line.get("step_states") or [])
                    # Queue deterministic prefix steps (strict state validation flushes on any surprise!)
                    self._queue_follow_up_steps(self._cached_ckpt_key, win_acts, win_snaps)
                    first_act = win_acts[0]
                    act_tuple = (str(first_act["action"]), dict(first_act.get("args") or {}))
                    if return_stats:
                        return act_tuple, {
                            "candidates": candidates,
                            "selected_lines": len(selected_lines),
                            "summary": seq_summary,
                            "best_idx": best_seq_idx,
                            "seq_len": len(win_acts),
                            "num_rollouts": n_rollouts,
                            "horizon": hor,
                            "boss_id": boss_id,
                            "room_type": room_type,
                            "short_circuit": False,
                        }
                    return act_tuple

            # ------------------------------------------------------------------
            # Legacy single-action CRN rollout path (fallback / beam=0 / mocks)
            # ------------------------------------------------------------------
            def _run_eval_batch(batch_cands: list[dict[str, Any]], batch_seeds: list[int]) -> list[dict[str, Any]]:
                batch_shards = split_crn_seeds(batch_seeds, self._num_workers)
                base_payload: dict[str, Any] = {
                    "cmd": "eval_combat_candidates",
                    "history": norm_history,
                    "candidates": batch_cands,
                    "horizon": hor,
                    "act": act,
                    "floor": floor,
                    "room_type": room_type,
                    "boss_id": boss_id,
                    "rich_az_w": w_rich_az,
                    "rich_hp_w": w_rich_hp,
                    "rich_run_w": w_rich_run,
                    "az_pol_w": w_az_pol,
                    "potions_used_this_combat": max(0, int(potions_used_this_combat)),
                }
                futs = []
                for worker_idx, shard in enumerate(batch_shards):
                    payload = {**base_payload, "crn_seeds": shard}
                    futs.append(
                        self._executor.submit(
                            self._send_with_retry,
                            worker_idx,
                            payload,
                            resend_ckpt_on_restart=True,
                        )
                    )
                return [fut.result() for fut in futs]

            if len(candidates) > 4 and len(crn_seeds) >= 16:
                if len(crn_seeds) <= 32:
                    stage_a_n = 8
                elif len(crn_seeds) <= 48:
                    stage_a_n = 12
                else:
                    stage_a_n = max(8, min(16, len(crn_seeds) // 3))
                stage_a_seeds = crn_seeds[:stage_a_n]
                stage_b_seeds = crn_seeds[stage_a_n:]
                resp_a = _run_eval_batch(candidates, stage_a_seeds)
                best_a, summ_a = aggregate_candidate_results(candidates, resp_a, hand=hand_cards)

                if summ_a[best_a]["lethal"] and candidates[best_a].get("action") != "use_potion":
                    best_idx, summary = best_a, summ_a
                else:
                    ranked = sorted(
                        [s for s in summ_a if s["count"] > 0],
                        key=lambda s: (
                            1 if s["lethal"] else 0,
                            round(s["mean_score"], 3),
                            s["wins"],
                            _candidate_tie_priority(candidates[s["candidate_idx"]], hand_cards),
                            -s["candidate_idx"],
                        ),
                        reverse=True,
                    )
                    finalist_orig: list[int] = []
                    seen_buckets: set[int] = set()
                    for rank_i, s in enumerate(ranked):
                        if len(finalist_orig) >= 4:
                            break
                        cidx = s["candidate_idx"]
                        bucket = int(round(s["mean_score"]))
                        if rank_i == 0 or bucket not in seen_buckets:
                            finalist_orig.append(cidx)
                            seen_buckets.add(bucket)
                    for s in ranked:
                        if len(finalist_orig) >= 4:
                            break
                        cidx = s["candidate_idx"]
                        if cidx not in finalist_orig:
                            finalist_orig.append(cidx)
                    for s in ranked[:8]:
                        cidx = s["candidate_idx"]
                        if cidx not in finalist_orig and candidates[cidx].get("action") == "use_potion":
                            finalist_orig.append(cidx)
                            break
                    finalist_cands = [candidates[i] for i in finalist_orig]
                    resp_b_raw = _run_eval_batch(finalist_cands, stage_b_seeds)
                    remapped_b: list[dict[str, Any]] = []
                    for r in resp_b_raw:
                        if not isinstance(r, dict) or r.get("type") == "error":
                            continue
                        new_rows = []
                        for row in r.get("results") or []:
                            if not isinstance(row, dict):
                                continue
                            fi = _safe_int(row.get("candidate_idx"), -1)
                            if 0 <= fi < len(finalist_orig):
                                new_rows.append({**row, "candidate_idx": finalist_orig[fi]})
                        remapped_b.append({**r, "results": new_rows})
                    best_idx, summary = aggregate_candidate_results(candidates, list(resp_a) + remapped_b, hand=hand_cards)
                    finalist_set = set(finalist_orig)
                    if best_idx not in finalist_set:
                        valid_fin = [i for i in finalist_orig if summary[i]["count"] > 0]
                        if valid_fin:
                            lethal_fin = [i for i in valid_fin if summary[i]["lethal"]]
                            if lethal_fin:
                                card_l = [i for i in lethal_fin if candidates[i].get("action") != "use_potion"]
                                pool_l = card_l if card_l else lethal_fin
                                best_idx = max(
                                    pool_l,
                                    key=lambda i: (
                                        summary[i]["lethal_hp"],
                                        round(summary[i]["mean_score"], 3),
                                        _candidate_tie_priority(candidates[i], hand_cards),
                                        -i,
                                    ),
                                )
                            else:
                                best_idx = max(
                                    valid_fin,
                                    key=lambda i: (
                                        round(summary[i]["mean_score"], 3),
                                        summary[i]["wins"],
                                        _candidate_tie_priority(candidates[i], hand_cards),
                                        -i,
                                    ),
                                )
            else:
                responses = _run_eval_batch(candidates, crn_seeds)
                best_idx, summary = aggregate_candidate_results(candidates, responses, hand=hand_cards)

        best_cand = candidates[best_idx]
        act_tuple = (str(best_cand["action"]), dict(best_cand.get("args") or {}))
        if return_stats:
            return act_tuple, {
                "candidates": candidates,
                "summary": summary,
                "best_idx": best_idx,
                "num_rollouts": n_rollouts,
                "horizon": hor,
                "boss_id": boss_id,
                "room_type": room_type,
                "short_circuit": False,
            }
        return act_tuple

    def close(self) -> None:
        with self._lock:
            self._closed = True
            workers = self._workers
            self._workers = []
            self._worker_ckpt_keys = []
            executor = self._executor
            self._executor = None

        for w in workers:
            try:
                if hasattr(w, "close"):
                    w.close()
            except Exception:
                pass
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)
            except Exception:
                pass

    def __enter__(self) -> EngineSearchPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
