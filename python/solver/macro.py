"""Macro decision-making for the Defect Blitz Ascension 5 solver.

Handles non-combat decisions:
- Card rewards (deck-aware synergy scoring & lean deck skip thresholds)
- Card selections (Neow draft, upgrade, removal/transform, enchant, combat)
- Blitz shop entry selection
- Rest site decisions (Heal vs Smith before Blitz bosses)
- Event option selection
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
import os
import re
import threading
import sys
from typing import Any, Callable


def _load_evolved_params() -> dict[str, float]:
    path_override = os.environ.get("STS2_EVOLVED_PARAMS_PATH", "").strip()
    raw_flag = os.environ.get("STS2_EVOLVED_PARAMS")
    flag = (raw_flag if raw_flag is not None else "0").strip()
    if path_override and (raw_flag is None or flag.lower() not in ("0", "false", "no", "off")):
        path = path_override
    elif not flag or flag.lower() in ("0", "false", "no", "off"):
        return {}
    elif flag.lower() in ("1", "true", "yes", "on"):
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(repo_root, "results", "evolved_blitz_params.json")
    else:
        path = flag
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        params = payload.get("params") if isinstance(payload, dict) else None
        if isinstance(params, dict):
            out = {str(k): float(v) for k, v in params.items() if isinstance(v, (int, float))}
            clean_shop = os.environ.get("STS2_CLEAN_SHOP_PARAMS", "1").strip().lower() in ("1", "true", "yes", "on")
            if clean_shop:
                for clamp_key in ("shop_removal_bonus", "shop_upgrade_bonus", "shop_transform_bonus", "skip_offset"):
                    if clamp_key in out and out[clamp_key] < 0.0:
                        out[clamp_key] = 0.0
            return out
    except Exception:
        pass
    return {}


_EVOLVED_PARAMS = _load_evolved_params()


def _count_real_potions(potions: Any) -> int:
    """Count real usable potions, excluding empty slots and Potion-Shaped Rock."""
    if not isinstance(potions, (list, tuple)):
        return 0
    count = 0
    for p in potions:
        if not p:
            continue
        if isinstance(p, dict):
            pname = str(p.get("name") or "").strip().lower()
            pid = str(p.get("id") or "").strip().lower()
            if not pname and not pid:
                continue
            if "empty" in pname or "empty" in pid:
                continue
            if "potion-shaped rock" in pname or "potion_shaped_rock" in pid or "potion_shaped_rock" in pname:
                continue
            count += 1
        elif isinstance(p, str):
            ps = p.strip().lower()
            if not ps or "empty" in ps or "potion-shaped rock" in ps or "potion_shaped_rock" in ps:
                continue
            count += 1
    return count


def _real_potions_list(potions: Any) -> list[Any]:
    """Return only real usable potions, excluding empty slots and Potion-Shaped Rock."""
    if not isinstance(potions, (list, tuple)):
        return []
    out: list[Any] = []
    for p in potions:
        if not p:
            continue
        if isinstance(p, dict):
            pname = str(p.get("name") or "").strip().lower()
            pid = str(p.get("id") or "").strip().lower()
            if not pname and not pid:
                continue
            if "empty" in pname or "empty" in pid:
                continue
            if "potion-shaped rock" in pname or "potion_shaped_rock" in pid or "potion_shaped_rock" in pname:
                continue
            out.append(p)
        elif isinstance(p, str):
            ps = p.strip().lower()
            if not ps or "empty" in ps or "potion-shaped rock" in ps or "potion_shaped_rock" in ps:
                continue
            out.append(p)
    return out


def _load_evolved_card_tiers_by_act() -> dict[int, dict[str, float]]:
    flag = os.environ.get("STS2_EVOLVED_TIERS_BY_ACT", "0").strip()
    if not flag or flag.lower() in ("0", "false", "no", "off"):
        return {}
    if flag.lower() in ("1", "true", "yes", "on"):
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(repo_root, "results", "evolved_card_tiers_by_act.json")
    else:
        path = flag
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            return {}
        out: dict[int, dict[str, float]] = {}
        for act_num, key in ((1, "act1"), (2, "act2"), (3, "act3")):
            raw = payload.get(key)
            if not isinstance(raw, dict):
                continue
            act_map: dict[str, float] = {}
            for k, v in raw.items():
                if isinstance(v, (int, float)):
                    cid = str(k).strip().upper()
                    if cid.startswith("CARD."):
                        cid = cid[5:]
                    cid = cid.replace(" ", "_").replace("-", "_")
                    if cid:
                        act_map[cid] = max(-3.0, min(3.0, float(v)))
            if act_map:
                out[act_num] = act_map
        return out
    except Exception:
        return {}


_EVOLVED_TIERS_BY_ACT: dict[int, dict[str, float]] = _load_evolved_card_tiers_by_act()


def _env_float(name: str, default: float, evo_key: str | None = None) -> float:
    raw = os.environ.get(name)
    if raw is not None and raw != "":
        try:
            return float(raw)
        except ValueError:
            pass
    if evo_key and evo_key in _EVOLVED_PARAMS:
        return _EVOLVED_PARAMS[evo_key]
    return default


# Optional tunable macro overrides (defaults = Candidate #10 validated optimal)
_SKIP_OFFSET = _env_float("STS2_SKIP_OFFSET", 0.3, "skip_offset")
_HEAL_OFFSET = _env_float("STS2_HEAL_OFFSET", 0.06, "heal_offset")
_SCALING_URGENCY = _env_float("STS2_SCALING_URGENCY", 1.31, "scaling_urgency")
_REST_HEAL_ACT1 = _env_float("STS2_REST_HEAL_ACT1", 0.72, "rest_heal_act1")
_REST_HEAL_ACT2 = _env_float("STS2_REST_HEAL_ACT2", 0.68, "rest_heal_act2")
_REST_HEAL_ACT3 = _env_float("STS2_REST_HEAL_ACT3", 0.78, "rest_heal_act3")
_POWER_TIER_OFFSET = _env_float("STS2_POWER_TIER_OFFSET", 0.0, "power_tier_offset")
_ATTACK_TIER_OFFSET = _env_float("STS2_ATTACK_TIER_OFFSET", 0.0, "attack_tier_offset")
_SKILL_TIER_OFFSET = _env_float("STS2_SKILL_TIER_OFFSET", 0.0, "skill_tier_offset")
_TARGET_DECK_SIZE = _env_float("STS2_TARGET_DECK_SIZE", 18.0, "target_deck_size")
_EVOLVED_TIERS_BY_ACT_SCALE = _env_float("STS2_EVOLVED_TIERS_BY_ACT_SCALE", 1.0)
# Optional MacroValueNet neural evaluation (lazy-loaded on CPU when STS2_USE_NET=1)
_MACRO_NET_CACHE: dict[str, Any] = {}
_MACRO_NET_THREADS_SET: bool = False


def _use_net_enabled() -> bool:
    return os.environ.get("STS2_USE_NET", "0").strip().lower() in ("1", "true", "yes", "on")


def _macro_net_weight() -> float:
    return _env_float("STS2_MACRO_NET_WEIGHT", 1.0)


def _resolve_macro_net_path() -> str:
    raw = os.environ.get("STS2_MACRO_NET_PATH", "").strip()
    if raw:
        return raw
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "models", "macro_net.pt")


def _get_macro_net() -> tuple[Any, Any, Any] | None:
    """Lazy-load MacroValueNet on CPU (1 thread) when STS2_USE_NET=1.

    Returns ``(model, score_macro_states, extract_macro_features)`` or ``None``.
    """
    global _MACRO_NET_THREADS_SET
    if not _use_net_enabled():
        return None
    path = _resolve_macro_net_path()
    if path in _MACRO_NET_CACHE:
        return _MACRO_NET_CACHE[path]
    if not os.path.isfile(path):
        _MACRO_NET_CACHE[path] = None
        return None
    try:
        import torch
        from .collect_data import extract_macro_features
        from .rl_model import load_macro_checkpoint, score_macro_states

        if not _MACRO_NET_THREADS_SET:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            _MACRO_NET_THREADS_SET = True
        model, _ = load_macro_checkpoint(path, device="cpu", eval_mode=True)
        entry = (model, score_macro_states, extract_macro_features)
    except Exception:
        entry = None
    _MACRO_NET_CACHE[path] = entry
    return entry


# Optional RealDeckValueNet neural evaluation (lazy-loaded on CPU when STS2_USE_REAL_DECK_NET=1)
_REAL_DECK_NET_CACHE: dict[str, Any] = {}


def _use_real_deck_net_enabled() -> bool:
    return os.environ.get("STS2_USE_REAL_DECK_NET", "0").strip().lower() in ("1", "true", "yes", "on")


def _real_deck_net_weight() -> float:
    return _env_float("STS2_REAL_DECK_NET_WEIGHT", 3.0)


def _resolve_real_deck_net_path() -> str:
    raw = os.environ.get("STS2_REAL_DECK_NET_PATH", "").strip()
    if raw:
        return raw
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "models", "real_deck_value_net.pt")


def _get_real_deck_net() -> tuple[dict[str, Any], Any] | None:
    """Lazy-load RealDeckValueNet bundle on CPU (1 thread) when STS2_USE_REAL_DECK_NET=1."""
    global _MACRO_NET_THREADS_SET
    if not _use_real_deck_net_enabled():
        return None
    path = _resolve_real_deck_net_path()
    if path in _REAL_DECK_NET_CACHE:
        return _REAL_DECK_NET_CACHE[path]
    if not os.path.isfile(path):
        _REAL_DECK_NET_CACHE[path] = None
        return None
    try:
        import torch
        from .train_real_deck_net import load_real_deck_net_checkpoint, score_decks_win_prob

        if not _MACRO_NET_THREADS_SET:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            _MACRO_NET_THREADS_SET = True
        bundle = load_real_deck_net_checkpoint(path, device="cpu")
        entry = (bundle, score_decks_win_prob)
    except Exception:
        entry = None
    _REAL_DECK_NET_CACHE[path] = entry
    return entry


def _format_real_deck_card_name(card: dict[str, Any]) -> str:
    return f"{card.get('name', '?')}{'+' if card.get('upgraded') else ''}"


def _extract_real_deck_state(state: dict[str, Any]) -> tuple[list[str], int, Any, float, float, int, int, int]:
    player = state.get("player") or {}
    deck_names = [_format_real_deck_card_name(c) for c in (player.get("deck") or []) if isinstance(c, dict)]
    ctx = state.get("context") or {}
    act = int(ctx.get("act") or state.get("act") or 1)
    boss = ctx.get("boss") or state.get("boss") or ""
    hp = float(player.get("hp") if player.get("hp") is not None else 50.0)
    max_hp = float(player.get("max_hp") if player.get("max_hp") is not None else 75.0)
    num_potions = len(player.get("potions") or [])
    raw_slots = state.get("orb_slots")
    if raw_slots is None:
        raw_slots = player.get("orb_slots")
    try:
        orb_slots = int(raw_slots) if raw_slots is not None else 3
    except (TypeError, ValueError):
        orb_slots = 3
    focus = 0
    for p in player.get("powers") or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or "").upper()
        pname = str(p.get("name") or "").upper()
        if pid in ("POWER.FOCUS", "FOCUS") or pname == "FOCUS":
            try:
                focus = int(p.get("amount", 0) or 0)
            except (TypeError, ValueError):
                focus = 0
            break
    return deck_names, act, boss, hp, max_hp, num_potions, orb_slots, focus


def _score_card_reward_with_real_deck_net(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
) -> list[float] | None:
    """Score `P(win | deck + card) - P(win | deck)` for card rewards via RealDeckValueNet."""
    weight = _real_deck_net_weight()
    if weight == 0.0 or not cards:
        return None
    loaded = _get_real_deck_net()
    if loaded is None:
        return None
    bundle, score_fn = loaded
    try:
        base_deck, act, boss, hp, max_hp, num_potions, orb_slots, focus = _extract_real_deck_state(state)
        cands = [base_deck] + [base_deck + [_format_real_deck_card_name(c)] for c in cards]
        probs = score_fn(
            bundle,
            cands,
            act=act,
            boss=boss,
            hp=hp,
            max_hp=max_hp,
            num_potions=num_potions,
            orb_slots=orb_slots,
            focus=focus,
        )
        p0 = float(probs[0])
        return [weight * (float(probs[i + 1]) - p0) for i in range(len(cards))]
    except Exception:
        return None


def _score_neow_combos_with_real_deck_net(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    combos: list[tuple[int, ...]],
) -> list[float] | None:
    """Batch-score `P(win | deck + combo) - P(win | deck)` for Neow 3-of-10 combos via RealDeckValueNet."""
    weight = _real_deck_net_weight()
    if weight == 0.0 or not combos:
        return None
    loaded = _get_real_deck_net()
    if loaded is None:
        return None
    bundle, score_fn = loaded
    try:
        base_deck, act, boss, hp, max_hp, num_potions, orb_slots, focus = _extract_real_deck_state(state)
        cand_names = [_format_real_deck_card_name(c) for c in cards]
        cands = [base_deck] + [base_deck + [cand_names[p] for p in combo] for combo in combos]
        probs = score_fn(
            bundle,
            cands,
            act=act,
            boss=boss,
            hp=hp,
            max_hp=max_hp,
            num_potions=num_potions,
            orb_slots=orb_slots,
            focus=focus,
        )
        p0 = float(probs[0])
        return [weight * (float(probs[i + 1]) - p0) for i in range(len(combos))]
    except Exception:
        return None

# Optional RealMacroValueScorer V2 (lazy-loaded on CPU ONLY when STS2_MACRO_VALUE_V2_MODEL is set & weight != 0)
_MACRO_V2_SCORER_CACHE: dict[str, Any] = {}
_MACRO_V2_SCORER_LOCK = threading.Lock()


def _macro_value_v2_weight() -> float:
    raw = os.environ.get("STS2_MACRO_VALUE_V2_WEIGHT", "0.0").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0

def _phase4_macro_enabled() -> bool:
    return os.environ.get("STS2_PHASE4_MACRO", "1").strip().lower() not in ("0", "false", "no", "off")

def _phase5_macro_enabled() -> bool:
    return os.environ.get("STS2_PHASE5_MACRO", "1").strip().lower() not in ("0", "false", "no", "off")


_PRE_R6_CKPT_RE = re.compile(r"(?:^|[^a-z0-9])r([1-5])(?:[a-z]?)(?:[^a-z0-9]|$)", re.IGNORECASE)


def _is_pre_r6_macro_v2_scorer(scorer: Any, ckpt_path: str | None = None) -> bool:
    """Detect pre-r6 `RealMacroValueScorer` checkpoints trained with `max_potions >= 3`."""
    path = ckpt_path or getattr(scorer, "_ckpt_path", None) or ""
    if path:
        base_name = os.path.basename(str(path))
        if _PRE_R6_CKPT_RE.search(base_name):
            return True
    # Fallback: check optional scalar std / scaler metadata for near-zero max_potions std
    for attr in ("scalar_std", "feature_std", "scaler"):
        obj = getattr(scorer, attr, None)
        if obj is None and isinstance(getattr(scorer, "metrics", None), dict):
            obj = scorer.metrics.get(attr)
        if obj is None:
            continue
        arr = getattr(obj, "scale_", None)
        if arr is None:
            arr = getattr(obj, "std", obj)
        try:
            if isinstance(arr, dict) and "max_potions" in arr:
                if abs(float(arr["max_potions"])) < 1e-4:
                    return True
            elif hasattr(arr, "__len__") and len(arr) > 12:
                if abs(float(arr[12])) < 1e-4:
                    return True
        except Exception:
            pass
    return False


def _clamp_states_min_max_potions(states_list: Any, min_max_potions: int) -> Any:
    """Clamp `max_potions` to at least `min_max_potions` for pre-r6 checkpoints."""
    if min_max_potions <= 1:
        return states_list
    out: list[Any] = []
    changed = False
    for st in states_list:
        if isinstance(st, dict):
            cur = st.get("max_potions")
            if cur is None:
                cur = st.get("potion_slots")
            try:
                cur_val = int(cur) if cur is not None else 3
            except Exception:
                cur_val = 3
            if cur_val < min_max_potions:
                st_copy = dict(st)
                st_copy["max_potions"] = min_max_potions
                if "potion_slots" in st_copy:
                    st_copy["potion_slots"] = min_max_potions
                out.append(st_copy)
                changed = True
                continue
        out.append(st)
    return out if changed else states_list


class _EnsembleMacroValueV2Scorer:
    """Averages predictions across multiple `RealMacroValueScorer` checkpoints."""

    def __init__(self, scorers: list[Any]) -> None:
        self.scorers = scorers

    def score_states(self, states_list: Any) -> Any:
        preds = [
            s.score_states(_clamp_states_min_max_potions(states_list, int(getattr(s, "_min_max_potions", 1) or 1)))
            for s in self.scorers
        ]
        if len(preds) == 1:
            return preds[0]
        acc = preds[0].copy()
        for p in preds[1:]:
            acc += p
        acc /= float(len(preds))
        return acc

    def score_states_full(self, states_list: Any) -> dict[str, Any]:
        outs = [
            s.score_states_full(
                _clamp_states_min_max_potions(states_list, int(getattr(s, "_min_max_potions", 1) or 1))
            )
            for s in self.scorers
        ]
        if len(outs) == 1:
            return outs[0]
        merged: dict[str, Any] = {}
        for k in outs[0]:
            acc = outs[0][k].copy()
            for o in outs[1:]:
                acc += o[k]
            acc /= float(len(outs))
            merged[k] = acc
        return merged

def _use_macro_value_v2_enabled() -> bool:
    return bool(os.environ.get("STS2_MACRO_VALUE_V2_MODEL", "").strip()) and _macro_value_v2_weight() != 0.0


def _get_macro_value_v2_scorer() -> Any | None:
    if not _use_macro_value_v2_enabled():
        return None
    raw_path = os.environ.get("STS2_MACRO_VALUE_V2_MODEL", "").strip()
    if not raw_path:
        return None
    with _MACRO_V2_SCORER_LOCK:
        if raw_path in _MACRO_V2_SCORER_CACHE:
            return _MACRO_V2_SCORER_CACHE[raw_path]
        paths = [p.strip() for p in raw_path.split(",") if p.strip()]
        if not paths or not all(os.path.isfile(p) for p in paths):
            _MACRO_V2_SCORER_CACHE[raw_path] = None
            return None
        try:
            try:
                from solver.train_real_macro_value_v2 import RealMacroValueScorer
            except ImportError:
                from .train_real_macro_value_v2 import RealMacroValueScorer
            try:
                from solver.train_counterfactual_macro_q import CounterfactualMacroQScorer
            except ImportError:
                try:
                    from .train_counterfactual_macro_q import CounterfactualMacroQScorer
                except Exception:
                    CounterfactualMacroQScorer = None  # type: ignore[assignment]
            import torch as _torch
            loaded_scorers: list[Any] = []
            for p in paths:
                _hdr = _torch.load(p, map_location="cpu", weights_only=False)
                _is_cf = isinstance(_hdr, dict) and (
                    "set_transformer" in str(_hdr.get("model_type", "")).lower()
                    or "counterfactual" in str(_hdr.get("model_type", "")).lower()
                    or ("d_model" in _hdr and "nhead" in _hdr)
                )
                del _hdr
                if _is_cf and CounterfactualMacroQScorer is not None:
                    s_one = CounterfactualMacroQScorer.load(p, device="cpu")
                    s_one._ckpt_path = p
                    s_one._min_max_potions = 1
                else:
                    s_one = RealMacroValueScorer.load(p, device="cpu")
                    s_one._ckpt_path = p
                    s_one._min_max_potions = 3 if _is_pre_r6_macro_v2_scorer(s_one, p) else 1
                loaded_scorers.append(s_one)
            if len(loaded_scorers) == 1:
                scorer: Any = loaded_scorers[0]
            else:
                scorer = _EnsembleMacroValueV2Scorer(loaded_scorers)
        except Exception:
            scorer = None
        _MACRO_V2_SCORER_CACHE[raw_path] = scorer
        return scorer


def _build_macro_v2_state(
    state: dict[str, Any],
    *,
    deck_override: list[Any] | None = None,
    hp_override: int | float | None = None,
    max_hp_override: int | float | None = None,
    gold_override: int | float | None = None,
    relics_override: list[Any] | None = None,
    potions_override: list[Any] | None = None,
    max_potions_override: int | None = None,
    orb_slots_override: int | None = None,
    decision_kind: str = "",
) -> dict[str, Any]:
    player = state.get("player") or {}
    ctx = state.get("context") or {}
    max_hp = max_hp_override if max_hp_override is not None else player.get("max_hp")
    hp_val = hp_override if hp_override is not None else player.get("hp", max_hp if max_hp is not None else 75)
    orb_slots = orb_slots_override if orb_slots_override is not None else state.get("orb_slots")
    if orb_slots is None:
        orb_slots = player.get("orb_slots", 3)
    max_pots = (
        max_potions_override
        if max_potions_override is not None
        else (player.get("max_potions") or player.get("potion_slots") or 3)
    )
    return {
        "deck": list(deck_override) if deck_override is not None else list(player.get("deck") or []),
        "relics": list(relics_override) if relics_override is not None else list(player.get("relics") or []),
        "potions": list(potions_override) if potions_override is not None else list(player.get("potions") or []),
        "hp": hp_val,
        "max_hp": max_hp if max_hp is not None else 75,
        "gold": gold_override if gold_override is not None else player.get("gold", 0),
        "orb_slots": orb_slots if orb_slots is not None else 3,
        "max_potions": max_pots,
        "act": int(ctx.get("act") or state.get("act") or 1),
        "floor": int(ctx.get("floor") or state.get("floor") or 1),
        "boss": ctx.get("boss") if ctx.get("boss") is not None else state.get("boss"),
        "decision_kind": decision_kind,
    }


def _deck_with_card_upgraded(deck: list[Any], card: dict[str, Any]) -> list[Any]:
    target_id = _normalize_id(card)
    target_name = str(card.get("name") or "").strip().lower()
    out = list(deck)
    for i, item in enumerate(out):
        if not isinstance(item, dict) or item.get("upgraded"):
            continue
        if (target_id and _normalize_id(item) == target_id) or (
            target_name and str(item.get("name") or "").strip().lower() == target_name
        ):
            upgraded_copy = dict(item)
            upgraded_copy["upgraded"] = True
            out[i] = upgraded_copy
            return out
    return out


def _deck_with_card_removed(deck: list[Any], card: dict[str, Any]) -> list[Any]:
    target_id = _normalize_id(card)
    target_name = str(card.get("name") or "").strip().lower()
    target_upg = bool(card.get("upgraded"))
    for i, item in enumerate(deck):
        if not isinstance(item, dict):
            continue
        if bool(item.get("upgraded")) != target_upg:
            continue
        if (target_id and _normalize_id(item) == target_id) or (
            target_name and str(item.get("name") or "").strip().lower() == target_name
        ):
            return deck[:i] + deck[i + 1 :]
    return list(deck)


def _eval_macro_v2_probs(scorer: Any, cands: list[dict[str, Any]]) -> tuple[list[float], float]:
    """Evaluate candidate macro states with act-aware multi-head survival+win blending.

    Returns `(values, act_mult)` where in Act 1-2 we blend `beat_boss_prob` + `reached_act3_prob`
    + `win_prob` so the model doesn't greed-suicide into Act 2 Elites, and in Act 3 we use pure
    `win_prob` (Act 3 Boss win probability).
    """
    act = int(cands[0].get("act", 1) or 1) if cands else 1
    act_aware = os.environ.get("STS2_MACRO_V2_ACT_AWARE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if act <= 1:
        mult = float(os.environ.get("STS2_MACRO_V2_ACT1_MULT", "0.35") or "0.35")
    elif act == 2:
        mult = float(os.environ.get("STS2_MACRO_V2_ACT2_MULT", "0.55") or "0.55")
    else:
        mult = float(os.environ.get("STS2_MACRO_V2_ACT3_MULT", "1.0") or "1.0")
    eval_cands = cands
    if not isinstance(scorer, _EnsembleMacroValueV2Scorer):
        min_mp = getattr(scorer, "_min_max_potions", None)
        if min_mp is None:
            min_mp = 3 if _is_pre_r6_macro_v2_scorer(scorer) else 1
        if int(min_mp) > 1:
            eval_cands = _clamp_states_min_max_potions(cands, int(min_mp))
    if act_aware and hasattr(scorer, "score_states_full"):
        out = scorer.score_states_full(eval_cands)
        w_p = out["win_prob"]
        b_p = out["beat_boss_prob"]
        a3_p = out["reached_act3_prob"]
        if act <= 1:
            vals = 0.25 * w_p + 0.45 * b_p + 0.30 * a3_p
        elif act == 2:
            vals = 0.35 * w_p + 0.45 * b_p + 0.20 * a3_p
        else:
            vals = w_p
        return ([float(x) for x in vals], mult)
    probs = scorer.score_states(eval_cands)
    return ([float(x) for x in probs], mult)

def _score_card_reward_with_macro_value_v2(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
) -> list[float] | None:
    """Batch-score `w * (P(win | deck + card) - P(win | deck))` via RealMacroValueScorer."""
    w = _macro_value_v2_weight()
    if w == 0.0 or not cards:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        base_deck = list((state.get("player") or {}).get("deck") or [])
        cands = [_build_macro_v2_state(state, deck_override=base_deck, decision_kind="card_reward")]
        for c in cards:
            cands.append(_build_macro_v2_state(state, deck_override=base_deck + [c], decision_kind="card_reward"))
        probs, act_mult = _eval_macro_v2_probs(scorer, cands)
        p_skip = probs[0]
        ew = w * act_mult
        return [ew * (probs[i + 1] - p_skip) for i in range(len(cards))]
    except Exception:
        return None


def _score_rest_site_with_macro_value_v2(
    state: dict[str, Any],
    hp_after_heal: int,
    smith_card: dict[str, Any],
) -> tuple[float, float] | None:
    """Batch-score `[heal_state, smith_state]` via RealMacroValueScorer."""
    w = _macro_value_v2_weight()
    if w == 0.0:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        base_deck = list((state.get("player") or {}).get("deck") or [])
        heal_st = _build_macro_v2_state(state, deck_override=base_deck, hp_override=hp_after_heal, decision_kind="rest_site")
        smith_st = _build_macro_v2_state(
            state,
            deck_override=_deck_with_card_upgraded(base_deck, smith_card),
            decision_kind="rest_site",
        )
        probs, act_mult = _eval_macro_v2_probs(scorer, [heal_st, smith_st])
        ew = w * act_mult
        return (ew * probs[0], ew * probs[1])
    except Exception:
        return None


def _score_neow_combos_with_macro_value_v2(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    combos: list[tuple[int, ...]],
) -> list[float] | None:
    """Batch-score Neow 3-of-10 candidate triples in ONE call via RealMacroValueScorer."""
    w = _macro_value_v2_weight()
    if w == 0.0 or not combos:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        base_deck = list((state.get("player") or {}).get("deck") or [])
        cands = [
            _build_macro_v2_state(
                state,
                deck_override=base_deck + [cards[p] for p in combo],
                decision_kind="card_select",
            )
            for combo in combos
        ]
        probs, act_mult = _eval_macro_v2_probs(scorer, cands)
        ew = w * act_mult
        return [ew * probs[i] for i in range(len(combos))]
    except Exception:
        return None


def _score_upgrade_candidates_with_macro_value_v2(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    top_pos: list[int],
) -> list[float] | None:
    """Batch-score top-6 upgrade candidates in ONE call via RealMacroValueScorer."""
    w = _macro_value_v2_weight()
    if w == 0.0 or not top_pos:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        base_deck = list((state.get("player") or {}).get("deck") or [])
        cands = [
            _build_macro_v2_state(
                state,
                deck_override=_deck_with_card_upgraded(base_deck, cards[pos]),
                decision_kind="card_select",
            )
            for pos in top_pos
        ]
        probs, act_mult = _eval_macro_v2_probs(scorer, cands)
        ew = w * act_mult
        return [ew * probs[i] for i in range(len(top_pos))]
    except Exception:
        return None


def _score_remove_candidates_with_macro_value_v2(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    top_pos: list[int],
    include_skip: bool,
) -> list[float] | None:
    """Batch-score top-6 removal candidates (+ optional skip) in ONE call via RealMacroValueScorer."""
    w = _macro_value_v2_weight()
    if w == 0.0 or not top_pos:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        base_deck = list((state.get("player") or {}).get("deck") or [])
        cands = [
            _build_macro_v2_state(
                state,
                deck_override=_deck_with_card_removed(base_deck, cards[pos]),
                decision_kind="card_select",
            )
            for pos in top_pos
        ]
        if include_skip:
            cands.append(_build_macro_v2_state(state, deck_override=base_deck, decision_kind="card_select"))
        probs, act_mult = _eval_macro_v2_probs(scorer, cands)
        ew = w * act_mult
        return [ew * probs[i] for i in range(len(cands))]
    except Exception:
        return None


def _macro_v2_event_mult() -> float:
    raw = os.environ.get("STS2_MACRO_V2_EVENT_MULT", "1.0").strip()
    if not raw:
        return 1.0
    try:
        return float(raw)
    except ValueError:
        return 1.0


def _macro_v2_shop_weight() -> float:
    if not _use_macro_value_v2_enabled():
        return 0.0
    raw = os.environ.get("STS2_MACRO_V2_SHOP_W", "").strip()
    if not raw:
        return 18.0
    try:
        return float(raw)
    except ValueError:
        return 18.0


_BLITZ_V2_CURSES_4: tuple[tuple[dict[str, Any], float], ...] = (
    ({"name": "Injury", "type": "Curse"}, 0.30),
    ({"name": "Writhe", "type": "Curse"}, 0.30),
    ({"name": "Decay", "type": "Curse"}, 0.30),
    ({"name": "Normality", "type": "Curse"}, 0.10),
)
_BLITZ_V2_CURSES_6: tuple[tuple[dict[str, Any], float], ...] = (
    ({"name": "Injury", "type": "Curse"}, 0.18),
    ({"name": "Writhe", "type": "Curse"}, 0.18),
    ({"name": "Decay", "type": "Curse"}, 0.18),
    ({"name": "Injury", "type": "Curse"}, 0.18),
    ({"name": "Writhe", "type": "Curse"}, 0.18),
    ({"name": "Normality", "type": "Curse"}, 0.10),
)
_BLITZ_V2_REP_RELICS: tuple[str, ...] = (
    "Lantern",
    "Anchor",
    "Bag of Preparation",
    "Data Disk",
    "Orichalcum",
    "Oddly Smooth Stone",
)
_BLITZ_V2_DEFECT_RARES: tuple[str, ...] = (
    "Echo Form",
    "Biased Cognition",
    "Buffer",
    "Electrodynamics",
    "Multi-Cast",
    "Core Surge",
)
_BLITZ_V2_DEFECT_STRONG: tuple[str, ...] = (
    "Defragment",
    "Capacitor",
    "Glacier",
    "Coolheaded",
    "Voltaic",
    "Flak Cannon",
)
_BLITZ_V2_ENCHANTS: tuple[str, ...] = ("Sharp", "Nimble", "Swift")
_BLITZ_V2_TRANSFORM_CARDS: tuple[str, ...] = (
    "Leap",
    "Compile Driver",
    "Boost Away",
    "FTL",
    "Beam Cell",
    "Sweeping Beam",
    "Ball Lightning",
)

_EVT_HEAL_PCT_RE = re.compile(r"heal\s+(\d+)\s*%")
_EVT_HEAL_FLAT_RE = re.compile(r"heal\s+(\d+)\s*(?:hp)?\b")
_EVT_LOSE_HP_RE = re.compile(r"(?:lose|take)\s+(\d+)\s+(?:hp|damage)")
_EVT_GAIN_MAX_HP_RE = re.compile(r"(?:gain|increase|\+)\s*(\d+)\s*max\s*hp")
_EVT_LOSE_MAX_HP_RE = re.compile(r"lose\s+(\d+)\s*max\s*hp")
_EVT_GAIN_GOLD_RE = re.compile(r"(?:gain|obtain|\+)\s*(\d+)\s*gold")
_EVT_LOSE_GOLD_RE = re.compile(r"(?:lose|pay|spend)\s*(\d+)\s*gold")


def _rank_deck_v2_candidates(
    base_deck: list[Any],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[list[int], list[int], list[int]]:
    """Return `(upgrade_indices, removal_indices, enchant_indices)` sorted best-first."""
    deck_stats = _analyze_deck(base_deck, info_fn)
    upgrade_ranked: list[tuple[float, int]] = []
    removal_ranked: list[tuple[float, int]] = []
    enchant_ranked: list[tuple[float, int]] = []
    for i_c, c in enumerate(base_deck):
        if not isinstance(c, dict):
            continue
        cinfo = _safe_card_info(c, info_fn)
        if (not c.get("upgraded")) and (
            c.get("after_upgrade") is not None
            or ("after_upgrade" not in c and not _is_curse_or_status(c))
        ):
            upgrade_ranked.append((_score_upgrade_candidate(c, cinfo, deck_stats), i_c))
        cid = _normalize_id(c)
        if cid not in {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE"}:
            removal_ranked.append((_score_removal_candidate(c, cinfo, deck_stats), i_c))
        if not c.get("enchantment") and not _is_curse_or_status(c):
            prio = float(cinfo.get("upgrade_priority") or 0.0)
            if _is_strike(c) or _is_defend(c):
                prio -= 5.0
            enchant_ranked.append((prio, i_c))
    upgrade_ranked.sort(key=lambda x: x[0], reverse=True)
    removal_ranked.sort(key=lambda x: x[0], reverse=True)
    enchant_ranked.sort(key=lambda x: x[0], reverse=True)
    return (
        [idx for _, idx in upgrade_ranked],
        [idx for _, idx in removal_ranked],
        [idx for _, idx in enchant_ranked],
    )


def _deck_upgrade_indices(deck: list[Any], indices: list[int], count: int) -> list[Any]:
    out = list(deck)
    done = 0
    for idx in indices:
        if 0 <= idx < len(out) and isinstance(out[idx], dict) and not out[idx].get("upgraded"):
            c_copy = dict(out[idx])
            c_copy["upgraded"] = True
            out[idx] = c_copy
            done += 1
            if done >= count:
                break
    return out


def _deck_remove_indices(deck: list[Any], indices: list[int], count: int) -> list[Any]:
    to_drop = set(indices[:count])
    if not to_drop:
        return list(deck)
    return [c for i, c in enumerate(deck) if i not in to_drop]


_PURE_CARD_BOON_BAD_WORDS: tuple[str, ...] = (
    "curse",
    "injury",
    "writhe",
    "decay",
    "normality",
    "wound",
    "dazed",
    "burn",
    "slimed",
    "soot",
    "folly",
    "regret",
    "doubt",
    "shame",
    "clumsy",
    "parasite",
    "pain",
)


def _extract_event_option_card_boon_pure(
    option: dict[str, Any],
    key: str,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[str | None, bool]:
    """Pure-Python Ancient/Event card-boon detector using `knowledge.py` (zero `rust_sim`).

    Returns `(card_name, upgraded)` when `option` grants a direct non-curse/non-status card boon
    (e.g. Biased Cognition, Quadcast) and `(None, False)` when it is a relic or non-card option.
    """
    try:
        from solver.knowledge import ANCIENT_RELIC_SCORES, CARD_INFO, _NAME_TO_ID
    except ImportError:
        from .knowledge import ANCIENT_RELIC_SCORES, CARD_INFO, _NAME_TO_ID

    text_key_up = str(option.get("text_key") or "").strip().upper()
    if text_key_up.startswith("RELIC."):
        return (None, False)

    norm_key = str(key or "").strip().upper()
    if norm_key.startswith("RELIC."):
        return (None, False)
    if (
        norm_key in ANCIENT_RELIC_SCORES
        or norm_key in _RUST_SIMULATED_ANCIENT_RELICS
        or norm_key in _ANCIENT_TRANSFORM_RELICS
    ):
        return (None, False)

    raw_title = str(option.get("title") or "").strip()
    if " / " in raw_title:
        raw_title = raw_title.split(" / ", 1)[0].strip()
    desc = str(option.get("description") or "").strip()
    desc_low = desc.lower()
    upgraded = raw_title.endswith("+") or ("upgraded" in desc_low and "unupgraded" not in desc_low)

    def _match_known_card(raw_name: str) -> str | None:
        raw_s = str(raw_name or "").strip()
        if not raw_s:
            return None
        explicit_card = raw_s.upper().startswith("CARD.")
        nm = raw_s[5:].strip() if explicit_card else raw_s
        nm = nm.rstrip("+").strip()
        if not nm:
            return None
        nm_low = re.sub(r"\s+", " ", nm.lower()).strip()
        if any(bad in nm_low for bad in _PURE_CARD_BOON_BAD_WORDS):
            return None
        cid_cand = re.sub(r"[^a-z0-9]+", "_", nm_low.replace("'", "").replace("\u2019", "")).strip("_").upper()
        cid: str | None = None
        if cid_cand in CARD_INFO:
            cid = cid_cand
        elif nm_low in _NAME_TO_ID:
            cid = _NAME_TO_ID[nm_low]
        elif nm_low.replace("-", " ") in _NAME_TO_ID:
            cid = _NAME_TO_ID[nm_low.replace("-", " ")]
        elif explicit_card and cid_cand:
            cid = cid_cand
        if not cid:
            return None
        entry = CARD_INFO.get(cid)
        if entry is not None and entry.get("role") in ("curse", "status"):
            return None
        if info_fn is not None and entry is not None:
            try:
                if info_fn({"id": cid, "name": nm}).get("role") in ("curse", "status"):
                    return None
            except Exception:
                pass
        return cid

    opt_card = option.get("card")
    if isinstance(opt_card, dict):
        c_upg = bool(opt_card.get("upgraded")) or upgraded
        for fld in ("id", "name"):
            val = str(opt_card.get(fld) or "")
            cid = _match_known_card(val)
            if cid is not None:
                cname = str(opt_card.get("name") or "").strip().rstrip("+").strip() or cid.replace("_", " ").title()
                return (cname, c_upg)
    elif isinstance(opt_card, str) and opt_card.strip():
        c_upg = opt_card.strip().endswith("+") or upgraded
        cid = _match_known_card(opt_card)
        if cid is not None:
            return (opt_card.strip().rstrip("+").strip() or cid.replace("_", " ").title(), c_upg)

    if norm_key:
        cid = _match_known_card(norm_key)
        if cid is not None:
            cname = raw_title.rstrip("+").strip() or cid.replace("_", " ").title()
            return (cname, upgraded)
    if raw_title:
        cid = _match_known_card(raw_title)
        if cid is not None:
            return (raw_title.rstrip("+").strip() or cid.replace("_", " ").title(), upgraded)
    if desc:
        for m in _EVT_CARD_BOON_DESC_RE.finditer(desc):
            cand_nm = m.group(1).strip()
            cid = _match_known_card(cand_nm)
            if cid is not None:
                return (cand_nm.rstrip("+").strip() or cid.replace("_", " ").title(), bool(m.group(2)) or upgraded)
    return (None, False)

def _score_event_options_with_macro_value_v2(
    state: dict[str, Any],
    unlocked: list[dict[str, Any]],
    event_name: str,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Batch-score all unlocked Ancient/Event options in ONE `RealMacroValueScorer` call."""
    w = _macro_value_v2_weight()
    if w == 0.0 or len(unlocked) < 2:
        return None
    w_event = w * _macro_v2_event_mult()
    if w_event == 0.0:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        player = state.get("player") or {}
        base_deck = list(player.get("deck") or [])
        base_relics = list(player.get("relics") or [])
        base_potions = list(player.get("potions") or [])
        base_max_hp = max(1, int(player.get("max_hp") or 75))
        base_hp = int(player.get("hp") if player.get("hp") is not None else base_max_hp)
        base_gold = int(player.get("gold") or 0)
        base_max_potions = max(1, int(player.get("max_potions") or player.get("potion_slots") or 3))
        upg_idx, rem_idx, _ = _rank_deck_v2_candidates(base_deck, info_fn)

        event_low = event_name.lower()
        is_named_ancient = any(anc in event_low for anc in _ANCIENT_EVENT_NAMES)
        owned_relic_keys = {
            re.sub(r"[^a-z0-9]+", "_", str(r.get("name") or r.get("id") or "").lower()).strip("_")
            if isinstance(r, dict)
            else re.sub(r"[^a-z0-9]+", "_", str(r or "").lower()).strip("_")
            for r in base_relics
        }

        cands: list[dict[str, Any]] = []
        for opt in unlocked:
            cand_deck = list(base_deck)
            cand_relics = list(base_relics)
            cand_potions = list(base_potions)
            cand_hp = base_hp
            cand_max_hp = base_max_hp
            cand_gold = base_gold
            cand_max_potions = base_max_potions

            key = _extract_event_option_relic_key(opt)
            title_low = str(opt.get("title") or "").lower()
            desc_low = str(opt.get("description") or "").lower()
            text_low = f"{title_low} {desc_low}"

            rel = opt.get("relic")
            opt_card = opt.get("card")
            if isinstance(rel, dict):
                cand_relics.append(rel)
            elif isinstance(rel, str) and rel.strip():
                cand_relics.append({"name": rel.strip()})
            elif isinstance(opt_card, dict):
                cand_deck.append(opt_card)
            elif isinstance(opt_card, str) and opt_card.strip():
                cand_deck.append({"name": opt_card.strip()})
            elif is_named_ancient and key and key not in ("LEAVE", "SKIP", "PROCEED", "CONTINUE", "IGNORE"):
                # Distinguish direct card boons (e.g. Biased Cognition, Quadcast) from relics (pure Python)
                boon_name, boon_upg = _extract_event_option_card_boon_pure(opt, key, info_fn)
                if boon_name is not None:
                    cand_deck.append({"name": boon_name, "upgraded": boon_upg})
                else:
                    cand_relics.append({"name": key})
            # Apply known Ancient relic side effects
            if key == "TOUCH_OF_OROBAS":
                replaced = False
                new_rels = []
                for r in cand_relics:
                    r_str = str(r.get("name") or r.get("id") or "").lower() if isinstance(r, dict) else str(r).lower()
                    if (not replaced) and ("cracked" in r_str and "core" in r_str):
                        new_rels.append({"name": "Infused Core"})
                        replaced = True
                    else:
                        new_rels.append(r)
                cand_relics = new_rels
            elif key == "LOOMING_FRUIT":
                cand_max_hp += 31
                cand_hp = min(cand_max_hp, cand_hp + 31)
            elif key == "SERE_TALON":
                cand_max_hp = max(1, cand_max_hp - 9)
                cand_hp = min(cand_hp, cand_max_hp)
            elif key == "EMPTY_CAGE":
                cand_deck = _deck_remove_indices(cand_deck, rem_idx, 2)
            elif key in ("YUMMY_COOKIE", "SAND_CASTLE"):
                cand_deck = _deck_upgrade_indices(cand_deck, upg_idx, 2)
            elif key == "ALCHEMICAL_COFFER":
                for pot_name in ("Focus Potion", "Block Potion"):
                    if len(cand_potions) < cand_max_potions:
                        cand_potions.append({"name": pot_name})
            elif key == "BLOOD_SOAKED_ROSE":
                cand_deck.append({"name": "Injury", "type": "Curse"})
            elif key == "CALLING_BELL":
                added_r = 0
                for rname in _BLITZ_V2_REP_RELICS:
                    rkey = re.sub(r"[^a-z0-9]+", "_", rname.lower()).strip("_")
                    if rkey not in owned_relic_keys:
                        cand_relics.append({"name": rname})
                        added_r += 1
                        if added_r >= 2:
                            break
                cand_deck.append({"name": "Curse of the Bell", "type": "Curse"})
            elif key == "PANDORAS_BOX":
                t_i = 0
                for di, c in enumerate(cand_deck):
                    if isinstance(c, dict) and (_is_strike(c) or _is_defend(c)):
                        cand_deck[di] = {"name": _BLITZ_V2_TRANSFORM_CARDS[t_i % len(_BLITZ_V2_TRANSFORM_CARDS)]}
                        t_i += 1
            elif key == "ASTROLABE":
                t_i = 0
                for di, c in enumerate(cand_deck):
                    if isinstance(c, dict) and (_is_strike(c) or _is_defend(c)):
                        cand_deck[di] = {
                            "name": _BLITZ_V2_TRANSFORM_CARDS[t_i % len(_BLITZ_V2_TRANSFORM_CARDS)],
                            "upgraded": True,
                        }
                        t_i += 1
                        if t_i >= 3:
                            break
            else:
                # Generic event-effect parsing from option description/title
                if "full hp" in text_low or "heal to full" in text_low:
                    cand_hp = cand_max_hp
                else:
                    m_pct = _EVT_HEAL_PCT_RE.search(text_low)
                    if m_pct:
                        cand_hp = min(cand_max_hp, cand_hp + int(cand_max_hp * int(m_pct.group(1)) / 100.0))
                    else:
                        m_heal = _EVT_HEAL_FLAT_RE.search(text_low)
                        if m_heal:
                            cand_hp = min(cand_max_hp, cand_hp + int(m_heal.group(1)))
                m_lhp = _EVT_LOSE_HP_RE.search(text_low)
                if m_lhp:
                    cand_hp = max(1, cand_hp - int(m_lhp.group(1)))
                m_gmhp = _EVT_GAIN_MAX_HP_RE.search(text_low)
                if m_gmhp:
                    delta_m = int(m_gmhp.group(1))
                    cand_max_hp += delta_m
                    cand_hp = min(cand_max_hp, cand_hp + delta_m)
                m_lmhp = _EVT_LOSE_MAX_HP_RE.search(text_low)
                if m_lmhp:
                    cand_max_hp = max(1, cand_max_hp - int(m_lmhp.group(1)))
                    cand_hp = min(cand_hp, cand_max_hp)
                m_gg = _EVT_GAIN_GOLD_RE.search(text_low)
                if m_gg:
                    cand_gold += int(m_gg.group(1))
                m_lg = _EVT_LOSE_GOLD_RE.search(text_low)
                if m_lg:
                    cand_gold = max(0, cand_gold - int(m_lg.group(1)))
                if "curse" in text_low and "remove" not in text_low:
                    cand_deck.append({"name": "Injury", "type": "Curse"})
                if "upgrade" in text_low:
                    n_u = 2 if ("2 card" in text_low or "two card" in text_low) else 1
                    cand_deck = _deck_upgrade_indices(cand_deck, upg_idx, n_u)
                if "remove" in text_low:
                    n_r = 2 if ("2 card" in text_low or "two card" in text_low) else 1
                    cand_deck = _deck_remove_indices(cand_deck, rem_idx, n_r)
                elif "transform" in text_low:
                    for idx_r in rem_idx:
                        if 0 <= idx_r < len(cand_deck) and isinstance(cand_deck[idx_r], dict) and not _is_curse_or_status(cand_deck[idx_r]):
                            cand_deck[idx_r] = {"name": "Beam Cell"}
                            break

            cands.append(
                _build_macro_v2_state(
                    state,
                    deck_override=cand_deck,
                    hp_override=cand_hp,
                    max_hp_override=cand_max_hp,
                    gold_override=cand_gold,
                    relics_override=cand_relics,
                    potions_override=cand_potions,
                    max_potions_override=cand_max_potions,
                    decision_kind="event_choice",
                )
            )

        probs, act_mult = _eval_macro_v2_probs(scorer, cands)
        if len(probs) != len(unlocked):
            return None
        mean_p = sum(probs) / float(len(probs))
        ew = w_event * act_mult
        return [ew * (probs[i] - mean_p) for i in range(len(unlocked))]
    except Exception:
        return None


def _score_blitz_shop_with_macro_value_v2(
    state: dict[str, Any],
    eligible: list[dict[str, Any]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Batch-score all eligible Blitz Shop entries in ONE `RealMacroValueScorer` call."""
    shop_v2_w = _macro_v2_shop_weight()
    if shop_v2_w == 0.0 or not eligible:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        player = state.get("player") or {}
        base_deck = list(player.get("deck") or [])
        base_relics = list(player.get("relics") or [])
        base_potions = list(player.get("potions") or [])
        base_max_hp = max(1, int(player.get("max_hp") or 75))
        base_hp = int(player.get("hp") if player.get("hp") is not None else base_max_hp)
        base_gold = int(player.get("gold") or 0)
        base_max_potions = max(1, int(player.get("max_potions") or player.get("potion_slots") or 3))
        upg_idx, rem_idx, ench_idx = _rank_deck_v2_candidates(base_deck, info_fn)

        owned_relic_keys = {
            re.sub(r"[^a-z0-9]+", "_", str(r.get("name") or r.get("id") or "").lower()).strip("_")
            if isinstance(r, dict)
            else re.sub(r"[^a-z0-9]+", "_", str(r or "").lower()).strip("_")
            for r in base_relics
        }
        rep_relics = [
            r for r in _BLITZ_V2_REP_RELICS
            if re.sub(r"[^a-z0-9]+", "_", r.lower()).strip("_") not in owned_relic_keys
        ]
        if len(rep_relics) < 6:
            rep_relics = list(_BLITZ_V2_REP_RELICS)
        else:
            rep_relics = rep_relics[:6]

        base_st = _build_macro_v2_state(
            state,
            deck_override=base_deck,
            hp_override=base_hp,
            max_hp_override=base_max_hp,
            gold_override=base_gold,
            relics_override=base_relics,
            potions_override=base_potions,
            max_potions_override=base_max_potions,
            decision_kind="shop",
        )
        all_states: list[dict[str, Any]] = [base_st]
        # Each entry records (start_idx, weights, extra_p_bonus)
        entry_slices: list[tuple[int, list[float], float]] = []

        def _add_state(
            *,
            deck: list[Any] | None = None,
            hp: int | None = None,
            max_hp: int | None = None,
            gold: int | None = None,
            relics: list[Any] | None = None,
            potions: list[Any] | None = None,
            max_potions: int | None = None,
        ) -> None:
            all_states.append(
                _build_macro_v2_state(
                    state,
                    deck_override=deck if deck is not None else base_deck,
                    hp_override=hp if hp is not None else base_hp,
                    max_hp_override=max_hp if max_hp is not None else base_max_hp,
                    gold_override=gold if gold is not None else base_gold,
                    relics_override=relics if relics is not None else base_relics,
                    potions_override=potions if potions is not None else base_potions,
                    max_potions_override=max_potions if max_potions is not None else base_max_potions,
                    decision_kind="shop",
                )
            )

        for entry in eligible:
            etype = str(entry.get("type") or "")
            is_cursed = bool(entry.get("is_cursed", False))
            cost = int(entry.get("cost") or 0)
            cand_gold = max(0, base_gold - cost)
            start_idx = len(all_states)
            weights: list[float] = []
            extra_p = 0.0

            if etype == "CardRemoval":
                _add_state(deck=_deck_remove_indices(base_deck, rem_idx, 1), gold=cand_gold)
                weights = [1.0]
            elif etype == "CardUpgrade":
                _add_state(deck=_deck_upgrade_indices(base_deck, upg_idx, 1), gold=cand_gold)
                weights = [1.0]
            elif etype == "RandomUpgrades":
                _add_state(deck=_deck_upgrade_indices(base_deck, upg_idx, 2), gold=cand_gold)
                weights = [1.0]
            elif etype == "FullHealAndMaxHp":
                new_max_hp = base_max_hp + 10
                for curse_card, cw in _BLITZ_V2_CURSES_4:
                    _add_state(
                        deck=base_deck + [curse_card],
                        hp=new_max_hp,
                        max_hp=new_max_hp,
                        gold=cand_gold,
                    )
                    weights.append(cw)
            elif etype == "Potions":
                real_pots = _real_potions_list(base_potions)
                new_max_potions = min(5, base_max_potions + 1)
                new_pots = list(real_pots)
                # Blitz Shop Potions grants +1 potion slot AND procures 2 potions
                # (don't cap to +1 potion when going 2/2 -> 3/3!).
                pot_cap = min(5, max(new_max_potions, len(real_pots) + 2))
                for pname in ("Focus Potion", "Block Potion"):
                    if len(new_pots) < pot_cap:
                        new_pots.append({"name": pname})
                _add_state(potions=new_pots, max_potions=new_max_potions, gold=cand_gold)
                weights = [1.0]
            elif etype == "Glam":
                glam_deck = list(base_deck)
                if ench_idx:
                    c_copy = dict(glam_deck[ench_idx[0]])
                    c_copy["enchantment"] = "Glam"
                    glam_deck[ench_idx[0]] = c_copy
                for curse_card, cw in _BLITZ_V2_CURSES_4:
                    _add_state(deck=glam_deck + [curse_card], gold=cand_gold)
                    weights.append(cw)
            elif etype == "CardEnchant":
                w_e = 1.0 / float(len(_BLITZ_V2_ENCHANTS))
                for ename in _BLITZ_V2_ENCHANTS:
                    e_deck = list(base_deck)
                    if ench_idx:
                        c_copy = dict(e_deck[ench_idx[0]])
                        c_copy["enchantment"] = ename
                        e_deck[ench_idx[0]] = c_copy
                    _add_state(deck=e_deck, gold=cand_gold)
                    weights.append(w_e)
            elif etype == "Relic":
                if isinstance(entry.get("relic"), dict):
                    _add_state(relics=base_relics + [entry["relic"]], gold=cand_gold)
                    weights = [1.0]
                else:
                    w_r = 1.0 / float(len(rep_relics))
                    for rname in rep_relics:
                        _add_state(relics=base_relics + [{"name": rname}], gold=cand_gold)
                        weights.append(w_r)
            elif etype == "TwoRelics":
                cursed_pair = bool(entry.get("is_cursed", True))
                n_r = len(rep_relics)
                for k in range(6):
                    r1 = rep_relics[k % n_r]
                    r2 = rep_relics[(k + 1) % n_r]
                    if cursed_pair:
                        curse_card, cw = _BLITZ_V2_CURSES_6[k]
                        _add_state(
                            deck=base_deck + [curse_card],
                            relics=base_relics + [{"name": r1}, {"name": r2}],
                            gold=cand_gold,
                        )
                        weights.append(cw)
                    else:
                        _add_state(
                            relics=base_relics + [{"name": r1}, {"name": r2}],
                            gold=cand_gold,
                        )
                        weights.append(1.0 / 6.0)
            elif etype in ("RareCardReward", "UpgradedRareCard", "UpgradedRareCardReward", "CardRewardOfEachRarity"):
                is_upg = etype in ("UpgradedRareCard", "UpgradedRareCardReward")
                cursed_rare = is_cursed or (etype in ("UpgradedRareCardReward", "CardRewardOfEachRarity") and entry.get("is_cursed", True))
                for k, cname in enumerate(_BLITZ_V2_DEFECT_RARES):
                    card_obj: dict[str, Any] = {"name": cname}
                    if is_upg:
                        card_obj["upgraded"] = True
                    if cursed_rare:
                        curse_card, cw = _BLITZ_V2_CURSES_6[k]
                        _add_state(deck=base_deck + [card_obj, curse_card], gold=cand_gold)
                        weights.append(cw)
                    else:
                        _add_state(deck=base_deck + [card_obj], gold=cand_gold)
                        weights.append(1.0 / 6.0)
            elif etype in ("UpgradedCardReward", "CardRewards", "EnchantedCardReward", "CardPacks"):
                is_upg = etype == "UpgradedCardReward"
                is_ench = etype == "EnchantedCardReward"
                for k, cname in enumerate(_BLITZ_V2_DEFECT_STRONG):
                    card_obj = {"name": cname}
                    if is_upg:
                        card_obj["upgraded"] = True
                    if is_ench:
                        card_obj["enchantment"] = _BLITZ_V2_ENCHANTS[k % len(_BLITZ_V2_ENCHANTS)]
                    if is_cursed:
                        curse_card, cw = _BLITZ_V2_CURSES_6[k]
                        _add_state(deck=base_deck + [card_obj, curse_card], gold=cand_gold)
                        weights.append(cw)
                    else:
                        _add_state(deck=base_deck + [card_obj], gold=cand_gold)
                        weights.append(1.0 / 6.0)
            elif etype == "CardTransform":
                target_idx = next(
                    (i_r for i_r in rem_idx if 0 <= i_r < len(base_deck) and not _is_curse_or_status(base_deck[i_r])),
                    None,
                )
                w_t = 1.0 / float(len(_BLITZ_V2_TRANSFORM_CARDS))
                for cname in _BLITZ_V2_TRANSFORM_CARDS:
                    t_deck = list(base_deck)
                    if target_idx is not None:
                        t_deck[target_idx] = {"name": cname}
                    _add_state(deck=t_deck, gold=cand_gold)
                    weights.append(w_t)
            elif etype == "TwoMoreChoices":
                extra_p = 0.04
                for curse_card, cw in _BLITZ_V2_CURSES_4:
                    _add_state(deck=base_deck + [curse_card], gold=cand_gold)
                    weights.append(cw)
            else:
                cand_deck = list(base_deck)
                if isinstance(entry.get("card"), dict):
                    cand_deck.append(entry["card"])
                if is_cursed:
                    for curse_card, cw in _BLITZ_V2_CURSES_4:
                        _add_state(deck=cand_deck + [curse_card], gold=cand_gold)
                        weights.append(cw)
                else:
                    _add_state(deck=cand_deck, gold=cand_gold)
                    weights = [1.0]

            entry_slices.append((start_idx, weights, extra_p))
        # Optional 2-pick Blitz Shop combo lookahead (strictly gated behind STS2_SHOP_COMBO_V2=1)
        combo_slices: list[tuple[int, int, int, list[float]]] = []
        choices_rem = int(state.get("blitz_choices_remaining") or 0)
        if (
            os.environ.get("STS2_SHOP_COMBO_V2", "1").strip().lower() in ("1", "true", "yes", "on")
            and choices_rem >= 2
            and len(eligible) >= 2
        ):
            rem_indices = [
                j for j, e in enumerate(eligible) if str(e.get("type") or "") == "CardRemoval"
            ]
            if rem_indices:
                for i, entry in enumerate(eligible):
                    etype = str(entry.get("type") or "")
                    if etype not in (
                        "TwoRelics",
                        "FullHealAndMaxHp",
                        "UpgradedRareCardReward",
                        "Glam",
                        "CardRewardOfEachRarity",
                    ):
                        continue
                    if etype == "TwoRelics" and not bool(entry.get("is_cursed", True)):
                        continue
                    if etype in ("UpgradedRareCardReward", "CardRewardOfEachRarity") and not (
                        bool(entry.get("is_cursed", False)) or entry.get("is_cursed", True)
                    ):
                        continue
                    cost_i = int(entry.get("cost") or 0)
                    for j in rem_indices:
                        if j == i:
                            continue
                        cost_j = int(eligible[j].get("cost") or 0)
                        pair_gold = max(0, base_gold - cost_i - cost_j)
                        c_start = len(all_states)
                        c_weights: list[float] = []
                        if etype == "FullHealAndMaxHp":
                            new_max_hp = base_max_hp + 10
                            _add_state(
                                deck=base_deck,
                                hp=new_max_hp,
                                max_hp=new_max_hp,
                                gold=pair_gold,
                            )
                            c_weights = [1.0]
                        elif etype == "Glam":
                            glam_deck = list(base_deck)
                            if ench_idx:
                                c_copy = dict(glam_deck[ench_idx[0]])
                                c_copy["enchantment"] = "Glam"
                                glam_deck[ench_idx[0]] = c_copy
                            _add_state(deck=glam_deck, gold=pair_gold)
                            c_weights = [1.0]
                        elif etype == "TwoRelics":
                            n_r = len(rep_relics)
                            for k in range(6):
                                r1 = rep_relics[k % n_r]
                                r2 = rep_relics[(k + 1) % n_r]
                                _add_state(
                                    deck=base_deck,
                                    relics=base_relics + [{"name": r1}, {"name": r2}],
                                    gold=pair_gold,
                                )
                                c_weights.append(1.0 / 6.0)
                        else:
                            # UpgradedRareCardReward / CardRewardOfEachRarity
                            is_upg = etype == "UpgradedRareCardReward"
                            for cname in _BLITZ_V2_DEFECT_RARES:
                                card_obj = {"name": cname}
                                if is_upg:
                                    card_obj["upgraded"] = True
                                _add_state(deck=base_deck + [card_obj], gold=pair_gold)
                                c_weights.append(1.0 / 6.0)
                        combo_slices.append((i, j, c_start, c_weights))

        probs, act_mult = _eval_macro_v2_probs(scorer, all_states)
        if len(probs) != len(all_states):
            return None
        base_p = probs[0]
        ew = shop_v2_w * act_mult
        bonuses: list[float] = []
        for start_idx, weights, extra_p in entry_slices:
            entry_p = sum(probs[start_idx + k] * w_k for k, w_k in enumerate(weights)) + extra_p
            bonuses.append(ew * (entry_p - base_p))
        if combo_slices:
            combo_add = [0.0] * len(bonuses)
            for i, j, c_start, c_weights in combo_slices:
                combo_p = sum(probs[c_start + k] * w_k for k, w_k in enumerate(c_weights))
                combo_val = ew * (combo_p - base_p)
                synergy = combo_val - (bonuses[i] + bonuses[j])
                if synergy > 0.0:
                    half_syn = 0.5 * synergy
                    # Prefer taking the Cursed entry FIRST so CardRemoval can purge its curse.
                    if half_syn + 0.15 > combo_add[i]:
                        combo_add[i] = half_syn + 0.15
                    if half_syn > combo_add[j]:
                        combo_add[j] = half_syn
            for idx in range(len(bonuses)):
                bonuses[idx] += combo_add[idx]
        return bonuses
    except Exception:
        return None


def _exact_shop_bundles_enabled() -> bool:
    return os.environ.get("STS2_EXACT_SHOP_BUNDLES", "0").strip().lower() in ("1", "true", "yes", "on")


def _is_blitz_entry_cursed(entry: dict[str, Any]) -> bool:
    etype = str(entry.get("type") or "")
    if etype in ("FullHealAndMaxHp", "Glam", "TwoMoreChoices"):
        return bool(entry.get("is_cursed", True))
    if etype in ("TwoRelics", "UpgradedRareCardReward", "CardRewardOfEachRarity"):
        return bool(entry.get("is_cursed", True))
    return bool(entry.get("is_cursed", False) or entry.get("cursed", False))


def _choose_blitz_shop_exact_bundles(
    state: dict[str, Any],
    eligible: list[dict[str, Any]],
    base_scored: list[tuple[float, dict[str, Any]]],
    choices_rem: int,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
    context: dict[str, Any],
) -> dict[str, Any] | None:
    """Exact joint multi-pick Blitz Shop bundle evaluation in ONE batched MacroV2 call."""
    if not _exact_shop_bundles_enabled() or choices_rem not in (2, 3, 4) or len(eligible) > 6:
        return None
    shop_v2_w = _macro_v2_shop_weight()
    if shop_v2_w == 0.0:
        return None
    scorer = _get_macro_value_v2_scorer()
    if scorer is None:
        return None
    try:
        player = state.get("player") or {}
        base_deck = list(player.get("deck") or [])
        base_relics = list(player.get("relics") or [])
        base_potions = list(player.get("potions") or [])
        base_real_potions = _real_potions_list(base_potions)
        base_max_hp = max(1, int(player.get("max_hp") or 75))
        base_hp = int(player.get("hp") if player.get("hp") is not None else base_max_hp)
        hp_ratio = float(base_hp) / float(base_max_hp)
        base_gold = int(player.get("gold") or 0)
        base_max_potions = max(1, int(player.get("max_potions") or player.get("potion_slots") or 3))
        shop_act = int(context.get("act") or state.get("act") or 1)
        shop_boss_key = _canonical_boss_key(context)
        num_real_pots = len(base_real_potions)
        extra_curses = sum(
            1
            for c in base_deck
            if _is_curse_or_status(c)
            and _normalize_id(c) not in {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE"}
        )
        has_sozu = any(
            (
                re.sub(r"[^a-z0-9]+", "_", str(r.get("id") or "").lower().replace("relic.", "").replace("'", "").replace("\u2019", "")).strip("_").upper() == "SOZU"
                or re.sub(r"[^a-z0-9]+", "_", str(r.get("name") or "").lower().replace("'", "").replace("\u2019", "")).strip("_").upper() == "SOZU"
            )
            if isinstance(r, dict)
            else re.sub(r"[^a-z0-9]+", "_", str(r or "").lower().replace("'", "").replace("\u2019", "")).strip("_").upper() == "SOZU"
            for r in base_relics
        )

        actionable_indices: list[int] = []
        base_heur: list[float] = [sc for sc, _ in base_scored]
        for idx, (sc, entry) in enumerate(base_scored):
            etype = str(entry.get("type") or "")
            if sc <= -5.0:
                continue
            if etype == "Potions" and has_sozu:
                continue
            actionable_indices.append(idx)
        if not actionable_indices:
            return None

        non_tmc = [i for i in actionable_indices if str(eligible[i].get("type") or "") != "TwoMoreChoices"]
        tmc_indices = [i for i in actionable_indices if str(eligible[i].get("type") or "") == "TwoMoreChoices"]

        bundles: list[tuple[int, ...]] = []
        k_std = min(choices_rem, len(non_tmc))
        if k_std >= 1:
            for comb in combinations(non_tmc, k_std):
                if sum(int(eligible[i].get("cost") or 0) for i in comb) <= base_gold:
                    bundles.append(comb)
        # Include TwoMoreChoices expanded bundles (e.g., 4-pick bundles when choices_rem == 2)
        for tmc_i in tmc_indices:
            k_tmc = min(choices_rem + 1, len(non_tmc))
            if k_tmc > k_std:
                for comb in combinations(non_tmc, k_tmc):
                    cand_b = (tmc_i,) + comb
                    if sum(int(eligible[i].get("cost") or 0) for i in cand_b) <= base_gold:
                        bundles.append(cand_b)
        if not bundles:
            return None

        owned_relic_keys = {
            re.sub(r"[^a-z0-9]+", "_", str(r.get("name") or r.get("id") or "").lower()).strip("_")
            if isinstance(r, dict)
            else re.sub(r"[^a-z0-9]+", "_", str(r or "").lower()).strip("_")
            for r in base_relics
        }
        rep_relics = [
            r for r in _BLITZ_V2_REP_RELICS
            if re.sub(r"[^a-z0-9]+", "_", r.lower()).strip("_") not in owned_relic_keys
        ]
        if len(rep_relics) < 6:
            rep_relics = list(_BLITZ_V2_REP_RELICS)

        base_st = _build_macro_v2_state(
            state,
            deck_override=base_deck,
            hp_override=base_hp,
            max_hp_override=base_max_hp,
            gold_override=base_gold,
            relics_override=base_relics,
            potions_override=base_potions,
            max_potions_override=base_max_potions,
            decision_kind="shop",
        )
        all_states: list[dict[str, Any]] = [base_st]
        bundle_starts: list[int] = []
        n_real = len(_BLITZ_V2_CURSES_4)

        def _sim_phase(entry: dict[str, Any]) -> int:
            et = str(entry.get("type") or "")
            if et == "CardRemoval":
                return 2
            if et == "CardTransform":
                return 3
            if et in ("CardUpgrade", "CardEnchant", "RandomUpgrades"):
                return 4
            return 1

        for b in bundles:
            bundle_starts.append(len(all_states))
            ordered_entries = sorted((eligible[i] for i in b), key=_sim_phase)
            for r_idx, (curse_card, _) in enumerate(_BLITZ_V2_CURSES_4):
                sim_deck = list(base_deck)
                sim_relics = list(base_relics)
                sim_pots = list(base_real_potions)
                sim_max_pots = base_max_potions
                sim_hp = base_hp
                sim_max_hp = base_max_hp
                sim_gold = base_gold
                rel_cursor = r_idx
                rare_cursor = r_idx
                strong_cursor = r_idx
                trans_cursor = r_idx
                ench_cursor = r_idx

                for entry in ordered_entries:
                    etype = str(entry.get("type") or "")
                    is_cursed = _is_blitz_entry_cursed(entry)
                    sim_gold = max(0, sim_gold - int(entry.get("cost") or 0))

                    if etype == "TwoMoreChoices":
                        if is_cursed:
                            sim_deck.append(curse_card)
                    elif etype == "FullHealAndMaxHp":
                        sim_max_hp += 10
                        sim_hp = sim_max_hp
                        if is_cursed:
                            sim_deck.append(curse_card)
                    elif etype == "Potions":
                        sim_max_pots = min(5, sim_max_pots + 1)
                        pot_cap = min(5, max(sim_max_pots, len(sim_pots) + 2))
                        for pname in ("Focus Potion", "Block Potion"):
                            if len(sim_pots) < pot_cap:
                                sim_pots.append({"name": pname})
                    elif etype == "Relic":
                        if isinstance(entry.get("relic"), dict):
                            sim_relics.append(entry["relic"])
                        else:
                            sim_relics.append({"name": rep_relics[rel_cursor % len(rep_relics)]})
                            rel_cursor += 1
                    elif etype == "TwoRelics":
                        r1 = rep_relics[rel_cursor % len(rep_relics)]
                        r2 = rep_relics[(rel_cursor + 1) % len(rep_relics)]
                        rel_cursor += 2
                        sim_relics.append({"name": r1})
                        sim_relics.append({"name": r2})
                        if is_cursed:
                            sim_deck.append(curse_card)
                    elif etype in ("RareCardReward", "UpgradedRareCard", "UpgradedRareCardReward", "CardRewardOfEachRarity"):
                        cname = _BLITZ_V2_DEFECT_RARES[rare_cursor % len(_BLITZ_V2_DEFECT_RARES)]
                        rare_cursor += 1
                        c_obj: dict[str, Any] = {"name": cname}
                        if etype in ("UpgradedRareCard", "UpgradedRareCardReward"):
                            c_obj["upgraded"] = True
                        sim_deck.append(c_obj)
                        if is_cursed:
                            sim_deck.append(curse_card)
                    elif etype in ("UpgradedCardReward", "CardRewards", "EnchantedCardReward", "CardPacks", "ColorlessCardReward", "PrismaticCardReward"):
                        cname = _BLITZ_V2_DEFECT_STRONG[strong_cursor % len(_BLITZ_V2_DEFECT_STRONG)]
                        strong_cursor += 1
                        c_obj = {"name": cname}
                        if etype == "UpgradedCardReward":
                            c_obj["upgraded"] = True
                        if etype == "EnchantedCardReward":
                            c_obj["enchantment"] = _BLITZ_V2_ENCHANTS[ench_cursor % len(_BLITZ_V2_ENCHANTS)]
                            ench_cursor += 1
                        sim_deck.append(c_obj)
                        if is_cursed:
                            sim_deck.append(curse_card)
                    elif etype == "Glam":
                        _, _, e_idx = _rank_deck_v2_candidates(sim_deck, info_fn)
                        if e_idx:
                            c_copy = dict(sim_deck[e_idx[0]])
                            c_copy["enchantment"] = "Glam"
                            sim_deck[e_idx[0]] = c_copy
                        if is_cursed:
                            sim_deck.append(curse_card)
                    elif etype == "CardRemoval":
                        _, r_idx_list, _ = _rank_deck_v2_candidates(sim_deck, info_fn)
                        sim_deck = _deck_remove_indices(sim_deck, r_idx_list, 1)
                    elif etype == "CardTransform":
                        _, r_idx_list, _ = _rank_deck_v2_candidates(sim_deck, info_fn)
                        t_idx = next(
                            (ir for ir in r_idx_list if 0 <= ir < len(sim_deck) and not _is_curse_or_status(sim_deck[ir])),
                            None,
                        )
                        if t_idx is not None:
                            cname = _BLITZ_V2_TRANSFORM_CARDS[trans_cursor % len(_BLITZ_V2_TRANSFORM_CARDS)]
                            trans_cursor += 1
                            sim_deck[t_idx] = {"name": cname}
                    elif etype == "CardUpgrade":
                        u_idx, _, _ = _rank_deck_v2_candidates(sim_deck, info_fn)
                        sim_deck = _deck_upgrade_indices(sim_deck, u_idx, 1)
                    elif etype == "RandomUpgrades":
                        u_idx, _, _ = _rank_deck_v2_candidates(sim_deck, info_fn)
                        sim_deck = _deck_upgrade_indices(sim_deck, u_idx, 2)
                    elif etype == "CardEnchant":
                        _, _, e_idx = _rank_deck_v2_candidates(sim_deck, info_fn)
                        if e_idx:
                            c_copy = dict(sim_deck[e_idx[0]])
                            c_copy["enchantment"] = _BLITZ_V2_ENCHANTS[ench_cursor % len(_BLITZ_V2_ENCHANTS)]
                            ench_cursor += 1
                            sim_deck[e_idx[0]] = c_copy
                    else:
                        if isinstance(entry.get("card"), dict):
                            sim_deck.append(entry["card"])
                        if is_cursed:
                            sim_deck.append(curse_card)

                all_states.append(
                    _build_macro_v2_state(
                        state,
                        deck_override=sim_deck,
                        hp_override=sim_hp,
                        max_hp_override=sim_max_hp,
                        gold_override=sim_gold,
                        relics_override=sim_relics,
                        potions_override=sim_pots,
                        max_potions_override=sim_max_pots,
                        decision_kind="shop",
                    )
                )

        probs, act_mult = _eval_macro_v2_probs(scorer, all_states)
        if len(probs) != len(all_states):
            return None
        base_p = probs[0]
        ew = shop_v2_w * act_mult

        # Calibrated per-entry heuristic anchors (incl. safety floors for 0/1 potions & low-HP heal)
        entry_heur: list[float] = []
        for sc, entry in base_scored:
            etype = str(entry.get("type") or "")
            h = sc
            if etype == "TwoMoreChoices":
                # Extra item values are counted directly via the extra items in the expanded bundle
                h = -4.2 if extra_curses == 0 else -10.0
            elif etype == "Potions" and shop_act == 3 and num_real_pots == 0:
                h = max(h, 13.6 if _phase5_macro_enabled() else 12.8)
            elif etype == "Potions" and shop_act == 3 and num_real_pots == 1:
                if _phase5_macro_enabled() and shop_boss_key in ("aeonglass", "queen"):
                    h = max(h, 12.0) + 1.8
                elif _phase4_macro_enabled() and shop_boss_key == "aeonglass":
                    h = max(h, 11.4) + 1.8
                else:
                    h = max(h, 10.8) + 1.8
            elif etype == "Potions" and shop_act == 2 and num_real_pots == 0:
                if _phase5_macro_enabled():
                    h = max(h, 13.4 if shop_boss_key in ("kaiser_crab", "the_insatiable") else 12.8)
                else:
                    h = max(h, 11.8)
            elif (
                (_phase4_macro_enabled() or _phase5_macro_enabled())
                and etype == "Potions"
                and shop_act == 2
                and shop_boss_key in ("kaiser_crab", "the_insatiable")
                and num_real_pots == 1
            ):
                h = max(h, 12.2 if _phase5_macro_enabled() else 11.4)
            elif _phase5_macro_enabled() and etype == "Potions" and shop_act == 1 and num_real_pots == 0:
                h = max(h, 12.0 if shop_boss_key == "waterfall_giant" else 11.6)
            entry_heur.append(h)

        best_bundle: tuple[int, ...] | None = None
        best_score = -1e18
        for b, b_start in zip(bundles, bundle_starts):
            bundle_p = sum(
                probs[b_start + r_idx] * w_r for r_idx, (_, w_r) in enumerate(_BLITZ_V2_CURSES_4)
            )
            v2_val = ew * (bundle_p - base_p)
            b_types = [str(eligible[i].get("type") or "") for i in b]
            n_rem = sum(1 for t in b_types if t == "CardRemoval")
            n_cursed = sum(1 for i in b if _is_blitz_entry_cursed(eligible[i]))
            cleansed = min(n_rem, n_cursed)
            heur_sum = 0.0
            for i in b:
                et = str(eligible[i].get("type") or "")
                h_i = entry_heur[i]
                if et == "FullHealAndMaxHp" and cleansed > 0 and hp_ratio < (0.55 if shop_act >= 3 else 0.48) and extra_curses == 0:
                    h_i = max(h_i, 12.5)
                    if shop_act == 3 and shop_boss_key == "aeonglass" and hp_ratio < 0.65:
                        h_i += 2.5
                heur_sum += h_i
            if cleansed > 0:
                heur_sum += 2.4 * float(cleansed)
            total_sc = heur_sum + v2_val
            if total_sc > best_score:
                best_score = total_sc
                best_bundle = b

        if best_bundle is None:
            return None

        win_entries = [eligible[i] for i in best_bundle]
        win_heur_map = {id(eligible[i]): entry_heur[i] for i in best_bundle}
        has_win_removal = any(str(e.get("type") or "") == "CardRemoval" for e in win_entries)
        has_win_cursed = any(_is_blitz_entry_cursed(e) for e in win_entries)

        def _bundle_pick_priority(entry: dict[str, Any]) -> tuple[int, float]:
            et = str(entry.get("type") or "")
            sc = win_heur_map.get(id(entry), 0.0)
            if et == "TwoMoreChoices":
                return (0, -sc)
            # If holding a pre-existing curse and NOT adding a new curse in this bundle, remove curse FIRST!
            if et == "CardRemoval" and extra_curses > 0 and not has_win_cursed:
                return (0, -sc)
            # When both cursed item(s) and CardRemoval are in the winning bundle, buy cursed items BEFORE CardRemoval!
            if et == "TwoRelics":
                return (1, -sc)
            if et == "Relic":
                return (2, -sc)
            if et in ("FullHealAndMaxHp", "UpgradedRareCardReward", "CardRewardOfEachRarity") or (
                _is_blitz_entry_cursed(entry) and et != "Glam"
            ):
                return (3, -sc)
            if et in ("RareCardReward", "UpgradedRareCard", "UpgradedCardReward", "EnchantedCardReward", "CardRewards", "ColorlessCardReward", "PrismaticCardReward", "CardPacks"):
                return (4, -sc)
            if et == "Glam":
                return (5 if has_win_removal else 8, -sc)
            if et == "CardRemoval":
                return (6, -sc)
            if et == "CardTransform":
                return (7, -sc)
            if et in ("CardUpgrade", "CardEnchant"):
                return (8, -sc)
            if et == "RandomUpgrades":
                return (9, -sc)
            return (10, -sc)

        win_entries.sort(key=_bundle_pick_priority)
        return win_entries[0]
    except Exception:
        return None

# Optional MacroPPONet neural macro policy (lazy-loaded on CPU when STS2_USE_MACRO_PPO=1)
_MACRO_PPO_CACHE: dict[str, Any] = {}


def _use_macro_ppo_enabled() -> bool:
    return os.environ.get("STS2_USE_MACRO_PPO", "0").strip().lower() in ("1", "true", "yes", "on")


def _macro_ppo_mode() -> str:
    raw = os.environ.get("STS2_MACRO_PPO_MODE", "blend").strip().lower()
    return "direct" if raw == "direct" else "blend"


def _macro_ppo_weight() -> float:
    return _env_float("STS2_MACRO_PPO_WEIGHT", 0.35)


def _resolve_macro_ppo_path() -> str:
    raw = os.environ.get("STS2_MACRO_PPO_PATH", "").strip()
    if raw:
        return raw
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mcts_path = os.path.join(repo_root, "models", "rust_mcts_macro_ppo.pt")
    if os.path.isfile(mcts_path):
        return mcts_path
    return os.path.join(repo_root, "models", "rust_vec_macro_ppo.pt")
def _get_macro_ppo() -> tuple[Any, Any] | None:
    """Lazy-load `MacroPPONet` on CPU (1 thread) when `STS2_USE_MACRO_PPO=1`.

    Returns `(model, extract_macro_ppo_features)` or `None` if disabled/unavailable.
    """
    global _MACRO_NET_THREADS_SET
    if not _use_macro_ppo_enabled():
        return None
    path = _resolve_macro_ppo_path()
    if path in _MACRO_PPO_CACHE:
        return _MACRO_PPO_CACHE[path]
    if not os.path.isfile(path):
        _MACRO_PPO_CACHE[path] = None
        return None
    try:
        import torch
        from .train_rust_macro_ppo import extract_macro_ppo_features, load_macro_ppo_checkpoint

        if not _MACRO_NET_THREADS_SET:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            _MACRO_NET_THREADS_SET = True
        model, _ = load_macro_ppo_checkpoint(path, device="cpu", eval_mode=True)
        entry = (model, extract_macro_ppo_features)
    except Exception:
        entry = None
    _MACRO_PPO_CACHE[path] = entry
    return entry


def _choose_card_reward_with_macro_ppo(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    can_skip: bool,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[bool, int | None]:
    """Choose Card Reward option (card index or None to skip) with MacroPPONet."""
    loaded = _get_macro_ppo()
    if loaded is None or not cards or len(cards) > 7:
        return False, None
    model, feat_fn = loaded
    try:
        import torch

        m_state, m_cands, m_ids, m_mask = feat_fn(
            state, "card_reward", items=cards, can_skip=can_skip, info_fn=info_fn
        )
        if not m_mask.any():
            return False, None
        with torch.inference_mode():
            logits, _ = model(
                torch.from_numpy(m_state).unsqueeze(0),
                torch.from_numpy(m_cands).unsqueeze(0),
                torch.from_numpy(m_ids).unsqueeze(0),
                torch.from_numpy(m_mask).unsqueeze(0).bool(),
            )
        slot = int(logits[0].argmax().item())
        if 0 <= slot < len(cards):
            return True, int(cards[slot].get("index", slot))
        if can_skip:
            return True, None
        return False, None
    except Exception:
        return False, None


def _choose_blitz_shop_with_macro_ppo(
    state: dict[str, Any],
    eligible: list[dict[str, Any]],
    choices_rem: int,
    context: dict[str, Any],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[str, dict[str, Any]] | None:
    """Choose Blitz Shop action with MacroPPONet."""
    loaded = _get_macro_ppo()
    if loaded is None or not eligible or len(eligible) > 6:
        return None
    model, feat_fn = loaded
    try:
        import torch

        m_state, m_cands, m_ids, m_mask = feat_fn(
            state, "blitz_shop", items=eligible, choices_rem=choices_rem, info_fn=info_fn
        )
        if not m_mask.any():
            return None
        with torch.inference_mode():
            logits, _ = model(
                torch.from_numpy(m_state).unsqueeze(0),
                torch.from_numpy(m_cands).unsqueeze(0),
                torch.from_numpy(m_ids).unsqueeze(0),
                torch.from_numpy(m_mask).unsqueeze(0).bool(),
            )
        slot = int(logits[0].argmax().item())
        if 0 <= slot < len(eligible):
            entry = eligible[slot]
            _record_blitz_shop_action(context, entry)
            return ("buy_blitz_entry", {"index": int(entry["index"])})
        return ("leave_room", {})
    except Exception:
        return None


def _choose_rest_site_with_macro_ppo(
    state: dict[str, Any],
    heal_opt: dict[str, Any] | None,
    smith_opt: dict[str, Any] | None,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> int | None:
    """Choose Rest Site option (HEAL vs SMITH) with MacroPPONet."""
    loaded = _get_macro_ppo()
    if loaded is None or (heal_opt is None and smith_opt is None):
        return None
    model, feat_fn = loaded
    try:
        import torch

        m_state, m_cands, m_ids, m_mask = feat_fn(
            state,
            "rest_site",
            heal_enabled=(heal_opt is not None),
            smith_enabled=(smith_opt is not None),
            info_fn=info_fn,
        )
        if not m_mask.any():
            return None
        with torch.inference_mode():
            logits, _ = model(
                torch.from_numpy(m_state).unsqueeze(0),
                torch.from_numpy(m_cands).unsqueeze(0),
                torch.from_numpy(m_ids).unsqueeze(0),
                torch.from_numpy(m_mask).unsqueeze(0).bool(),
            )
        slot = int(logits[0].argmax().item())
        if slot == 0 and heal_opt is not None:
            return int(heal_opt["index"])
        if slot == 1 and smith_opt is not None:
            return int(smith_opt["index"])
        return None
    except Exception:
        return None


def _score_card_reward_with_macro_ppo(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    can_skip: bool,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Compute bounded logit-advantage bonuses from MacroPPONet for Card Reward blending."""
    weight = _macro_ppo_weight()
    if weight == 0.0 or not cards or len(cards) > 7:
        return None
    loaded = _get_macro_ppo()
    if loaded is None:
        return None
    model, feat_fn = loaded
    try:
        import torch

        m_state, m_cands, m_ids, m_mask = feat_fn(
            state, "card_reward", items=cards, can_skip=can_skip, info_fn=info_fn
        )
        if not m_mask.any():
            return None
        with torch.inference_mode():
            logits, _ = model(
                torch.from_numpy(m_state).unsqueeze(0),
                torch.from_numpy(m_cands).unsqueeze(0),
                torch.from_numpy(m_ids).unsqueeze(0),
                torch.from_numpy(m_mask).unsqueeze(0).bool(),
            )
        n = len(cards)
        probs = torch.softmax(logits[0, :n], dim=-1).tolist()
        mean_p = 1.0 / max(1, n)
        return [weight * 2.5 * (float(p) - mean_p) for p in probs]
    except Exception:
        return None


def _score_blitz_shop_with_macro_ppo(
    state: dict[str, Any],
    eligible: list[dict[str, Any]],
    choices_rem: int,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Compute centered probability bonuses from MacroPPONet for Blitz Shop blending."""
    weight = _macro_ppo_weight()
    if weight == 0.0 or not eligible or len(eligible) > 6:
        return None
    loaded = _get_macro_ppo()
    if loaded is None:
        return None
    model, feat_fn = loaded
    try:
        import torch

        m_state, m_cands, m_ids, m_mask = feat_fn(
            state, "blitz_shop", items=eligible, choices_rem=choices_rem, info_fn=info_fn
        )
        if not m_mask.any():
            return None
        with torch.inference_mode():
            logits, _ = model(
                torch.from_numpy(m_state).unsqueeze(0),
                torch.from_numpy(m_cands).unsqueeze(0),
                torch.from_numpy(m_ids).unsqueeze(0),
                torch.from_numpy(m_mask).unsqueeze(0).bool(),
            )
        probs = torch.softmax(logits[0, : len(eligible)], dim=-1).tolist()
        mean_p = sum(probs) / max(1, len(probs))
        return [weight * 3.0 * (float(p) - mean_p) for p in probs]
    except Exception:
        return None


def _rest_site_macro_ppo_heal_bias(
    state: dict[str, Any],
    heal_opt: dict[str, Any] | None,
    smith_opt: dict[str, Any] | None,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> float:
    """Return heal_threshold shift from MacroPPONet comparing HEAL vs SMITH probabilities."""
    weight = _macro_ppo_weight()
    if weight == 0.0 or heal_opt is None or smith_opt is None:
        return 0.0
    loaded = _get_macro_ppo()
    if loaded is None:
        return 0.0
    model, feat_fn = loaded
    try:
        import torch

        m_state, m_cands, m_ids, m_mask = feat_fn(
            state, "rest_site", heal_enabled=True, smith_enabled=True, info_fn=info_fn
        )
        if not (m_mask[0] and m_mask[1]):
            return 0.0
        with torch.inference_mode():
            logits, _ = model(
                torch.from_numpy(m_state).unsqueeze(0),
                torch.from_numpy(m_cands).unsqueeze(0),
                torch.from_numpy(m_ids).unsqueeze(0),
                torch.from_numpy(m_mask).unsqueeze(0).bool(),
            )
        probs = torch.softmax(logits[0, :2], dim=-1)
        p_heal = float(probs[0].item())
        p_smith = float(probs[1].item())
        return 0.12 * weight * (p_heal - p_smith)
    except Exception:
        return 0.0

def _macro_net_value(preds: dict[str, Any]) -> Any:
    """Compute win-focused composite value from MacroValueNet predictions."""
    return (
        5.0 * preds["run_won_prob"]
        + 0.25 * preds["survived_act_prob"]
        + 0.5 * (preds["expected_final_act_floor"] / 52.0)
    )



def _score_card_reward_with_macro_net(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Score post-decision card reward states vs skip using MacroValueNet."""
    weight = _macro_net_weight()
    if weight == 0.0 or not cards:
        return None
    loaded = _get_macro_net()
    if loaded is None:
        return None
    model, score_fn, feat_fn = loaded
    try:
        import numpy as np

        player = state.get("player") or {}
        base_deck = list(player.get("deck") or [])
        feats = [feat_fn(state, "card_reward", info_fn)]
        for card in cards:
            cand_player = {**player, "deck": [*base_deck, card]}
            cand_state = {**state, "player": cand_player}
            feats.append(feat_fn(cand_state, "card_reward", info_fn))
        X_batch = np.stack(feats, axis=0)
        preds = score_fn(model, X_batch, device="cpu")
        vals = _macro_net_value(preds)
        base_val = float(vals[0])
        return [15.0 * weight * (float(vals[i + 1]) - base_val) for i in range(len(cards))]
    except Exception:
        return None


def _rest_site_net_heal_bias(
    state: dict[str, Any],
    player: dict[str, Any],
    deck: list[dict[str, Any]],
    upgradable: list[dict[str, Any]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> float:
    """Return heal_threshold shift from MacroValueNet comparing post-Heal vs post-Smith states."""
    weight = _macro_net_weight()
    if weight == 0.0 or not upgradable:
        return 0.0
    loaded = _get_macro_net()
    if loaded is None:
        return 0.0
    model, score_fn, feat_fn = loaded
    try:
        import numpy as np

        hp = int(player.get("hp") or 1)
        max_hp = max(1, int(player.get("max_hp") or 1))
        post_heal_hp = min(max_hp, hp + max(1, int(max_hp * 0.30)))
        heal_state = {**state, "player": {**player, "hp": post_heal_hp}}

        deck_stats = _analyze_deck(deck, info_fn)
        best_up_idx = -1
        best_up_sc = float("-inf")
        for i_c, c in enumerate(deck):
            if (not c.get("upgraded")) and (
                c.get("after_upgrade") is not None
                or ("after_upgrade" not in c and not _is_curse_or_status(c))
            ):
                sc = _score_upgrade_candidate(c, _safe_card_info(c, info_fn), deck_stats)
                if sc > best_up_sc:
                    best_up_sc = sc
                    best_up_idx = i_c
        if best_up_idx < 0:
            return 0.0

        smith_deck = list(deck)
        up_card = dict(smith_deck[best_up_idx])
        up_card["upgraded"] = True
        smith_deck[best_up_idx] = up_card
        smith_state = {**state, "player": {**player, "deck": smith_deck}}

        X_batch = np.stack(
            [
                feat_fn(heal_state, "rest_site", info_fn),
                feat_fn(smith_state, "rest_site", info_fn),
            ],
            axis=0,
        )
        preds = score_fn(model, X_batch, device="cpu")
        vals = _macro_net_value(preds)
        return 0.5 * weight * (float(vals[0]) - float(vals[1]))
    except Exception:
        return 0.0


def _score_neow_combos_with_macro_net(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    combos: list[tuple[int, ...]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Batch-score candidate Neow 3-of-10 combos using MacroValueNet."""
    weight = _macro_net_weight()
    if weight == 0.0 or not combos:
        return None
    loaded = _get_macro_net()
    if loaded is None:
        return None
    model, score_fn, feat_fn = loaded
    try:
        import numpy as np

        player = state.get("player") or {}
        base_deck = list(player.get("deck") or [])
        feats = [feat_fn(state, "neow_event", info_fn)]
        for combo in combos:
            cand_deck = [*base_deck, *(cards[p] for p in combo)]
            cand_state = {**state, "player": {**player, "deck": cand_deck}}
            feats.append(feat_fn(cand_state, "neow_event", info_fn))
        X_batch = np.stack(feats, axis=0)
        preds = score_fn(model, X_batch, device="cpu")
        vals = _macro_net_value(preds)
        base_val = float(vals[0])
        return [15.0 * weight * (float(vals[i + 1]) - base_val) for i in range(len(combos))]
    except Exception:
        return None


def _score_blitz_shop_with_macro_net(
    state: dict[str, Any],
    entries: list[dict[str, Any]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Batch-score approximate post-purchase Blitz shop states using MacroValueNet."""
    weight = _macro_net_weight()
    if weight == 0.0 or not entries:
        return None
    loaded = _get_macro_net()
    if loaded is None:
        return None
    model, score_fn, feat_fn = loaded
    try:
        import numpy as np

        player = state.get("player") or {}
        base_deck = list(player.get("deck") or [])
        base_relics = list(player.get("relics") or [])
        base_potions = list(player.get("potions") or [])
        hp = int(player.get("hp") or 75)
        max_hp = max(1, int(player.get("max_hp") or 75))
        gold = int(player.get("gold") or 0)
        deck_stats = _analyze_deck(base_deck, info_fn)

        # Precompute best upgrade and removal indices in base_deck for fast simulation
        upgrade_ranked: list[tuple[float, int]] = []
        removal_ranked: list[tuple[float, int]] = []
        for i_c, c in enumerate(base_deck):
            cinfo = _safe_card_info(c, info_fn)
            if (not c.get("upgraded")) and (
                c.get("after_upgrade") is not None
                or ("after_upgrade" not in c and not _is_curse_or_status(c))
            ):
                upgrade_ranked.append((_score_upgrade_candidate(c, cinfo, deck_stats), i_c))
            cid = _normalize_id(c)
            if cid not in {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE"}:
                removal_ranked.append((_score_removal_candidate(c, cinfo, deck_stats), i_c))
        upgrade_ranked.sort(key=lambda x: x[0], reverse=True)
        removal_ranked.sort(key=lambda x: x[0], reverse=True)

        feats = [feat_fn(state, "blitz_shop", info_fn)]
        for entry in entries:
            etype = str(entry.get("type") or "")
            is_cursed = bool(entry.get("is_cursed", False))
            cost = int(entry.get("cost") or 0)
            cand_hp = hp
            cand_max_hp = max_hp
            cand_gold = max(0, gold - cost)
            cand_deck = list(base_deck)
            cand_relics = list(base_relics)
            cand_potions = list(base_potions)

            if etype == "FullHealAndMaxHp":
                cand_max_hp = max_hp + 10
                cand_hp = cand_max_hp
            elif etype == "CardRemoval" and removal_ranked:
                cand_deck.pop(removal_ranked[0][1])
            elif etype == "CardUpgrade" and upgrade_ranked:
                idx_u = upgrade_ranked[0][1]
                up_c = dict(cand_deck[idx_u])
                up_c["upgraded"] = True
                cand_deck[idx_u] = up_c
            elif etype == "RandomUpgrades" and upgrade_ranked:
                for _, idx_u in upgrade_ranked[:2]:
                    up_c = dict(cand_deck[idx_u])
                    up_c["upgraded"] = True
                    cand_deck[idx_u] = up_c
            elif etype == "CardTransform" and removal_ranked:
                for _, idx_r in removal_ranked:
                    if not _is_curse_or_status(cand_deck[idx_r]):
                        cand_deck[idx_r] = {"id": "TRANSFORMED_CARD", "type": "Skill", "cost": 1}
                        break
            elif etype == "Potions":
                cand_potions.extend([{"id": "POTION"}, {"id": "POTION"}])
            elif etype == "Relic":
                cand_relics.append(entry.get("relic") or {"id": "SHOP_RELIC"})
            elif etype == "TwoRelics":
                cand_relics.extend([{"id": "SHOP_RELIC"}, {"id": "SHOP_RELIC"}])

            if isinstance(entry.get("card"), dict):
                cand_deck.append(entry["card"])
            if is_cursed:
                cand_deck.append({"id": "CURSE", "type": "Curse"})

            cand_player = {
                **player,
                "hp": cand_hp,
                "max_hp": cand_max_hp,
                "gold": cand_gold,
                "deck": cand_deck,
                "relics": cand_relics,
                "potions": cand_potions,
            }
            cand_state = {**state, "player": cand_player}
            feats.append(feat_fn(cand_state, "blitz_shop", info_fn))

        X_batch = np.stack(feats, axis=0)
        preds = score_fn(model, X_batch, device="cpu")
        vals = _macro_net_value(preds)
        base_val = float(vals[0])
        return [12.0 * weight * (float(vals[i + 1]) - base_val) for i in range(len(entries))]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Online Rust Monte Carlo Macro Search (`STS2_USE_RUST_MACRO_MCTS=1`)
# ---------------------------------------------------------------------------
_RUST_MACRO_SIM_CACHE: dict[str, Any] = {}


def _use_rust_macro_mcts_enabled() -> bool:
    return os.environ.get("STS2_USE_RUST_MACRO_MCTS", "0").strip().lower() in ("1", "true", "yes", "on")



def _use_rust_shop_mcts_enabled() -> bool:
    raw = os.environ.get("STS2_USE_RUST_SHOP_MCTS", "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    legacy = os.environ.get("STS2_RUST_MACRO_SHOP", "").strip().lower()
    if legacy:
        return legacy in ("1", "true", "yes", "on")
    return _use_rust_macro_mcts_enabled()

def _rust_macro_hook_enabled(env_name: str, default: bool = True) -> bool:
    raw = os.environ.get(env_name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")
def _rust_macro_rollouts(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name, "").strip()
    if raw:
        try:
            return max(16, int(raw))
        except ValueError:
            pass
    return default


def _get_rust_macro_sim() -> dict[str, Any] | None:
    """Lazy-load `sts2_sim` DLL, `MacroEvalState`, and optional evolved card deltas."""
    if "bundle" in _RUST_MACRO_SIM_CACHE:
        return _RUST_MACRO_SIM_CACHE["bundle"]
    try:
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        rust_py_dir = os.path.join(repo_root, "rust_sim", "python")
        if rust_py_dir not in sys.path:
            sys.path.insert(0, rust_py_dir)
        from ctypes import c_float
        from sts2_sim import (
            BLITZ_SHOP_ENTRY_NOOP,
            BLITZ_SHOP_ENTRY_TYPE_TO_ID,
            MAX_PILE,
            MAX_POTIONS,
            PILE_ID_MASK,
            PILE_UPGRADED_BIT,
            MacroEvalState,
            boss_id_from_context,
            get_sim,
        )

        sim = get_sim()
        injury_id = int(sim.card_id("INJURY"))

        # Optionally load evolved_card_tiers.json deltas for the rollout future-drafting policy
        card_deltas_buf = None
        use_deltas_env = os.environ.get("STS2_RUST_MACRO_USE_EVOLVED_DELTAS", "").strip().lower()
        tiers_path_override = os.environ.get("STS2_EVOLVED_TIERS_PATH", "").strip()
        raw_tiers_env = os.environ.get("STS2_EVOLVED_TIERS")
        tiers_env = (raw_tiers_env if raw_tiers_env is not None else "0").strip().lower()
        tiers_enabled = (
            bool(tiers_path_override)
            if raw_tiers_env is None
            else tiers_env not in ("", "0", "false", "no", "off")
        )
        want_deltas = (
            use_deltas_env in ("1", "true", "yes", "on")
            if use_deltas_env
            else tiers_enabled
        )
        if want_deltas:
            if tiers_path_override:
                deltas_path = tiers_path_override
            elif tiers_env in ("", "0", "1", "true", "yes", "on"):
                deltas_path = os.path.join(repo_root, "results", "evolved_card_tiers.json")
            else:
                deltas_path = os.environ.get("STS2_EVOLVED_TIERS", "")
            if os.path.isfile(deltas_path):
                try:
                    with open(deltas_path, "r", encoding="utf-8") as fh:
                        payload = json.load(fh)
                    raw_deltas = payload.get("card_deltas") if isinstance(payload, dict) else None
                    if isinstance(raw_deltas, dict):
                        buf = (c_float * sim.card_count)()
                        scale = _env_float("STS2_EVOLVED_TIERS_SCALE", 1.0)
                        real_r2_tiers = os.environ.get("STS2_REAL_R2_TIERS", "1").strip().lower() in ("1", "true", "yes", "on")
                        p5_macro = _phase5_macro_enabled()
                        protected = {
                            "DEFRAGMENT",
                            "ECHO_FORM",
                            "BIASED_COGNITION",
                            "COOLANT",
                            "LOOP",
                            "CAPACITOR",
                        }
                        if real_r2_tiers or os.environ.get("STS2_PROTECT_COMBO_TIERS", "0").strip().lower() in ("1", "true", "yes", "on"):
                            protected |= {
                                "VOLTAIC",
                                "COMPACT",
                                "CREATIVE_AI",
                                "SUNDER",
                                "SKIM",
                                "BOOST_AWAY",
                                "THUNDER",
                                "TURBO",
                                "HOLOGRAM",
                                "FLAK_CANNON",
                                "SIGNAL_BOOST",
                                "BARRAGE",
                                "MULTI_CAST",
                                "REBOOT",
                                "GENETIC_ALGORITHM",
                            }
                        p5_trap_cap_ids = {
                            "REBOOT",
                            "SKIM",
                            "BULK_UP",
                            "CONSUMING_SHADOW",
                            "FTL",
                            "HOTFIX",
                            "COMPILE_DRIVER",
                            "ADAPTIVE_STRIKE",
                        }
                        p5_winner_nudges = {
                            "CREATIVE_AI": 2.4,
                            "FLAK_CANNON": 1.6,
                            "THUNDER": 1.4,
                            "DOUBLE_ENERGY": 1.4,
                            "TEMPEST": 1.2,
                            "CAPACITOR": 1.0,
                            "MULTI_CAST": 1.0,
                            "HOLOGRAM": 0.8,
                            "ECHO_FORM": 0.8,
                            "DEFRAGMENT": 0.8,
                            "BOOT_SEQUENCE": 0.8,
                            "COOLANT": 0.7,
                            "GO_FOR_THE_EYES": 0.6,
                        }
                        p5_trap_nudges = {
                            "REBOOT": -1.8,
                            "SKIM": -1.6,
                            "BULK_UP": -1.8,
                            "CONSUMING_SHADOW": -1.5,
                            "FTL": -1.4,
                            "HOTFIX": -1.3,
                            "COMPILE_DRIVER": -1.6,
                            "ADAPTIVE_STRIKE": -1.8,
                        }
                        if p5_macro:
                            protected |= set(p5_winner_nudges.keys())
                            protected -= p5_trap_cap_ids
                        trap_cap_ids = {
                            "SPINNER",
                            "REFRACT",
                            "SHADOW_SHIELD",
                            "QUADCAST",
                            "GLASSWORK",
                            "FIGHT_THROUGH",
                            "WHITE_NOISE",
                        }
                        trap_nudges = {
                            "SHATTER": -1.4,
                            "QUADCAST": -1.0,
                            "SHADOW_SHIELD": -0.9,
                            "SPINNER": -0.9,
                            "FIGHT_THROUGH": -0.9,
                            "WHITE_NOISE": -0.9,
                            "REFRACT": -0.7,
                        }
                        for k, v in raw_deltas.items():
                            cid = sim.card_id(str(k))
                            if 0 < cid < sim.card_count and isinstance(v, (int, float)):
                                norm_k = str(k).strip().upper()
                                if norm_k.startswith("CARD."):
                                    norm_k = norm_k[5:]
                                eff_v = max(0.0, float(v)) if norm_k in protected else float(v)
                                if p5_macro and norm_k in p5_trap_cap_ids and eff_v > 0.0:
                                    eff_v = 0.0
                                elif real_r2_tiers and norm_k in trap_cap_ids and eff_v > 0.4:
                                    eff_v = 0.4
                                buf[cid] = eff_v * scale
                        if real_r2_tiers:
                            for k_nudge, v_nudge in trap_nudges.items():
                                cid = sim.card_id(k_nudge)
                                if 0 < cid < sim.card_count:
                                    buf[cid] = float(buf[cid]) + v_nudge
                        if p5_macro:
                            for k_nudge, v_nudge in p5_trap_nudges.items():
                                cid = sim.card_id(k_nudge)
                                if 0 < cid < sim.card_count:
                                    buf[cid] = float(buf[cid]) + v_nudge
                            for k_nudge, v_nudge in p5_winner_nudges.items():
                                cid = sim.card_id(k_nudge)
                                if 0 < cid < sim.card_count:
                                    buf[cid] = float(buf[cid]) + v_nudge
                        card_deltas_buf = buf
                except Exception:
                    card_deltas_buf = None

        bundle = {
            "sim": sim,
            "MacroEvalState": MacroEvalState,
            "boss_id_from_context": boss_id_from_context,
            "BLITZ_SHOP_ENTRY_NOOP": BLITZ_SHOP_ENTRY_NOOP,
            "BLITZ_SHOP_ENTRY_TYPE_TO_ID": BLITZ_SHOP_ENTRY_TYPE_TO_ID,
            "MAX_PILE": MAX_PILE,
            "MAX_POTIONS": MAX_POTIONS,
            "PILE_ID_MASK": PILE_ID_MASK,
            "PILE_UPGRADED_BIT": PILE_UPGRADED_BIT,
            "injury_id": injury_id,
            "card_deltas": card_deltas_buf,
        }
        _RUST_MACRO_SIM_CACHE["bundle"] = bundle
        return bundle
    except Exception:
        _RUST_MACRO_SIM_CACHE["bundle"] = None
        return None


def _encode_rust_macro_card(
    bundle: dict[str, Any],
    card: dict[str, Any],
    upgraded_override: bool | None = None,
) -> int:
    sim = bundle["sim"]
    raw = str(card.get("id") or "").strip()
    cid = sim.card_id(raw) if raw else 0
    if cid == 0:
        name = str(card.get("name") or "").strip()
        if " / " in name:
            name = name.split(" / ", 1)[0].strip()
        name = re.sub(r"\+\d*$", "", name).strip()
        if name:
            cid = sim.card_id(name)
    if cid == 0 and (_is_curse_or_status(card) or _is_negative_or_bane_card(card)):
        cid = bundle["injury_id"]
    if cid <= 0:
        return 0
    upgraded = bool(card.get("upgraded")) if upgraded_override is None else bool(upgraded_override)
    return (cid & bundle["PILE_ID_MASK"]) | (bundle["PILE_UPGRADED_BIT"] if upgraded else 0)


def _build_rust_macro_base(
    bundle: dict[str, Any],
    state: dict[str, Any],
) -> tuple[Any, list[int], int]:
    sim = bundle["sim"]
    MacroEvalState = bundle["MacroEvalState"]
    max_pile = bundle["MAX_PILE"]
    max_potions = bundle["MAX_POTIONS"]

    player = state.get("player") or {}
    ctx = state.get("context") or {}

    act = max(1, min(3, int(ctx.get("act") or state.get("act") or 1)))
    floor = max(1, min(8, int(ctx.get("floor") or state.get("floor") or 1)))
    raw_asc = ctx.get("ascension") if ctx.get("ascension") is not None else state.get("ascension")
    ascension = max(0, min(20, int(raw_asc))) if raw_asc is not None else 5
    hp = max(0, int(player.get("hp") if player.get("hp") is not None else 60))
    max_hp = max(1, int(player.get("max_hp") if player.get("max_hp") is not None else 75))
    boss_id = int(bundle["boss_id_from_context"](ctx))
    if boss_id == 0 and state.get("boss"):
        boss_id = int(bundle["boss_id_from_context"]({"boss": state.get("boss")}))
    if boss_id == 0:
        boss_id = _BOSS_KEY_TO_RUST_ID.get(
            _canonical_boss_key(ctx) or _canonical_boss_key(state.get("boss")),
            0,
        )

    st = MacroEvalState()
    relic_bits = sim.relics_to_bitset(player.get("relics") or [])
    for i in range(4):
        st.relics[i] = relic_bits[i]
    st.hp = min(32767, hp)
    st.max_hp = min(32767, max_hp)
    st.act = act
    st.floor = floor
    st.ascension = ascension
    st.boss_id = boss_id

    p_idx = 0
    for p in player.get("potions") or []:
        if p_idx >= max_potions:
            break
        pid = 0
        if isinstance(p, dict):
            if p.get("is_empty") or p.get("empty"):
                continue
            for field in ("id", "name"):
                val = p.get(field)
                if val:
                    pid = sim.potion_id_cached(str(val))
                    if pid > 0:
                        break
        elif isinstance(p, str) and p.strip():
            pid = sim.potion_id_cached(p)
        if pid > 0:
            st.potions[p_idx] = pid
            p_idx += 1
    st.num_potions = p_idx
    raw_pot_slots = player.get("max_potions")
    if raw_pot_slots is not None:
        st.potion_slots = max(0, min(max_potions, int(raw_pot_slots)))
    else:
        st.potion_slots = max(0, min(max_potions, len(player.get("potions") or [])))
    st.shop_choices_rem = 0

    deck_entries: list[int] = []
    for c in player.get("deck") or []:
        if not isinstance(c, dict):
            continue
        ent = _encode_rust_macro_card(bundle, c)
        if ent > 0:
            deck_entries.append(ent)
            if len(deck_entries) >= max_pile:
                break
    glam_ids: list[int] = []
    mask = bundle["PILE_ID_MASK"]
    for c in player.get("deck") or []:
        if not isinstance(c, dict):
            continue
        if "glam" in str(c.get("enchantment") or "").lower():
            ent = _encode_rust_macro_card(bundle, c)
            cid = ent & mask
            if cid > 0:
                glam_ids.append(cid)
                if len(glam_ids) >= 4:
                    break
    st.glam_len = len(glam_ids)
    for gi, gcid in enumerate(glam_ids):
        st.glam_ids[gi] = gcid

    sorted_deck_sig = 0
    for idx_d, ent_d in enumerate(sorted(deck_entries)):
        sorted_deck_sig = ((sorted_deck_sig * 131_542_391) ^ (ent_d + idx_d * 31 + 1)) & 0xFFFF_FFFF_FFFF_FFFF
    seed = (
        (act * 1_000_003)
        ^ (floor * 9_176)
        ^ (boss_id * 7_919)
        ^ (len(deck_entries) * 5_381)
        ^ sorted_deck_sig
    ) & 0xFFFF_FFFF_FFFF_FFFF
    if seed == 0:
        seed = 1
    return st, deck_entries, seed


def _clone_rust_macro_state(
    bundle: dict[str, Any],
    base: Any,
    deck_entries: list[int],
    hp_override: int | None = None,
    max_hp_override: int | None = None,
    relics_override: tuple[int, int, int, int] | list[int] | None = None,
    potions_override: list[int] | None = None,
) -> Any:
    MacroEvalState = bundle["MacroEvalState"]
    max_pile = bundle["MAX_PILE"]
    max_potions = bundle["MAX_POTIONS"]
    st = MacroEvalState()
    if relics_override is not None:
        for i in range(4):
            st.relics[i] = int(relics_override[i])
    else:
        for i in range(4):
            st.relics[i] = base.relics[i]
    eff_max_hp = base.max_hp if max_hp_override is None else max(1, min(32767, int(max_hp_override)))
    st.max_hp = eff_max_hp
    st.hp = (
        min(eff_max_hp, base.hp)
        if hp_override is None
        else max(0, min(eff_max_hp, int(hp_override)))
    )
    st.act = base.act
    st.floor = base.floor
    st.ascension = base.ascension
    st.boss_id = base.boss_id
    if potions_override is not None:
        p_lim = min(len(potions_override), max_potions)
        st.num_potions = p_lim
        for i in range(p_lim):
            st.potions[i] = int(potions_override[i])
        for i in range(p_lim, max_potions):
            st.potions[i] = 0
    else:
        st.num_potions = base.num_potions
        for i in range(max_potions):
            st.potions[i] = base.potions[i]
    lim = min(len(deck_entries), max_pile)
    for i in range(lim):
        st.deck[i] = deck_entries[i]
    st.deck_len = lim
    st.potion_slots = base.potion_slots
    st.shop_choices_rem = base.shop_choices_rem
    st.glam_len = base.glam_len
    for gi in range(4):
        st.glam_ids[gi] = base.glam_ids[gi]
    return st


def _rust_macro_heur_weight() -> float:
    if os.environ.get("STS2_RUST_MACRO_HEUR_WEIGHT", "").strip():
        return _env_float("STS2_RUST_MACRO_HEUR_WEIGHT", 1.0)
    return _env_float("STS2_RUST_MACRO_WEIGHT", 1.0)

def _choose_card_reward_with_rust_macro_mcts(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    can_skip: bool,
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[bool, int | None]:
    """Evaluate `[deck + c0, deck + c1, ..., deck (skip)]` via online Rust CRN rollouts."""
    bundle = _get_rust_macro_sim()
    if bundle is None or not cards:
        return False, None
    try:
        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return False, None
        cand_entries: list[int] = []
        for c in cards:
            ent = _encode_rust_macro_card(bundle, c)
            if ent == 0:
                # Unmodeled colorless/event card -> fall back to heuristic safely
                return False, None
            cand_entries.append(ent)

        max_pile = bundle["MAX_PILE"]
        cands = []
        for ent in cand_entries:
            d = deck_entries + [ent] if len(deck_entries) < max_pile else list(deck_entries)
            cands.append(_clone_rust_macro_state(bundle, base, d))
        if can_skip:
            cands.append(_clone_rust_macro_state(bundle, base, deck_entries))

        rollouts = _rust_macro_rollouts("STS2_RUST_MACRO_ROLLOUTS", 256)
        scores = bundle["sim"].eval_macro_candidates(
            cands,
            num_rollouts=rollouts,
            base_seed=seed,
            card_deltas=bundle["card_deltas"],
        )
        if len(scores) != len(cands):
            return False, None

        heur_w = _rust_macro_heur_weight()
        ctx = state.get("context") or {}
        act = int(ctx.get("act") or state.get("act") or 1)
        floor = int(ctx.get("floor") or state.get("floor") or 1)
        boss_key = _canonical_boss_key(ctx)
        boss_w = (
            float(os.environ.get("STS2_BOSS_BONUS_MCTS_W", "0.8"))
            if act >= 3
            else (0.5 if act == 2 else (0.6 if _phase5_macro_enabled() else 0.0))
        )
        if heur_w > 0.0 or (boss_w != 0.0 and boss_key):
            player = state.get("player") or {}
            deck = player.get("deck") or []
            deck_stats = _analyze_deck(deck, info_fn)
            deck_size = int(player.get("deck_size") or deck_stats["deck_size"])
            deck_stats["deck_size"] = deck_size
            relic_names = {
                str(r.get("name") or "").lower()
                for r in (player.get("relics") or [])
                if isinstance(r, dict)
            }
            threshold = _skip_threshold_for_deck(deck_size, act, deck_stats)
            power_count = int(deck_stats.get("powers") or 0)
            core_scaling_count = int(deck_stats.get("core_scaling") or 0)
            orb_slot_count = int(deck_stats.get("orb_slots") or 0)

            combined = list(scores)
            for i, card in enumerate(cards):
                info = _safe_card_info(card, info_fn)
                boss_b = (
                    _boss_card_bonus(boss_key, card, info, deck_stats=deck_stats, act=act, floor=floor)
                    if (boss_w != 0.0 and boss_key)
                    else 0.0
                )
                if heur_w > 0.0:
                    sc = _score_card_for_deck(
                        card, info, deck_stats, act, floor, relic_names, boss_key=boss_key
                    )
                    cid = _normalize_id(card)
                    tier = float(info.get("tier") or 4.0)
                    effective_base_tier = (
                        tier
                        + (0.6 if card.get("upgraded") else 0.0)
                        + (0.4 if card.get("enchantment") else 0.0)
                    )
                    orb = info.get("orb_channel")
                    role = str(info.get("role") or "").lower()
                    cost = _effective_card_cost(card)
                    existing = deck_stats["copies"].get(cid, 0)
                    max_copies = int(info.get("max_copies") if info.get("max_copies") is not None else 2)
                    is_frost_card = orb == "Frost" or "frost" in role
                    perm_focus = _is_focus_card(card, info)
                    is_never_skip = (
                        cid in _NEVER_SKIP_S_TIER_IDS
                        and existing < max_copies
                        and not (cid in _STRICT_SINGLETON_SETUP_IDS and existing > 0)
                    ) or (
                        cid == "HAILSTORM" and existing == 0 and deck_stats["frost"] >= 1
                    ) or (
                        cid in {"COOLHEADED", "HOLOGRAM"}
                        and existing < 2
                        and (deck_stats["frost"] < 3 or deck_stats["draw"] < 3)
                    )
                    needed_core_scaling = (
                        cid in _CORE_SCALING_IDS
                        and (power_count < 2 or core_scaling_count < 3)
                        and existing == 0
                    )
                    needed_frost = is_frost_card and deck_stats["frost"] < 3 and cost <= 2
                    card_threshold = threshold
                    if is_never_skip or perm_focus:
                        card_threshold -= 1.4
                    elif deck_size <= 17:
                        if needed_core_scaling:
                            card_threshold -= 1.1
                        elif needed_frost:
                            card_threshold -= 0.85
                    elif deck_size < 21 and (needed_core_scaling or needed_frost):
                        card_threshold -= 0.7
                    combined[i] = scores[i] + heur_w * (sc - card_threshold) + boss_w * boss_b
                else:
                    combined[i] = scores[i] + boss_w * boss_b
            scores = combined
        real_deck_bonuses = (
            _score_card_reward_with_real_deck_net(state, cards)
            if _use_real_deck_net_enabled()
            else None
        )
        if real_deck_bonuses is not None:
            scores = list(scores)
            for i, bonus in enumerate(real_deck_bonuses):
                scores[i] += bonus
        macro_v2_bonuses = (
            _score_card_reward_with_macro_value_v2(state, cards)
            if _use_macro_value_v2_enabled()
            else None
        )
        if macro_v2_bonuses is not None:
            scores = list(scores)
            for i, bonus in enumerate(macro_v2_bonuses):
                scores[i] += bonus
        best_pos = max(range(len(scores)), key=lambda i: scores[i])
        if can_skip and best_pos == len(cards):
            return True, None
        return True, int(cards[best_pos].get("index", best_pos))
    except Exception:
        return False, None


def _choose_rest_site_with_rust_macro_mcts(
    state: dict[str, Any],
    heal_opt: dict[str, Any] | None,
    smith_opt: dict[str, Any] | None,
    upgradable: list[dict[str, Any]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> int | None:
    """Evaluate `[HEAL (+30% max_hp), SMITH (best card upgraded)]` via 192 CRN full-run rollouts."""
    if heal_opt is None or smith_opt is None:
        return None
    bundle = _get_rust_macro_sim()
    if bundle is None:
        return None
    try:
        player = state.get("player") or {}
        hp = int(player.get("hp") or 1)
        max_hp = max(1, int(player.get("max_hp") or 1))
        hp_ratio = hp / max_hp
        if not upgradable:
            return int(heal_opt["index"])
        if hp >= max_hp:
            return int(smith_opt["index"])

        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return None

        relics = player.get("relics") or []
        has_regal_pillow = any(
            "regal pillow" in str(r.get("name") or "").lower()
            or "regal_pillow" in str(r.get("id") or "").lower()
            for r in relics
            if isinstance(r, dict)
        )
        heal_amt = max(1, int(max_hp * 0.30)) + (15 if has_regal_pillow else 0)
        hp_after_heal = min(max_hp, hp + heal_amt)
        cand_heal = _clone_rust_macro_state(bundle, base, deck_entries, hp_override=hp_after_heal)

        deck = player.get("deck") or []
        deck_stats = _analyze_deck(deck, info_fn)
        ranked_upg = sorted(
            upgradable,
            key=lambda c: _score_upgrade_candidate(c, _safe_card_info(c, info_fn), deck_stats),
            reverse=True,
        )
        mask = bundle["PILE_ID_MASK"]
        upg_bit = bundle["PILE_UPGRADED_BIT"]
        smith_deck = None
        smith_card_chosen: dict[str, Any] | None = None
        for c in ranked_upg:
            ent = _encode_rust_macro_card(bundle, c, upgraded_override=False)
            if ent == 0:
                continue
            cid = ent & mask
            for di, de in enumerate(deck_entries):
                if (de & mask) == cid and (de & upg_bit) == 0:
                    smith_deck = list(deck_entries)
                    smith_deck[di] = de | upg_bit
                    smith_card_chosen = c
                    break
            if smith_deck is not None:
                break
        if smith_deck is None or smith_card_chosen is None:
            return None

        cand_smith = _clone_rust_macro_state(bundle, base, smith_deck, hp_override=hp)
        rollouts = _rust_macro_rollouts("STS2_RUST_MACRO_REST_ROLLOUTS", 192)
        scores = list(
            bundle["sim"].eval_macro_candidates(
                [cand_heal, cand_smith],
                num_rollouts=rollouts,
                base_seed=seed,
                card_deltas=bundle["card_deltas"],
            )
        )
        if len(scores) != 2:
            return None
        p4_macro = _phase4_macro_enabled()
        p5_macro = _phase5_macro_enabled()
        p45_macro = p4_macro or p5_macro
        v2_smith_strongly_favored = False
        v2_w_eff = 1.0
        if _use_macro_value_v2_enabled():
            v2_rest = _score_rest_site_with_macro_value_v2(state, hp_after_heal, smith_card_chosen)
            if v2_rest is not None:
                scores[0] += v2_rest[0]
                scores[1] += v2_rest[1]
                v2_w = max(1.0, abs(_macro_value_v2_weight()))
                v2_w_eff = v2_w
                if p45_macro:
                    if (v2_rest[1] - v2_rest[0]) > 0.08 * v2_w:
                        v2_smith_strongly_favored = True
                else:
                    if (v2_rest[1] - v2_rest[0]) > 0.04 * v2_w:
                        v2_smith_strongly_favored = True
        # Low-HP boss safety guard: when critically low (<45% HP) and rollout scores are
        # essentially tied (e.g. both die to Boss in fast-combat), always HEAL.
        if hp_ratio < 0.45 and abs(scores[0] - scores[1]) < 0.35:
            return int(heal_opt["index"])
        # Boss-calibrated Act 1 / Act 2 / Act 3 HP preservation guards:
        ctx = state.get("context") or {}
        act = int(ctx.get("act") or state.get("act") or 1)
        boss_key = _canonical_boss_key(ctx)
        if act == 3:
            if p45_macro:
                aeon_hp_guard = 0.94 if os.environ.get("STS2_REST_AEON_HP94", "0").strip().lower() in ("1", "true", "yes", "on") else 0.88
                allow_v2_override = v2_smith_strongly_favored and hp_ratio >= (0.92 if boss_key == "aeonglass" and aeon_hp_guard > 0.90 else 0.85)
                act3_margin = 5.5 + 0.08 * v2_w_eff
                if not allow_v2_override:
                    if boss_key == "aeonglass" and hp_ratio < aeon_hp_guard and (scores[1] - scores[0]) < act3_margin:
                        return int(heal_opt["index"])
                    if boss_key in ("queen", "test_subject") and hp_ratio < 0.84 and (scores[1] - scores[0]) < act3_margin:
                        return int(heal_opt["index"])
                    if hp_ratio < 0.84 and (scores[1] - scores[0]) < act3_margin:
                        return int(heal_opt["index"])
            else:
                if not v2_smith_strongly_favored:
                    if boss_key == "aeonglass" and hp_ratio < 0.80 and (scores[1] - scores[0]) < 5.5:
                        return int(heal_opt["index"])
                    if boss_key in ("queen", "test_subject") and hp_ratio < 0.76 and (scores[1] - scores[0]) < 5.5:
                        return int(heal_opt["index"])
                    if hp_ratio < 0.76 and (scores[1] - scores[0]) < 5.5:
                        return int(heal_opt["index"])
        elif act == 2:
            if p45_macro:
                allow_v2_override = v2_smith_strongly_favored and hp_ratio >= 0.72
                act2_margin = 5.0 + 0.08 * v2_w_eff
                if (
                    not allow_v2_override
                    and boss_key in ("kaiser_crab", "the_insatiable")
                    and hp_ratio < 0.78
                    and (scores[1] - scores[0]) < act2_margin
                ):
                    return int(heal_opt["index"])
            else:
                if boss_key in ("kaiser_crab", "the_insatiable") and hp_ratio < 0.72 and (scores[1] - scores[0]) < 5.0:
                    return int(heal_opt["index"])
        elif act == 1:
            has_s_tier_smith = (
                smith_card_chosen is not None
                and (
                    _normalize_id(smith_card_chosen) in {
                        "DEFRAGMENT", "BIASED_COGNITION", "LOOP", "GLACIER",
                        "COOLANT", "VOLTAIC", "SHATTER", "HAILSTORM", "THUNDER",
                        "NULL", "DARKNESS", "SIGNAL_BOOST", "COOLHEADED", "ZAP",
                    }
                    or float(_safe_card_info(smith_card_chosen, info_fn).get("upgrade_priority") or 0.0) >= 8.0
                )
            )
            if p5_macro:
                act1_margin = 4.5 + 0.08 * v2_w_eff
                if boss_key == "waterfall_giant" and hp_ratio < 0.72 and (scores[1] - scores[0]) < act1_margin:
                    return int(heal_opt["index"])
                if boss_key in ("lagavulin_matriarch", "soul_fysh") and hp_ratio < 0.62 and (scores[1] - scores[0]) < (4.0 + 0.08 * v2_w_eff):
                    return int(heal_opt["index"])
                if (
                    boss_key not in ("waterfall_giant", "lagavulin_matriarch", "soul_fysh")
                    and hp_ratio < (0.58 if has_s_tier_smith else 0.65)
                    and (scores[1] - scores[0]) < (3.5 + 0.08 * v2_w_eff)
                ):
                    return int(heal_opt["index"])
            else:
                if boss_key == "waterfall_giant" and hp_ratio < 0.65 and (scores[1] - scores[0]) < 3.5:
                    return int(heal_opt["index"])
        return int(heal_opt["index"]) if scores[0] >= scores[1] else int(smith_opt["index"])
    except Exception:
        return None

def _choose_card_select_upgrade_with_rust_macro_mcts(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    scored: list[tuple[float, int]],
    min_select: int,
    max_select: int,
) -> list[int] | None:
    """Evaluate top-6 distinct heuristic upgrade candidates via 128 CRN full-run rollouts."""
    bundle = _get_rust_macro_sim()
    if bundle is None or len(scored) < 2:
        return None
    try:
        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return None
        mask = bundle["PILE_ID_MASK"]
        upg_bit = bundle["PILE_UPGRADED_BIT"]

        seen_cids: set[int] = set()
        used_deck_indices: set[int] = set()
        top_pos: list[int] = []
        top_heur: list[float] = []
        cands = []
        cand_cap = max(6, max_select + 2) if max_select > 1 else 6
        for sc, pos in scored:
            if sc <= 0.0 and len(top_pos) >= max(1, min_select):
                break
            ent = _encode_rust_macro_card(bundle, cards[pos], upgraded_override=False)
            if ent == 0:
                continue
            cid = ent & mask
            if max_select <= 1 and cid in seen_cids:
                continue
            match_di = None
            for di, de in enumerate(deck_entries):
                if (de & mask) == cid and (de & upg_bit) == 0 and di not in used_deck_indices:
                    match_di = di
                    break
            if match_di is None:
                continue
            if max_select <= 1:
                seen_cids.add(cid)
            else:
                used_deck_indices.add(match_di)
            d = list(deck_entries)
            d[match_di] = d[match_di] | upg_bit
            cands.append(_clone_rust_macro_state(bundle, base, d))
            top_pos.append(pos)
            top_heur.append(sc)
            if len(top_pos) >= cand_cap:
                break
        if len(cands) < 2:
            return None

        rollouts = _rust_macro_rollouts("STS2_RUST_MACRO_ROLLOUTS", 256)
        scores = bundle["sim"].eval_macro_candidates(
            cands,
            num_rollouts=rollouts,
            base_seed=seed,
            card_deltas=bundle["card_deltas"],
        )
        if len(scores) != len(cands):
            return None
        heur_w = _rust_macro_heur_weight()
        if heur_w > 0.0:
            scores = [scores[i] + 0.05 * heur_w * top_heur[i] for i in range(len(scores))]
        if _use_macro_value_v2_enabled():
            v2_upg = _score_upgrade_candidates_with_macro_value_v2(state, cards, top_pos)
            if v2_upg is not None and len(v2_upg) == len(scores):
                scores = [scores[i] + v2_upg[i] for i in range(len(scores))]
        ranked = [top_pos[i] for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)]
        if max_select == 1:
            return [ranked[0]]
        chosen = ranked[:max_select]
        if len(chosen) < min_select:
            for _, pos in scored:
                if pos not in chosen:
                    chosen.append(pos)
                    if len(chosen) >= min_select:
                        break
        return chosen
    except Exception:
        return None


def _choose_card_select_remove_with_rust_macro_mcts(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    scored: list[tuple[float, int]],
    min_select: int,
    max_select: int,
) -> list[int] | None:
    """Evaluate top-6 distinct heuristic removal candidates via 128 CRN full-run rollouts."""
    bundle = _get_rust_macro_sim()
    if bundle is None or not scored:
        return None
    try:
        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return None

        # Multi-card removal (min_select > 1): NEVER cap duplicate Curses/Strikes/Defends to 1 via seen_entries!
        # Greedily peel removable Curses (ranked by _bane_harm_score), then duplicate Strikes, then duplicate Defends
        # FIRST to fill slots; ONLY run MCTS on remaining slots if min_select exceeds available Curses+Strikes+Defends.
        pre_chosen: list[int] = []
        rem_deck = list(deck_entries)
        rem_scored = list(scored)
        rem_min = min_select
        rem_max = max_select
        if min_select > 1:
            junk_items = [(sc, pos) for sc, pos in scored if sc >= 250.0]
            peel_n = min(len(junk_items), min_select)
            if peel_n > 0:
                peeled_set: set[int] = set()
                for _, pos in junk_items[:peel_n]:
                    pre_chosen.append(pos)
                    peeled_set.add(pos)
                    ent = _encode_rust_macro_card(bundle, cards[pos])
                    if ent != 0:
                        for di, de in enumerate(rem_deck):
                            if de == ent:
                                rem_deck = rem_deck[:di] + rem_deck[di + 1 :]
                                break
                rem_min = min_select - len(pre_chosen)
                rem_max = max_select - len(pre_chosen)
                rem_scored = [(sc, pos) for sc, pos in scored if pos not in peeled_set]
                if rem_min == 0:
                    # Optional extras beyond min_select: only peel additional Curses/Strikes
                    for sc, pos in rem_scored:
                        if len(pre_chosen) >= max_select:
                            break
                        if sc >= 450.0:
                            pre_chosen.append(pos)
                    return pre_chosen

        if not rem_scored or not rem_deck:
            return pre_chosen if len(pre_chosen) >= min_select else None

        # Never keep a Curse when removable, and never remove core engine cards when Strikes/Defends exist
        top_sc = rem_scored[0][0]
        if top_sc >= 800.0:
            min_cand_sc = 800.0
        elif top_sc >= 250.0:
            min_cand_sc = 150.0
        else:
            min_cand_sc = float("-inf")

        seen_entries: set[int] = set()
        top_pos: list[int] = []
        top_heur: list[float] = []
        cands = []
        for sc, pos in rem_scored:
            if sc < min_cand_sc and len(top_pos) >= max(1, rem_min):
                break
            ent = _encode_rust_macro_card(bundle, cards[pos])
            if ent == 0 or (rem_min <= 1 and ent in seen_entries):
                continue
            match_di = None
            for di, de in enumerate(rem_deck):
                if de == ent:
                    match_di = di
                    break
            if match_di is None:
                continue
            if rem_min <= 1:
                seen_entries.add(ent)
            d = rem_deck[:match_di] + rem_deck[match_di + 1 :]
            cands.append(_clone_rust_macro_state(bundle, base, d))
            top_pos.append(pos)
            top_heur.append(sc)
            if len(top_pos) >= max(6, rem_min + 2):
                break

        include_skip = rem_min == 0 or rem_max > rem_min
        if include_skip:
            cands.append(_clone_rust_macro_state(bundle, base, rem_deck))
        if len(cands) < 2:
            if pre_chosen:
                chosen = list(pre_chosen)
                for _, pos in rem_scored:
                    if pos not in chosen:
                        chosen.append(pos)
                        if len(chosen) >= min_select:
                            break
                return chosen
            return None
        rollouts = _rust_macro_rollouts("STS2_RUST_MACRO_ROLLOUTS", 256)
        scores = list(
            bundle["sim"].eval_macro_candidates(
                cands,
                num_rollouts=rollouts,
                base_seed=seed,
                card_deltas=bundle["card_deltas"],
            )
        )
        if len(scores) != len(cands):
            return None
        rem_count = len(top_pos)
        heur_w = max(0.5, _rust_macro_heur_weight())
        if rem_count > 0:
            mean_heur = sum(top_heur) / rem_count
            for i in range(rem_count):
                scores[i] += 0.08 * heur_w * (top_heur[i] - mean_heur)
        if _use_macro_value_v2_enabled():
            v2_rem = _score_remove_candidates_with_macro_value_v2(state, cards, top_pos, include_skip)
            if v2_rem is not None and len(v2_rem) == len(scores):
                scores = [scores[i] + v2_rem[i] for i in range(len(scores))]

        skip_score = scores[-1] if include_skip else float("-inf")
        ranked_idx = sorted(range(rem_count), key=lambda i: scores[i], reverse=True)

        if rem_min == 0:
            chosen = list(pre_chosen) + [top_pos[i] for i in ranked_idx[:rem_max] if scores[i] > skip_score]
            return chosen

        chosen = list(pre_chosen) + [top_pos[i] for i in ranked_idx[:rem_min]]
        for i in ranked_idx[rem_min:rem_max]:
            if scores[i] > skip_score:
                chosen.append(top_pos[i])
        if len(chosen) < min_select:
            for _, pos in scored:
                if pos not in chosen:
                    chosen.append(pos)
                    if len(chosen) >= min_select:
                        break
        return chosen
    except Exception:
        return None

_RUST_SIMULATED_ANCIENT_RELICS: frozenset[str] = frozenset({
    "JEWELED_MASK",
    "ECTOPLASM",
    "RUNIC_PYRAMID",
    "BLESSED_ANTLER",
    "PAELS_BLOOD",
    "DIAMOND_DIADEM",
    "VERY_HOT_COCOA",
    "TOUCH_OF_OROBAS",
    "PHILOSOPHERS_STONE",
    "PUMPKIN_CANDLE",
    "YUMMY_COOKIE",
    "ALCHEMICAL_COFFER",
    "SAI",
    "PAELS_LEGION",
    "PAELS_FLESH",
    "PAELS_TEARS",
    "LOOMING_FRUIT",
    "PRISMATIC_GEM",
    "CALLING_BELL",
    "SOZU",
    "SEA_GLASS",
    "SERE_TALON",
    "SIGNET_RING",
    # Modeled via immediate pickup deck/potion mutations below:
    "EMPTY_CAGE",
    "SAND_CASTLE",
    "PANDORAS_BOX",
    "ASTROLABE",
})

_ANCIENT_EVENT_NAMES: tuple[str, ...] = (
    "darv",
    "nonupeipe",
    "orobas",
    "pael",
    "tanx",
    "tezcatara",
    "vakuu",
)


def _relic_bitset_has(words: list[int], rid: int) -> bool:
    return 0 <= rid < 256 and bool((words[rid >> 6] >> (rid & 63)) & 1)


def _relic_bitset_add(words: list[int], rid: int) -> None:
    if 0 <= rid < 256:
        words[rid >> 6] |= 1 << (rid & 63)


def _relic_bitset_remove(words: list[int], rid: int) -> None:
    if 0 <= rid < 256:
        words[rid >> 6] &= ~(1 << (rid & 63))


def _choose_neow_with_rust_macro_mcts(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    top_combos: list[tuple[float, tuple[int, ...]]],
) -> tuple[int, ...] | None:
    """Evaluate top-10 heuristic Neow 3-of-10 combos via 128 CRN full-run Rust rollouts."""
    bundle = _get_rust_macro_sim()
    if bundle is None or len(top_combos) < 2:
        return None
    try:
        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return None
        max_pile = bundle["MAX_PILE"]
        combos_slice = top_combos[:10]

        encoded_pool: dict[int, int] = {}
        for _, combo in combos_slice:
            for idx in combo:
                if idx not in encoded_pool:
                    ent = _encode_rust_macro_card(bundle, cards[idx])
                    if ent == 0:
                        return None
                    encoded_pool[idx] = ent

        cands = []
        for _, combo in combos_slice:
            d = list(deck_entries)
            for idx in combo:
                if len(d) < max_pile:
                    d.append(encoded_pool[idx])
            cands.append(_clone_rust_macro_state(bundle, base, d))

        rollouts = _rust_macro_rollouts(
            "STS2_RUST_MACRO_NEOW_ROLLOUTS",
            _rust_macro_rollouts("STS2_RUST_MACRO_ROLLOUTS", 256),
        )
        scores = bundle["sim"].eval_macro_candidates(
            cands,
            num_rollouts=rollouts,
            base_seed=seed,
            card_deltas=bundle["card_deltas"],
        )
        if len(scores) != len(cands):
            return None

        heur_w = _rust_macro_heur_weight()
        neow_mcts_w = _env_float("STS2_RUST_MACRO_NEOW_WEIGHT", 0.20)
        mean_score = sum(scores) / len(scores)
        best_heur = combos_slice[0][0]
        v2_neow = (
            _score_neow_combos_with_macro_value_v2(state, cards, [c for _, c in combos_slice])
            if _use_macro_value_v2_enabled()
            else None
        )
        best_i = max(
            range(len(scores)),
            key=lambda i: (
                neow_mcts_w * (scores[i] - mean_score)
                + heur_w * (combos_slice[i][0] - best_heur)
                + (v2_neow[i] if v2_neow is not None else 0.0)
            ),
        )
        return combos_slice[best_i][1]
    except Exception:
        return None


def _extract_event_option_relic_key(option: dict[str, Any]) -> str:
    rel = option.get("relic")
    if isinstance(rel, dict):
        for field in ("id", "name"):
            val = rel.get(field)
            if val:
                raw = str(val).strip()
                if raw.upper().startswith("RELIC."):
                    raw = raw[6:]
                return re.sub(r"[^a-z0-9]+", "_", raw.lower().replace("'", "").replace("\u2019", "")).strip("_").upper()
    elif isinstance(rel, str) and rel.strip():
        raw = rel.strip()
        if raw.upper().startswith("RELIC."):
            raw = raw[6:]
        return re.sub(r"[^a-z0-9]+", "_", raw.lower().replace("'", "").replace("\u2019", "")).strip("_").upper()

    text_key = str(option.get("text_key") or "").strip()
    if text_key:
        return text_key.split(".")[-1].strip().upper()
    title = str(option.get("title") or "").strip()
    if " / " in title:
        title = title.split(" / ", 1)[0].strip()
    return re.sub(r"[^a-z0-9]+", "_", title.lower().replace("'", "").replace("\u2019", "")).strip("_").upper()



_EVT_CARD_BOON_DESC_RE = re.compile(
    r"(?:obtain|add|gain)\s+(?:1\s+|a\s+|an\s+)?(?:\[gold\])?([A-Za-z][A-Za-z '\-]{2,28}?)(\+)?(?:\[/gold\])?(?:\s+to\s+your|\s+into|\.|,|$)",
    re.IGNORECASE,
)


def _extract_event_option_card_boon(
    sim: Any,
    option: dict[str, Any],
    key: str,
    injury_id: int = 0,
) -> tuple[int, bool]:
    """Detect a card boon granted by an Ancient/Event option (when `relic_id == -1`)."""
    raw_title = str(option.get("title") or "").strip()
    if " / " in raw_title:
        raw_title = raw_title.split(" / ", 1)[0].strip()
    desc = str(option.get("description") or "").strip()
    desc_low = desc.lower()
    upgraded = raw_title.endswith("+") or ("upgraded" in desc_low and "unupgraded" not in desc_low)

    def _try_cid(raw_name: str) -> int:
        nm = str(raw_name or "").strip().rstrip("+").strip()
        if not nm:
            return 0
        if nm.upper().startswith("CARD."):
            nm = nm[5:]
        cid = int(sim.card_id(nm) or 0)
        if cid <= 0 or (injury_id > 0 and cid == injury_id):
            return 0
        nm_low = nm.lower()
        if any(bad in nm_low for bad in ("curse", "injury", "writhe", "decay", "normality", "wound", "dazed", "burn", "slimed", "soot", "folly", "regret", "doubt", "shame", "clumsy", "parasite", "pain")):
            return 0
        return cid

    opt_card = option.get("card")
    if isinstance(opt_card, dict):
        c_upg = bool(opt_card.get("upgraded")) or upgraded
        for fld in ("id", "name"):
            cid = _try_cid(str(opt_card.get(fld) or ""))
            if cid > 0:
                return (cid, c_upg)
    elif isinstance(opt_card, str) and opt_card.strip():
        c_upg = opt_card.strip().endswith("+") or upgraded
        cid = _try_cid(opt_card)
        if cid > 0:
            return (cid, c_upg)

    if key:
        cid = _try_cid(key)
        if cid > 0:
            return (cid, upgraded)
    if raw_title:
        cid = _try_cid(raw_title)
        if cid > 0:
            return (cid, upgraded)
    if desc:
        for m in _EVT_CARD_BOON_DESC_RE.finditer(desc):
            cand_nm = m.group(1).strip()
            cid = _try_cid(cand_nm)
            if cid > 0:
                return (cid, bool(m.group(2)) or upgraded)
    return (0, False)

def _apply_rust_macro_upgrade_top_n(
    bundle: dict[str, Any],
    deck_entries: list[int],
    player_deck: list[dict[str, Any]],
    deck_stats: dict[str, Any],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
    count: int,
    skip_first: int = 0,
) -> list[int]:
    mask = bundle["PILE_ID_MASK"]
    upg_bit = bundle["PILE_UPGRADED_BIT"]
    ranked: list[tuple[float, int]] = []
    for c in player_deck:
        if not isinstance(c, dict) or c.get("upgraded"):
            continue
        if c.get("after_upgrade") is None and ("after_upgrade" in c or _is_curse_or_status(c)):
            continue
        ent = _encode_rust_macro_card(bundle, c, upgraded_override=False)
        if ent == 0:
            continue
        ranked.append((_score_upgrade_candidate(c, _safe_card_info(c, info_fn), deck_stats), ent & mask))
    ranked.sort(key=lambda x: x[0], reverse=True)
    d = list(deck_entries)
    upgraded = 0
    for _, cid in ranked[skip_first:]:
        for di, de in enumerate(d):
            if (de & mask) == cid and (de & upg_bit) == 0:
                d[di] = de | upg_bit
                upgraded += 1
                break
        if upgraded >= count:
            break
    return d


def _apply_rust_macro_remove_worst_n(
    bundle: dict[str, Any],
    deck_entries: list[int],
    player_deck: list[dict[str, Any]],
    deck_stats: dict[str, Any],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
    count: int,
    allow_curses: bool = True,
) -> list[int]:
    ranked: list[tuple[float, int]] = []
    for c in player_deck:
        if not isinstance(c, dict):
            continue
        cid_norm = _normalize_id(c)
        if cid_norm in {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE"}:
            continue
        if not allow_curses and _is_curse_or_status(c):
            continue
        ent = _encode_rust_macro_card(bundle, c)
        if ent == 0:
            continue
        ranked.append((_score_removal_candidate(c, _safe_card_info(c, info_fn), deck_stats), ent))
    ranked.sort(key=lambda x: x[0], reverse=True)
    d = list(deck_entries)
    removed = 0
    for _, ent in ranked:
        for di, de in enumerate(d):
            if de == ent:
                d.pop(di)
                removed += 1
                break
        if removed >= count:
            break
    return d


def _choose_event_option_with_rust_macro_mcts(
    state: dict[str, Any],
    unlocked: list[dict[str, Any]],
    event_name: str,
    heur_scores: list[float],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> int | None:
    """Evaluate Act 2 & Act 3 Ancient relic options via 128 CRN full-run Rust rollouts."""
    bundle = _get_rust_macro_sim()
    if bundle is None or len(unlocked) < 2:
        return None
    try:
        sim = bundle["sim"]
        event_low = event_name.lower()
        is_named_ancient = any(anc in event_low for anc in _ANCIENT_EVENT_NAMES)

        injury_id = bundle["injury_id"]
        opt_keys: list[str] = []
        opt_rids: list[int] = []
        opt_cids: list[int] = []
        opt_cupgs: list[bool] = []
        for opt in unlocked:
            key = _extract_event_option_relic_key(opt)
            rid = sim.relic_id(key) if key else -1
            if rid < 0:
                title = str(opt.get("title") or "").strip()
                if " / " in title:
                    title = title.split(" / ", 1)[0].strip()
                if title:
                    rid = sim.relic_id(title)
            cid = 0
            c_upg = False
            if rid < 0:
                cid, c_upg = _extract_event_option_card_boon(sim, opt, key, injury_id)
            opt_keys.append(key)
            opt_rids.append(rid)
            opt_cids.append(cid)
            opt_cupgs.append(c_upg)

        valid_opts = sum(1 for r, c in zip(opt_rids, opt_cids) if r >= 0 or c > 0)
        if not is_named_ancient and valid_opts < 2:
            return None
        if valid_opts == 0:
            return None
        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return None

        player = state.get("player") or {}
        player_deck = player.get("deck") or []
        deck_stats = _analyze_deck(player_deck, info_fn)
        max_pile = bundle["MAX_PILE"]
        max_potions = bundle["MAX_POTIONS"]
        upg_bit = bundle["PILE_UPGRADED_BIT"]
        injury_id = bundle["injury_id"]
        base_relics = [int(base.relics[i]) for i in range(4)]
        base_potions = [int(base.potions[i]) for i in range(int(base.num_potions))]

        cracked_core_rid = sim.relic_id("CRACKED_CORE")
        infused_core_rid = sim.relic_id("INFUSED_CORE")
        rep_relic_ids = [
            r for r in (
                sim.relic_id("LANTERN"),
                sim.relic_id("ANCHOR"),
                sim.relic_id("ORICHALCUM"),
                sim.relic_id("BAG_OF_PREPARATION"),
                sim.relic_id("ODDLY_SMOOTH_STONE"),
            )
            if r >= 0
        ]
        rep_pot_ids = [
            p for p in (sim.potion_id_cached("FOCUS_POTION"), sim.potion_id_cached("BLOCK_POTION"))
            if p > 0
        ]
        rep_transform_cids = [
            c for c in (sim.card_id(nm) for nm in _BLITZ_V2_TRANSFORM_CARDS) if c > 0
        ]

        cands = []
        modeled_flags: list[bool] = []
        for key, rid, cid, c_upg in zip(opt_keys, opt_rids, opt_cids, opt_cupgs):
            cand_relics = list(base_relics)
            cand_deck = list(deck_entries)
            cand_hp = int(base.hp)
            cand_max_hp = int(base.max_hp)
            cand_potions = list(base_potions)
            is_modeled = key in _RUST_SIMULATED_ANCIENT_RELICS and rid >= 0

            if rid >= 0:
                _relic_bitset_add(cand_relics, rid)
            elif cid > 0 and len(cand_deck) < max_pile:
                cand_deck.append(cid | (upg_bit if c_upg else 0))
                is_modeled = True
            if key == "TOUCH_OF_OROBAS":
                if cracked_core_rid >= 0 and infused_core_rid >= 0 and _relic_bitset_has(cand_relics, cracked_core_rid):
                    _relic_bitset_remove(cand_relics, cracked_core_rid)
                    _relic_bitset_add(cand_relics, infused_core_rid)
            elif key == "LOOMING_FRUIT":
                cand_max_hp += 31
                cand_hp = min(cand_max_hp, cand_hp + 31)
            elif key == "SERE_TALON":
                cand_max_hp = max(1, cand_max_hp - 9)
                cand_hp = min(cand_hp, cand_max_hp)
            elif key == "EMPTY_CAGE":
                cand_deck = _apply_rust_macro_remove_worst_n(bundle, cand_deck, player_deck, deck_stats, info_fn, 2)
            elif key in ("YUMMY_COOKIE", "SAND_CASTLE"):
                cand_deck = _apply_rust_macro_upgrade_top_n(bundle, cand_deck, player_deck, deck_stats, info_fn, 2)
            elif key == "ALCHEMICAL_COFFER":
                for pid in rep_pot_ids:
                    if len(cand_potions) < max_potions:
                        cand_potions.append(pid)
            elif key == "BLOOD_SOAKED_ROSE":
                if injury_id > 0 and len(cand_deck) < max_pile:
                    cand_deck.append(injury_id)
            elif key == "CALLING_BELL":
                added_r = 0
                for rr in rep_relic_ids:
                    if not _relic_bitset_has(cand_relics, rr):
                        _relic_bitset_add(cand_relics, rr)
                        added_r += 1
                        if added_r >= 2:
                            break
                if injury_id > 0 and len(cand_deck) < max_pile:
                    cand_deck.append(injury_id)
            elif key == "PANDORAS_BOX" and rep_transform_cids:
                strike_id = sim.card_id("STRIKE_DEFECT")
                defend_id = sim.card_id("DEFEND_DEFECT")
                mask = bundle["PILE_ID_MASK"]
                t_i = 0
                for di, de in enumerate(cand_deck):
                    if (de & mask) in (strike_id, defend_id):
                        cand_deck[di] = rep_transform_cids[t_i % len(rep_transform_cids)]
                        t_i += 1
            elif key == "ASTROLABE" and rep_transform_cids:
                strike_id = sim.card_id("STRIKE_DEFECT")
                defend_id = sim.card_id("DEFEND_DEFECT")
                mask = bundle["PILE_ID_MASK"]
                t_i = 0
                for di, de in enumerate(cand_deck):
                    if (de & mask) in (strike_id, defend_id):
                        cand_deck[di] = rep_transform_cids[t_i % len(rep_transform_cids)] | upg_bit
                        t_i += 1
                        if t_i >= 3:
                            break

            cands.append(
                _clone_rust_macro_state(
                    bundle,
                    base,
                    cand_deck,
                    hp_override=cand_hp,
                    max_hp_override=cand_max_hp,
                    relics_override=cand_relics,
                    potions_override=cand_potions,
                )
            )
            modeled_flags.append(is_modeled)

        if not any(modeled_flags):
            return None

        cands.append(_clone_rust_macro_state(bundle, base, deck_entries))
        rollouts = _rust_macro_rollouts(
            "STS2_RUST_MACRO_ANCIENT_ROLLOUTS",
            _rust_macro_rollouts("STS2_RUST_MACRO_ROLLOUTS", 256),
        )
        scores = bundle["sim"].eval_macro_candidates(
            cands,
            num_rollouts=rollouts,
            base_seed=seed,
            card_deltas=bundle["card_deltas"],
        )
        if len(scores) != len(cands):
            return None

        base_score = scores[-1]
        heur_w = _rust_macro_heur_weight()
        v2_event_bonuses = (
            _score_event_options_with_macro_value_v2(state, unlocked, event_name, info_fn)
            if _use_macro_value_v2_enabled()
            else None
        )
        # MCTS scores are on ~200*WR scale (1pp WR ≈ 2.0 pts).
        # Rescale unmodeled Ancient delta imputation and heuristic anchor onto the same 200*WR scale
        # so calibrated high-WR carries (Sai, Crossbow, Pandora's Box) always beat lower-value relics.
        mcts_heur_scale = max(4.0, heur_w * 4.0)
        combined: list[float] = []
        for i in range(len(unlocked)):
            if modeled_flags[i]:
                delta = scores[i] - base_score
            else:
                delta = max(-6.0, min(10.0, (heur_scores[i] - 5.0) * 1.5))
            v2_b = v2_event_bonuses[i] if v2_event_bonuses is not None else 0.0
            combined.append(delta + mcts_heur_scale * (heur_scores[i] - 5.0) + v2_b)

        best_i = max(range(len(unlocked)), key=lambda i: combined[i])
        return int(unlocked[best_i].get("index", best_i))
    except Exception:
        return None


def _score_blitz_shop_with_rust_macro_mcts(
    state: dict[str, Any],
    eligible: list[dict[str, Any]],
    info_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[float] | None:
    """Evaluate available Blitz shop entries via native unbiased Rust CRN rollouts (`sim_eval_blitz_shop`)."""
    del info_fn
    bundle = _get_rust_macro_sim()
    if bundle is None or not eligible:
        return None
    try:
        base, deck_entries, seed = _build_rust_macro_base(bundle, state)
        if not deck_entries:
            return None

        base_state = _clone_rust_macro_state(bundle, base, deck_entries)
        base_state.floor = 4
        raw_choices_rem = state.get("blitz_choices_remaining")
        if raw_choices_rem is not None:
            base_state.shop_choices_rem = max(0, min(255, int(raw_choices_rem)))

        type_to_id: dict[str, int] = bundle["BLITZ_SHOP_ENTRY_TYPE_TO_ID"]
        noop_id: int = bundle["BLITZ_SHOP_ENTRY_NOOP"]
        entry_ids = [
            type_to_id.get(str(entry.get("type") or ""), noop_id)
            for entry in eligible
        ]
        if all(eid == noop_id for eid in entry_ids):
            return None

        # Append NOOP sentinel to measure exact CRN marginal delta vs leaving shop
        eval_ids = entry_ids + [noop_id]
        rollouts = _rust_macro_rollouts(
            "STS2_RUST_SHOP_MCTS_ROLLOUTS",
            _rust_macro_rollouts("STS2_RUST_MACRO_SHOP_ROLLOUTS", 128),
        )
        scores = bundle["sim"].eval_blitz_shop(
            base_state,
            eval_ids,
            num_rollouts=rollouts,
            base_seed=seed,
            card_deltas=bundle["card_deltas"],
        )
        if len(scores) != len(eval_ids):
            return None

        base_score = scores[-1]
        heur_w = max(0.25, _rust_macro_heur_weight())
        shop_ctx = state.get("context") or {}
        shop_act = int(shop_ctx.get("act") or state.get("act") or 1)
        default_shop_w = 0.20 if shop_act <= 1 else 0.35
        if os.environ.get("STS2_RUST_SHOP_MCTS_WEIGHT", "").strip():
            raw_w = _env_float("STS2_RUST_SHOP_MCTS_WEIGHT", default_shop_w)
        else:
            raw_w = _env_float("STS2_RUST_MACRO_SHOP_WEIGHT", default_shop_w)
        shop_w = raw_w / heur_w

        bonuses: list[float] = []
        for i, eid in enumerate(entry_ids):
            if eid == noop_id:
                bonuses.append(0.0)
            else:
                delta = scores[i] - base_score
                bonuses.append(max(-5.0, min(9.0, shop_w * delta)))
        return bonuses
    except Exception:
        return None
# Thread-local trackers so Blitz shop purchases and Ancient event picks inform
# immediate follow-up card_select decisions (Astrolabe, Empty Cage, CardUpgrade, etc.).
_SHOP_CONTEXT = threading.local()
_EVENT_CONTEXT = threading.local()
_FOCUS_KEYWORDS = ("focus",)
_DRAW_KEYWORDS = ("draw ", "draw\n", "seek", "skim", "coolheaded", "compile", "overclock", "reboot", "sweeping beam", "ftl", "scrape", "heatsinks", "machine learning")
_ENERGY_KEYWORDS = ("gain [", "energy", "turbo", "aggregate", "charge battery", "double energy", "fusion", "meteor strike", "plasma", "recycle", "fission")
_ORB_SLOT_KEYWORDS = ("orb slot", "capacitor", "inserter", "runic capacitor")

_STARTER_STRIKE_IDS = {"STRIKE_DEFECT", "CARD.STRIKE_DEFECT", "STRIKE"}
_STARTER_DEFEND_IDS = {"DEFEND_DEFECT", "CARD.DEFEND_DEFECT", "DEFEND"}

_CORE_UPGRADE_BONUS_IDS = {
    "DEFRAGMENT",
    "BIASED_COGNITION",
    "ZAP",
    "DUALCAST",
    "GLACIER",
    "COOLHEADED",
    "BUFFER",
    "SELF_REPAIR",
    "SEEK",
    "HOLOGRAM",
}

_UPGRADE_HIGH_IDS = _CORE_UPGRADE_BONUS_IDS | {
    "CAPACITOR",
    "LOOP",
    "ECHO_FORM",
    "FISSION",
    "DOOM_AND_GLOOM",
    "SWEEPING_BEAM",
    "COLD_SNAP",
    "BALL_LIGHTNING",
    "DARKNESS",
    "GENETIC_ALGORITHM",
    "CORE_SURGE",
    "TURBO",
    "SKIM",
    "CHILL",
    "CHARGE_BATTERY",
    "REINFORCED_BODY",
    "AUTO_SHIELDS",
    "EQUILIBRIUM",
    "BULLSEYE",
    "COMPACT",
    "GLASSWORK",
    "BARRAGE",
    "SPINNER",
    "COOLANT",
    "HAILSTORM",
    "THUNDER",
    "SHATTER",
    "CONSUMING_SHADOW",
    "QUADCAST",
    "TESLA_COIL",
    "SUBROUTINE",
    "SIGNAL_BOOST",
}

# Permanent Focus scaling vs temporary 1-turn Focus (e.g. Hotfix)
_PERMANENT_FOCUS_IDS = {"DEFRAGMENT", "BIASED_COGNITION"}
_PRIME_SCALING_IDS = _PERMANENT_FOCUS_IDS | {"ECHO_FORM", "COOLANT"}
_TEMP_FOCUS_IDS = {"HOTFIX", "FOCUSED_STRIKE", "SYNCHRONIZE"}
# never enter Act 1/2/3 Bosses with 0 scaling. (Excludes conditional power-payoffs
# Signal Boost / Subroutine which are dead draws without 2-3+ existing Powers.)
_CORE_SCALING_IDS = _PERMANENT_FOCUS_IDS | {
    "COOLANT",
    "HAILSTORM",
    "BUFFER",
    "ECHO_FORM",
    "CAPACITOR",
    "LOOP",
    "ELECTRODYNAMICS",
    "FUSION",
    "VOLTAIC",
}

# True S-tier cards we NEVER skip unless we already exceed copy limits
_NEVER_SKIP_S_TIER_IDS = {
    "DEFRAGMENT",
    "BIASED_COGNITION",
    "GLACIER",
    "BUFFER",
    "ECHO_FORM",
    "ELECTRODYNAMICS",
    "LOOP",
    "SEEK",
    "COOLANT",
    "SELF_REPAIR",
    "FUSION",
    "VOLTAIC",
    "COMPACT",
    "APOTHEOSIS",
}

# Status-creating cards that enable Defect's STS2 Status-Creation package
_STATUS_CREATOR_IDS = {
    "BOOST_AWAY",
    "FIGHT_THROUGH",
    "GUNK_UP",
    "OVERCLOCK",
    "TURBO",
}
_STATUS_PAYOFF_IDS = {
    "TRASH_TO_TREASURE",
    "SMOKESTACK",
    "COMPACT",
    "FLAK_CANNON",
    "ITERATION",
    "ROCKET_PUNCH",
}

# Slow setup / power cards where drafting a 2nd copy clogs draws severely
_STRICT_SINGLETON_SETUP_IDS = {
    "LOOP",
    "HOTFIX",
    "STORM",
    "MACHINE_LEARNING",
    "CREATIVE_AI",
    "HELLO_WORLD",
    "SIGNAL_BOOST",
    "SUBROUTINE",
    "CONSUMING_SHADOW",
    "STATIC_DISCHARGE",
    "HEATSINKS",
    "BULK_UP",
}

# Act 1 frontload damage / AoE & Frost / Block survival floor
_ACT1_FRONTLOAD_ATTACK_IDS = {
    "BALL_LIGHTNING",
    "COLD_SNAP",
    "SWEEPING_BEAM",
    "DOOM_AND_GLOOM",
    "SUNDER",
    "GLASSWORK",
    "REFRACT",
    "SHATTER",
    "FTL",
    "GO_FOR_THE_EYES",
    "SYNTHESIS",
    "ADAPTIVE_STRIKE",
}

_ACT1_SURVIVAL_BLOCK_IDS = {
    "GLACIER",
    "COOLHEADED",
    "CHARGE_BATTERY",
    "AUTO_SHIELDS",
    "REINFORCED_BODY",
    "EQUILIBRIUM",
    "CHILL",
    "BOOT_SEQUENCE",
    "GENETIC_ALGORITHM",
    "COOLANT",
    "SHADOW_SHIELD",
    "GLASSWORK",
    "LIGHTNING_ROD",
    "BOOST_AWAY",
    "FIGHT_THROUGH",
}

# Clunky / low-impact setup traps we delay in Act 1 (core scaling powers like
# Capacitor, Loop, Consuming Shadow, Coolant, Thunder, Hailstorm, Spinner are NOT here)
_SLOW_SETUP_IDS = {
    "HOTFIX",
    "FOCUSED_STRIKE",
    "STORM",
    "MACHINE_LEARNING",
    "CREATIVE_AI",
    "HELLO_WORLD",
    "STATIC_DISCHARGE",
    "HEATSINKS",
    "METEOR_STRIKE",
    "BULK_UP",
}
# X-cost cards that eat an entire turn of energy (treated as 3-cost for Neow curve discipline)
_ENERGY_HUNGRY_X_IDS = {
    "TEMPEST",
    "MULTI_CAST",
    "SKEWER",
    "STARDUST",
    "MALAISE",
}

# Known Dominion Banes (Knowledge Demon), Curses, and harmful Statuses
_KNOWN_BANE_AND_CURSE_IDS = {
    # Knowledge Demon Dominion Banes
    "DISINTEGRATION",
    "MIND_ROT",
    "SLOTH",
    "WASTE_AWAY",
    "AMNESIA",
    "MIASMA",
    "SPIKED",
    # Curses & harmful Statuses
    "NORMALITY",
    "PAIN",
    "REGRET",
    "DECAY",
    "DOUBT",
    "SHAME",
    "DEBT",
    "BAD_LUCK",
    "BECKON",
    "INFECTION",
    "TOXIC",
    "WITHER",
    "BURN",
    "VOID",
    "WOUND",
    "DAZED",
    "SLIMED",
    "SOOT",
    "INJURY",
    "CLUMSY",
    "FOLLY",
    "GREED",
    "GUILTY",
    "WRITHE",
    "PARASITE",
    "ENTHRALLED",
    "ASCENDERS_BANE",
    "CURSE_OF_THE_BELL",
}

# High-impact combat fetch priorities (Hologram / Seek / Liquid Memories)
_COMBAT_FETCH_BONUS_IDS: dict[str, float] = {
    "BIASED_COGNITION": 3.8,
    "DEFRAGMENT": 3.6,
    "SEEK": 3.4,
    "ECHO_FORM": 3.2,
    "ELECTRODYNAMICS": 3.2,
    "BUFFER": 3.2,
    "GLACIER": 2.7,
    "SELF_REPAIR": 2.6,
    "SHATTER": 2.6,
    "SPINNER": 2.5,
    "FISSION": 2.4,
    "COOLANT": 2.4,
    "HAILSTORM": 2.3,
    "THUNDER": 2.2,
    "CONSUME": 2.2,
    "LOOP": 2.1,
    "CAPACITOR": 2.1,
    "CORE_SURGE": 2.0,
    "DOOM_AND_GLOOM": 1.9,
    "COOLHEADED": 1.8,
    "BALL_LIGHTNING": 1.8,
    "COLD_SNAP": 1.7,
    "QUADCAST": 1.7,
    "CHARGE_BATTERY": 1.5,
    "SKIM": 1.5,
    "DUALCAST": 1.4,
    "APOTHEOSIS": 4.0,
}
# Low-impact filler cards we avoid fetching with Hologram / Seek if better plays exist
_COMBAT_FETCH_LOW_IMPACT_IDS = {
    "HOTFIX",
    "CLAW",
    "HELLO_WORLD",
    "RECYCLE",
    "STACK",
    "SCRAPE",
    "BULK_UP",
    "FOCUSED_STRIKE",
    "SYNCHRONIZE",
}


def _normalize_id(card: dict[str, Any]) -> str:
    raw = str(card.get("id") or card.get("name") or "").strip()
    if " / " in raw:
        raw = raw.split(" / ", 1)[0].strip()
    while raw.endswith("+"):
        raw = raw[:-1].strip()
    raw = raw.upper()
    if raw.startswith("CARD."):
        raw = raw[5:]
    return raw.replace(" ", "_").replace("-", "_")


def _card_text(card: dict[str, Any]) -> str:
    name = str(card.get("name") or "")
    desc = str(card.get("description") or "")
    return f"{name} {desc}".lower()


def _english_name(card: dict[str, Any]) -> str:
    name = str(card.get("name") or "").strip()
    if " / " in name:
        name = name.split(" / ", 1)[0].strip()
    while name.endswith("+"):
        name = name[:-1].strip()
    return name.lower()


def _is_strike(card: dict[str, Any]) -> bool:
    cid = _normalize_id(card)
    name = _english_name(card)
    return cid in _STARTER_STRIKE_IDS or cid.startswith("STRIKE_") or name == "strike"


def _is_defend(card: dict[str, Any]) -> bool:
    cid = _normalize_id(card)
    name = _english_name(card)
    return cid in _STARTER_DEFEND_IDS or cid.startswith("DEFEND_") or name == "defend"


def _safe_int_cost(card: dict[str, Any]) -> int:
    raw_cost = card.get("cost")
    if isinstance(raw_cost, str) and raw_cost.strip().upper() == "X":
        return -1
    try:
        return int(raw_cost) if raw_cost is not None else 0
    except (TypeError, ValueError):
        return 0


def _effective_card_cost(card: dict[str, Any]) -> int:
    """Return effective energy cost, treating energy-hungry X-cost cards (e.g. Tempest) as 3."""
    cid = _normalize_id(card)
    cost = _safe_int_cost(card)
    if cid in _ENERGY_HUNGRY_X_IDS:
        return max(3, cost)
    if cost < 0:
        return 3
    desc = str(card.get("description") or "").lower()
    if cid != "REINFORCED_BODY" and ("x+1|x" in desc or " x times" in desc or " x [gold]" in desc):
        return max(3, cost)
    return cost


def _is_curse_or_status(card: dict[str, Any]) -> bool:
    ctype = str(card.get("type") or "").lower()
    rarity = str(card.get("rarity") or "").lower()
    return ctype in ("curse", "status") or rarity in ("curse", "status")


def _is_negative_or_bane_card(card: dict[str, Any]) -> bool:
    """Detect Curse/Status cards, Knowledge Demon Dominion Banes, and purely negative cards."""
    if _is_curse_or_status(card):
        return True
    cid = _normalize_id(card)
    if cid in _KNOWN_BANE_AND_CURSE_IDS:
        return True

    keywords = {str(k).lower() for k in (card.get("keywords") or [])}
    if "unplayable" in keywords:
        return True

    desc = str(card.get("description") or "").lower()
    if not desc:
        return False

    # Explicit Dominion Bane / curse phrasing
    if (
        "at the end of your turn, take" in desc
        or "cannot play more than" in desc
        or "fewer card" in desc
        or "fewer {mindrotpower" in desc
        or ("less" in desc and ("per turn" in desc or "each turn" in desc) and ("energy" in desc or "energyicons" in desc))
        or ("draw" in desc and "fewer" in desc and "each turn" in desc)
    ):
        return True

    # Cards whose entire effect is self-harm / debuff (no positive card effect)
    has_positive_draw = "draw " in desc and "fewer" not in desc
    has_positive_gain = (
        "gain " in desc
        and "less" not in desc
        and not any(d in desc for d in ("gain {weak", "gain {frail", "gain {vulnerable", "weak[/gold]", "frail[/gold]", "vulnerable[/gold]"))
    )
    has_positive = (
        has_positive_draw
        or has_positive_gain
        or any(
            p in desc
            for p in (
                "deal ",
                "block",
                "channel",
                "evoke",
                "focus",
                "strength",
                "dexterity",
                "intangible",
                "buffer",
                "heal",
                "apply ",
                "forge",
                "summon",
                "double your energy",
                "reduce",
                "upgrade",
            )
        )
    )
    if not has_positive and any(
        neg in desc
        for neg in (
            "take ",
            "lose ",
            "gain {weak",
            "gain {frail",
            "gain {vulnerable",
            "fewer ",
        )
    ):
        return True

    return False


def _has_frost_or_block_defense(
    player: dict[str, Any] | None = None,
    deck_stats: dict[str, Any] | None = None,
) -> bool:
    """True if our Defect deck has meaningful Frost or Block generation to absorb Disintegration."""
    if deck_stats is not None:
        frost = int(deck_stats.get("frost") or 0)
        focus = int(deck_stats.get("focus") or 0)
        block = int(deck_stats.get("block") or 0)
        defends = int(deck_stats.get("defends") or 0)
        non_starter_block = max(0, block - defends)
        if frost >= 2:
            return True
        if frost >= 1 and (focus >= 1 or non_starter_block >= 2):
            return True
        if non_starter_block >= 3:
            return True
        return False

    deck = (player or {}).get("deck") or []
    if not deck:
        return False
    frost_cnt = 0
    block_cnt = 0
    for c in deck:
        if not isinstance(c, dict) or _is_curse_or_status(c) or _is_defend(c):
            continue
        cid = _normalize_id(c)
        text = _card_text(c)
        if "frost" in text or cid in {"GLACIER", "COOLHEADED", "COLD_SNAP", "CHILL", "ICE_LANCE", "HIBERNATE", "RAINBOW"}:
            frost_cnt += 1
        if cid in _ACT1_SURVIVAL_BLOCK_IDS or cid in {"BUFFER", "COOLANT", "HOLOGRAM"} or ((c.get("stats") or {}).get("block", 0) or 0) > 0:
            block_cnt += 1
    return frost_cnt >= 2 or (frost_cnt >= 1 and block_cnt >= 2) or block_cnt >= 3


def _bane_harm_score(
    card: dict[str, Any],
    player: dict[str, Any] | None = None,
    deck_stats: dict[str, Any] | None = None,
) -> float:
    """Estimate how harmful a forced bane/curse/status card is (higher = MORE harmful).

    Used so forced negative picks (e.g. Knowledge Demon Dominion Banes) always
    choose the least harmful option:
    - NEVER pick Sloth (max 3 cards/turn destroys Defect's draw/0-cost/orb cycling!).
    - NEVER pick Waste Away (-1 Energy/turn cripples Defect).
    - Prefer Disintegration over Sloth and Waste Away.
    - For Disintegration vs Mind Rot: prefer Disintegration if we have Frost/Block,
      else prefer Mind Rot.
    """
    cid = _normalize_id(card)
    desc = str(card.get("description") or "").lower()
    stats = card.get("stats") if isinstance(card.get("stats"), dict) else {}
    hp = int((player or {}).get("hp") or 50)
    max_hp = max(1, int((player or {}).get("max_hp") or 75))
    hp_ratio = hp / max_hp

    # Explicit rankings for Knowledge Demon Dominion Banes:
    # Waste Away (98+) > Sloth (95+) >> Disintegration (46 with Frost/Block, 66 without) vs Mind Rot (58)
    if cid == "WASTE_AWAY" or ("less" in desc and ("energy" in desc or "energyicons" in desc) and ("per turn" in desc or "each turn" in desc)):
        amt = int(stats.get("wasteawaypower") or 1)
        return 98.0 + 10.0 * max(0, amt - 1)

    if cid == "SLOTH" or "cannot play more than" in desc:
        # NEVER pick Sloth: capping Defect to 3 cards/turn destroys 0-cost plays,
        # draw engines (Skim/Coolheaded), and rapid orb cycling.
        limit = int(stats.get("slothpower") or 3)
        return 95.0 + max(0, 3 - limit) * 15.0

    if cid == "DISINTEGRATION" or "at the end of your turn, take" in desc:
        amt = int(stats.get("disintegrationpower") or stats.get("damage") or 6)
        # End-of-turn damage is blockable by Frost/Block; vastly preferable to Sloth/Waste Away,
        # and preferred over Mind Rot whenever our deck has Frost/Block defense.
        has_defense = _has_frost_or_block_defense(player, deck_stats)
        if has_defense:
            low_hp_extra = 6.0 if hp_ratio < 0.30 else 0.0
            return 46.0 + 0.8 * max(0, amt - 6) + low_hp_extra
        low_hp_extra = 6.0 if hp_ratio < 0.50 else 0.0
        return 66.0 + 1.0 * max(0, amt - 6) + low_hp_extra

    if cid in {"NORMALITY"}:
        return 92.0
    if cid in {"MIASMA", "SPIKED", "AMNESIA"}:
        return 84.0
    if cid in {"PAIN", "REGRET"}:
        return 82.0
    if cid in {"DECAY", "BURN", "BAD_LUCK", "BECKON", "INFECTION", "TOXIC", "WITHER"}:
        return 74.0
    if cid == "VOID":
        return 68.0
    if cid == "MIND_ROT" or ("draw" in desc and "fewer" in desc):
        amt = int(stats.get("mindrotpower") or 1)
        return 58.0 + 12.0 * max(0, amt - 1)
    if cid in {"DOUBT", "SHAME"}:
        return 56.0
    if cid == "DEBT":
        return 44.0
    if cid == "SLIMED":
        return 30.0
    if cid in {"WOUND", "INJURY", "WRITHE", "PARASITE", "CURSE_OF_THE_BELL", "ENTHRALLED", "GREED", "GUILTY"}:
        return 28.0
    if cid in {"DAZED", "CLUMSY", "FOLLY", "ASCENDERS_BANE", "SOOT"}:
        return 20.0

    # Description-based fallback for any unknown bane
    if "lose" in desc and "hp" in desc:
        return 78.0
    if "take" in desc and "damage" in desc:
        return 76.0
    if "lose" in desc and ("energy" in desc or "energyicons" in desc):
        return 70.0
    if any(k in desc for k in ("frail", "weak", "vulnerable")):
        return 56.0
    if "gold" in desc:
        return 44.0
    return 50.0
def _fallback_card_info(card: dict[str, Any]) -> dict[str, Any]:
    """Fallback heuristic card_info_fn used only if caller passes None and knowledge.py is absent."""
    cid = _normalize_id(card)
    text = _card_text(card)
    ctype = str(card.get("type") or "")
    rarity = str(card.get("rarity") or "")
    cost = int(card.get("cost") or 0)

    if _is_curse_or_status(card):
        return {
            "tier": 0.0,
            "role": "curse",
            "orb_channel": None,
            "orb_count": 0,
            "is_aoe": False,
            "is_scaling": False,
            "upgrade_priority": 0.0,
            "max_copies": 0,
        }

    orb_channel: str | None = None
    orb_count = 0
    if "channel" in text:
        for orb in ("Frost", "Lightning", "Dark", "Plasma", "Glass"):
            if orb.lower() in text:
                orb_channel = orb
                orb_count = 2 if ("channel 2" in text or "glacier" in cid.lower()) else 1
                break

    is_aoe = "all enemies" in text or cid in {"SWEEPING_BEAM", "DOOM_AND_GLOOM", "ELECTRODYNAMICS", "HYPERBEAM", "BLIZZARD"}
    is_focus = cid in _PERMANENT_FOCUS_IDS or ("focus" in text and "this turn" not in text and cid not in _TEMP_FOCUS_IDS)
    is_scaling = is_focus or ctype == "Power" or cid in {"CAPACITOR", "LOOP", "ECHO_FORM", "BUFFER", "CREATIVE_AI"}

    if _is_strike(card):
        tier, role, upg, max_c = 1.5, "attack", 1.0, 0
    elif _is_defend(card):
        tier, role, upg, max_c = 2.0, "block", 1.5, 0
    elif is_focus:
        tier, role, upg, max_c = 9.2, "focus", 9.5, 3
    elif orb_channel == "Frost":
        tier, role, upg, max_c = 8.0 if cid == "GLACIER" else 7.2, "frost", 8.0, 3
    elif is_scaling:
        tier, role, upg, max_c = 7.5, "scaling", 7.5, 2
    elif is_aoe:
        tier, role, upg, max_c = 7.0, "aoe", 7.0, 2
    elif orb_channel is not None:
        tier, role, upg, max_c = 6.5, "orb", 6.5, 2
    elif any(k in text for k in _DRAW_KEYWORDS):
        tier, role, upg, max_c = 6.5, "draw", 6.5, 2
    elif any(k in text for k in _ENERGY_KEYWORDS):
        tier, role, upg, max_c = 6.2, "energy", 6.5, 2
    else:
        rarity_base = {"Rare": 6.2, "Uncommon": 5.5, "Common": 4.8}.get(rarity, 4.5)
        tier = max(2.5, rarity_base - (0.4 if cost >= 3 else 0.0))
        role = ctype.lower() or "utility"
        upg = tier
        max_c = 2

    return {
        "tier": float(tier),
        "role": role,
        "orb_channel": orb_channel,
        "orb_count": orb_count,
        "is_aoe": is_aoe,
        "is_scaling": is_scaling,
        "upgrade_priority": float(upg),
        "max_copies": max_c,
    }


def _resolve_card_info_fn(card_info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None):
    if card_info_fn is not None:
        return card_info_fn
    try:
        from .knowledge import get_card_info
        return get_card_info
    except Exception:
        return _fallback_card_info


def _get_blitz_evaluator():
    try:
        from .knowledge import evaluate_blitz_entry
        return evaluate_blitz_entry
    except Exception:
        return _fallback_evaluate_blitz_entry


def _get_event_scorer():
    try:
        from .knowledge import score_event_option
        return score_event_option
    except Exception:
        return _fallback_score_event_option


def _fallback_evaluate_blitz_entry(entry: dict[str, Any], player: dict[str, Any], context: dict[str, Any]) -> float:
    etype = str(entry.get("type") or "").lower()
    is_cursed = bool(entry.get("is_cursed", False))
    hp = int(player.get("hp") or 1)
    max_hp = max(1, int(player.get("max_hp") or 1))
    hp_ratio = hp / max_hp
    deck_size = int(player.get("deck_size") or len(player.get("deck") or []))

    scores = {
        "relic": 9.0,
        "tworelics": 7.5 if deck_size <= 22 else 6.0,
        "cardupgrade": 8.2,
        "randomupgrades": 7.8,
        "cardremoval": 7.6 if deck_size >= 14 else 5.0,
        "rarecardreward": 7.8,
        "upgradedrarecard": 7.5,
        "upgradedrarecardreward": 6.5,
        "upgradedcardreward": 7.0,
        "cardrewards": 7.2 if deck_size <= 20 else 5.5,
        "cardenchant": 6.8,
        "enchantedcardreward": 6.5,
        "potions": 6.6,
        "cardtransform": 5.8,
        "colorlesscardreward": 5.5,
        "cardpacks": 5.0 if deck_size <= 16 else 3.0,
        "fullhealandmaxhp": 9.5 if hp_ratio < 0.50 else (5.0 if hp_ratio < 0.72 else 1.5),
        "twomorechoices": 6.5 if deck_size <= 20 else 4.0,
        "glam": 5.0,
        "cardrewardofeachrarity": 5.2 if deck_size <= 18 else 2.5,
        "prismaticcardreward": 4.2,
    }
    base = 4.5
    for key, val in scores.items():
        if key in etype:
            base = val
            break
    if is_cursed and "fullheal" not in etype and "tworelics" not in etype:
        base -= 1.8
    return base


def _fallback_score_event_option(
    event_name: str, option: dict[str, Any], player: dict[str, Any], context: dict[str, Any]
) -> float:
    title = str(option.get("title") or "").lower()
    desc = str(option.get("description") or "").lower()
    text = f"{title} {desc}"
    hp = int(player.get("hp") or 1)
    max_hp = max(1, int(player.get("max_hp") or 1))
    hp_ratio = hp / max_hp

    if "blitz" in text:
        return 100.0
    score = 0.0
    if "relic" in text:
        score += 6.0
    if "upgrade" in text:
        score += 4.5
    if "remove" in text:
        score += 4.0
    if "transform" in text:
        score += 2.5
    if "heal" in text or "max hp" in text:
        score += 5.5 if hp_ratio < 0.65 else 2.0
    if "gold" in text and "lose" not in text:
        score += 2.0
    if "curse" in text:
        score -= 5.0
    if "lose" in text and "hp" in text:
        score -= 4.5 if hp_ratio < 0.6 else 2.0
    if "leave" in title or "skip" in title or "ignore" in title or "continue" in title or "proceed" in title:
        score += 1.0
    return score


def _safe_card_info(card: dict[str, Any], card_info_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    try:
        info = card_info_fn(card)
        if isinstance(info, dict):
            return info
    except Exception:
        pass
    return _fallback_card_info(card)


def _analyze_deck(deck: list[dict[str, Any]], card_info_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "deck_size": len(deck),
        "focus": 0,
        "frost": 0,
        "lightning": 0,
        "dark": 0,
        "plasma": 0,
        "glass": 0,
        "orbs": 0,
        "orb_slots": 0,
        "aoe": 0,
        "scaling": 0,
        "core_scaling": 0,
        "prime_scaling": 0,
        "unique_orb_types": 0,
        "status_creators": 0,
        "draw": 0,
        "energy": 0,
        "block": 0,
        "attacks": 0,
        "skills": 0,
        "powers": 0,
        "curses": 0,
        "strikes": 0,
        "defends": 0,
        "expensive": 0,
        "zero_cost": 0,
        "upgraded": 0,
        "upgradable": 0,
        "copies": Counter(),
    }

    for card in deck:
        info = _safe_card_info(card, card_info_fn)
        cid = _normalize_id(card)
        counts["copies"][cid] += 1

        role = str(info.get("role") or "").lower()
        orb = info.get("orb_channel")
        text = _card_text(card)
        ctype = str(card.get("type") or "").lower()
        cost = _safe_int_cost(card)

        if card.get("upgraded"):
            counts["upgraded"] += 1
        elif card.get("after_upgrade") is not None:
            counts["upgradable"] += 1

        if _is_curse_or_status(card):
            counts["curses"] += 1
            continue
        if _is_strike(card):
            counts["strikes"] += 1
        elif _is_defend(card):
            counts["defends"] += 1

        if ctype == "attack":
            counts["attacks"] += 1
        elif ctype == "skill":
            counts["skills"] += 1
        elif ctype == "power":
            counts["powers"] += 1

        if cost >= 2:
            counts["expensive"] += 1
        elif cost == 0:
            counts["zero_cost"] += 1

        if _is_focus_card(card, info):
            counts["focus"] += 1
        if cid in _PRIME_SCALING_IDS or _is_focus_card(card, info):
            counts["prime_scaling"] += 1
        if cid in _CORE_SCALING_IDS or _is_focus_card(card, info):
            counts["core_scaling"] += 1
        if cid in _STATUS_CREATOR_IDS:
            counts["status_creators"] += 1

        if orb == "Frost" or "frost" in role:
            counts["frost"] += 1
        elif orb == "Lightning" or "lightning" in role:
            counts["lightning"] += 1
        elif orb == "Dark" or "dark" in role:
            counts["dark"] += 1
        elif orb == "Plasma" or "plasma" in role:
            counts["plasma"] += 1
        elif orb == "Glass" or "glass" in role:
            counts["glass"] += 1

        if orb is not None or int(info.get("orb_count") or 0) > 0:
            counts["orbs"] += 1

        if _is_orb_slot_card(card, info):
            counts["orb_slots"] += 1
        if info.get("is_aoe"):
            counts["aoe"] += 1
        if info.get("is_scaling"):
            counts["scaling"] += 1

        if "draw" in role or any(k in text for k in _DRAW_KEYWORDS):
            counts["draw"] += 1
        if "energy" in role or orb == "Plasma" or any(k in text for k in _ENERGY_KEYWORDS):
            counts["energy"] += 1
        if "block" in role or orb == "Frost" or ((card.get("stats") or {}).get("block", 0) or 0) > 0:
            counts["block"] += 1

    counts["unique_orb_types"] = sum(
        1 for k in ("frost", "lightning", "dark", "plasma", "glass") if counts[k] > 0
    )
    return counts

def _is_focus_card(card: dict[str, Any], info: dict[str, Any]) -> bool:
    """True for permanent Focus scaling cards (excludes temporary 1-turn Focus like Hotfix)."""
    cid = _normalize_id(card)
    if cid in _TEMP_FOCUS_IDS:
        return False
    if cid in _PERMANENT_FOCUS_IDS:
        return True
    desc = str(card.get("description") or "").lower()
    if "this turn" in desc or "until the end of" in desc:
        return False
    role = str(info.get("role") or "").lower()
    if role == "focus":
        return True
    return "focus" in desc and "gain" in desc and "lose" not in desc.split("focus", 1)[0][-25:]


def _is_orb_slot_card(card: dict[str, Any], info: dict[str, Any]) -> bool:
    cid = _normalize_id(card)
    role = str(info.get("role") or "").lower()
    if role == "orb_slot" or cid in {"CAPACITOR", "MODDED"}:
        return True
    desc = str(card.get("description") or "").lower()
    return "orb slot" in desc and "gain" in desc and "lose" not in desc.split("orb slot", 1)[0][-25:]

def _is_draw_card(card: dict[str, Any], info: dict[str, Any]) -> bool:
    role = str(info.get("role") or "").lower()
    text = _card_text(card)
    return "draw" in role or any(k in text for k in _DRAW_KEYWORDS)


def _is_energy_card(card: dict[str, Any], info: dict[str, Any]) -> bool:
    role = str(info.get("role") or "").lower()
    text = _card_text(card)
    return "energy" in role or info.get("orb_channel") == "Plasma" or any(k in text for k in _ENERGY_KEYWORDS)


# Exact Rust `MacroEvalState::boss_id` constants (matching `rust_sim/src/run_sim.rs`)
_BOSS_KEY_TO_RUST_ID: dict[str, int] = {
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


def _canonical_boss_key(context: dict[str, Any] | str | None) -> str:
    """Return canonical lowercase boss key from context['boss'] (id or name)."""
    if isinstance(context, str):
        raw = context.lower()
    elif isinstance(context, dict):
        boss = context.get("boss")
        if isinstance(boss, dict):
            raw = f"{boss.get('id') or ''} {boss.get('name') or ''}".lower()
        elif isinstance(boss, str):
            raw = boss.lower()
        else:
            return ""
    else:
        return ""
    norm = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    if "vantom" in norm:
        return "vantom"
    if "ceremonial" in norm or "beast" in norm:
        return "ceremonial_beast"
    if "kin_priest" in norm or "the_kin" in norm or "thekin" in norm or "kin" in norm.split("_"):
        return "kin_priest"
    if "lagavulin" in norm or "matriarch" in norm:
        return "lagavulin_matriarch"
    if "soul_fysh" in norm or "fysh" in norm:
        return "soul_fysh"
    if "waterfall" in norm:
        return "waterfall_giant"
    if "kaiser" in norm or "crab" in norm:
        return "kaiser_crab"
    if "knowledge" in norm:
        return "knowledge_demon"
    if "insatiable" in norm:
        return "the_insatiable"
    if "aeonglass" in norm:
        return "aeonglass"
    if "queen" in norm:
        return "queen"
    if "test_subject" in norm:
        return "test_subject"
    return ""


def _boss_card_bonus(
    boss_key: str,
    card: dict[str, Any],
    info: dict[str, Any],
    deck_stats: dict[str, Any] | None = None,
    act: int = 1,
    floor: int = 1,
) -> float:
    """Boss-specific card drafting bonus/penalty based on context['boss']."""
    if not boss_key:
        return 0.0
    cid = _normalize_id(card)
    ctype = str(card.get("type") or "").lower()
    tier = float(info.get("tier") or 4.0)
    cost = _effective_card_cost(card)

    if boss_key == "vantom":
        # Slippery: multi-hit & cheap orb-peel cards strip Slippery fast
        if cid == "BARRAGE":
            return 1.1
        if cid in {"BALL_LIGHTNING", "COLD_SNAP", "SWEEPING_BEAM", "LIGHTNING_ROD"}:
            return 0.85
        if cid == "ZAP":
            return 0.85 if card.get("upgraded") else 0.4
        if cid in {"RIP_AND_TEAR", "GUNK_UP", "UPROAR"}:
            return 0.55
    elif boss_key == "ceremonial_beast":
        # Plow: frontload burst pushes HP below threshold to stun & strip Strength
        if cid in {"SUNDER", "BALL_LIGHTNING", "DOOM_AND_GLOOM", "REFRACT", "THUNDER"}:
            return 0.9
    elif boss_key == "kin_priest":
        # Kin Priest + Kin Followers: AoE + frontload to kill Followers fast
        if cid in {"SWEEPING_BEAM", "DOOM_AND_GLOOM", "HAILSTORM", "SHATTER", "GLASSWORK"}:
            return 0.95
        if info.get("is_aoe"):
            return 0.55
        if cid in _ACT1_FRONTLOAD_ATTACK_IDS:
            return 0.55
    elif boss_key == "lagavulin_matriarch":
        # 233 HP, sleeps then Siphons -Str/-Dex + heavy hits + Plating:
        # Focus/Orb scaling bypasses -Str/-Dex and sets up freely during sleep turns.
        if _phase5_macro_enabled():
            if cid == "DEFRAGMENT":
                return 1.5
            if cid in {"CAPACITOR", "LIGHTNING_ROD", "DARKNESS", "ECHO_FORM"}:
                return 1.2
            if cid == "SHADOW_SHIELD":
                return 1.1
            if cid in {"NULL", "CREATIVE_AI", "BIASED_COGNITION"}:
                return 1.0
            if cid in {"GLACIER", "LOOP", "DOOM_AND_GLOOM"}:
                return 0.8
            if cid in {"COLD_SNAP", "COOLHEADED", "DUALCAST", "CONSUME", "RECURSION"}:
                return 0.55
            if ctype == "attack" and tier < 6.0 and not info.get("orb_channel"):
                return -0.35
        else:
            if cid in {"DEFRAGMENT", "CAPACITOR", "BIASED_COGNITION"}:
                return 1.0
            if cid in {"GLACIER", "LOOP", "DARKNESS", "DOOM_AND_GLOOM"}:
                return 0.8
            if cid in {"COLD_SNAP", "COOLHEADED", "DUALCAST", "CONSUME", "RECURSION"}:
                return 0.55
            if ctype == "attack" and tier < 6.0 and not info.get("orb_channel"):
                return -0.35
    elif boss_key == "soul_fysh":
        # 221 HP, alternates Intangible + adds Beckon unblockable HP-loss statuses:
        # Frost/Block sustain + multi-turn orb scaling + draw/exhaust to clear Beckon.
        if _phase5_macro_enabled():
            if cid in {"GLACIER", "DEFRAGMENT"}:
                return 1.2
            if cid in {"COLD_SNAP", "CAPACITOR"}:
                return 1.0
            if cid == "LOOP":
                return 0.9
            if cid == "COMPACT":
                return 0.8
            if cid in {"COOLHEADED", "HOLOGRAM", "REINFORCED_BODY"}:
                return 0.7
            if cid in {"RECYCLE", "SCRAPE", "EQUILIBRIUM", "BUFFER"}:
                return 0.5
            if cid in {"SUNDER", "METEOR_STRIKE", "HYPERBEAM", "STREAMLINE"}:
                return -0.35
        else:
            if cid in {"GLACIER", "DEFRAGMENT", "CAPACITOR", "LOOP"}:
                return 0.9
            if cid in {"COOLHEADED", "COLD_SNAP", "SKIM", "HOLOGRAM", "REINFORCED_BODY", "COMPACT"}:
                return 0.7
            if cid in {"RECYCLE", "SCRAPE", "EQUILIBRIUM", "BUFFER"}:
                return 0.5
            if cid in {"SUNDER", "METEOR_STRIKE", "HYPERBEAM", "STREAMLINE"}:
                return -0.35
    elif boss_key == "waterfall_giant":
        # 250 HP, Pressure build-up -> huge Explode / Steam Eruption:
        # Strong Block/Frost/Weak/Buffer + burst damage to survive or race before peak.
        if _phase5_macro_enabled():
            if cid == "NULL":
                return 1.6
            if cid in {"HOLOGRAM", "HAILSTORM", "GLACIER"}:
                return 1.4
            if cid == "DARKNESS":
                return 1.3
            if cid == "DEFRAGMENT":
                return 1.1
            if cid in {"COLD_SNAP", "BUFFER"}:
                return 1.0
            if cid == "REINFORCED_BODY":
                return 0.95
            if cid in {"DUALCAST", "MULTI_CAST"}:
                return 0.8
            if cid in {"SWEEPING_BEAM", "FTL"}:
                return -1.2
            if cid == "COOLHEADED":
                return -0.6
            if cid in {"GO_FOR_THE_EYES", "SUNDER", "BALL_LIGHTNING", "DOOM_AND_GLOOM", "REFRACT", "THUNDER"}:
                return 0.7
            if cid in {"EQUILIBRIUM", "CHARGE_BATTERY", "CAPACITOR"}:
                return 0.5
        else:
            if cid in {"GLACIER", "BUFFER", "REINFORCED_BODY", "DEFRAGMENT"}:
                return 0.95
            if cid in {"GO_FOR_THE_EYES", "COLD_SNAP", "SUNDER", "BALL_LIGHTNING", "DOOM_AND_GLOOM", "REFRACT", "THUNDER"}:
                return 0.7
            if cid in {"COOLHEADED", "EQUILIBRIUM", "CHARGE_BATTERY", "CAPACITOR"}:
                return 0.5
    elif boss_key == "kaiser_crab":
        # Multi-target / AoE fight
        if cid in {"HAILSTORM", "REFRACT", "SWEEPING_BEAM", "SHATTER", "DOOM_AND_GLOOM", "GLASSWORK"}:
            return 0.95
        if info.get("is_aoe"):
            return 0.55
    elif boss_key == "knowledge_demon":
        # Dense scaling against Knowledge Demon
        if cid == "ECHO_FORM":
            return 1.6
        if cid == "DEFRAGMENT":
            return 1.4
        if cid in {"CAPACITOR", "REFRACT"}:
            return 1.0
        if cid == "COOLANT":
            return 0.8
    elif boss_key == "the_insatiable":
        # Sandpit + escalating Frantic Escape: Draw & Energy are premium
        if cid in {"COOLHEADED", "SKIM", "FUSION", "SUPERCRITICAL", "TURBO", "SEEK", "HOLOGRAM"}:
            return 0.9
        if _is_draw_card(card, info) or _is_energy_card(card, info):
            return 0.45
    elif boss_key == "queen":
        # Queen + Amalgam: T1 Artifact negates Chains of Binding; multi-hit 4x5 wastes Buffer
        if cid == "CORE_SURGE":
            return 2.2
        if cid == "ECHO_FORM":
            return 2.0
        if cid == "DEFRAGMENT":
            return 1.8
        if cid in {"CAPACITOR", "REFRACT", "SUNDER"}:
            return 1.2
        if cid == "GLACIER" or (cid == "SKIM" and not _phase5_macro_enabled()):
            return 0.8
        if cid == "BUFFER":
            return -1.0 if _phase5_macro_enabled() else -0.9
        if cid == "SPINNER":
            return -1.0
    elif boss_key == "aeonglass":
        # Withering Presence + 535 HP escalating clock (calibrated from 500-seed ground truth)
        if cid == "FLAK_CANNON":
            return 2.4
        if cid in {"THUNDER", "ECHO_FORM"}:
            return 2.2
        if cid == "CAPACITOR":
            return 1.8
        if cid == "DEFRAGMENT":
            return 1.5
        if cid == "COMPACT":
            return 1.3
        if _phase5_macro_enabled():
            if cid == "SKIM":
                return -1.4
            if cid == "BUFFER":
                return -1.0
        if _phase4_macro_enabled():
            if cid == "CREATIVE_AI":
                return 2.2
            if cid == "BUFFER":
                return -0.4
            if cid == "VOLTAIC":
                return 1.15
            if cid == "HELIX_DRILL":
                return 1.1
            if cid == "MODDED":
                return 1.0
            if cid in {"REFRACT", "SUNDER"}:
                return 0.85
            if cid == "RAINBOW":
                return -1.6
            if cid == "HYPERBEAM":
                return -1.4
            if cid == "REBOOT":
                return -1.2
            if cid in {"SHATTER", "WHITE_NOISE"}:
                return -1.0
            if cid == "SPINNER":
                return -0.8
            if cid in {"GLACIER", "CHILL"}:
                return -0.6
        else:
            if cid == "BUFFER":
                return 1.1
            if cid == "VOLTAIC":
                return 1.15
            if cid in {"REFRACT", "SUNDER"}:
                return 0.85
            if cid == "SPINNER":
                return -0.8
            if cid in {"GLACIER", "CHILL", "HELIX_DRILL"}:
                return -0.6
        if cid == "COOLANT":
            return -0.3
        if cid == "GO_FOR_THE_EYES":
            return -0.75 if act >= 3 else 0.0
        if cost == 0 and tier < 8.4 and cid not in {"SEEK", "TURBO", "SUPERCRITICAL", "CORE_SURGE", "BOOT_SEQUENCE", "GO_FOR_THE_EYES"}:
            return -1.0
        if cid in {"ALL_FOR_ONE", "SCRAPE", "CLAW", "BEAM_CELL", "FTL", "STEAM_BARRIER", "OVERCLOCK"}:
            return -0.75
    elif boss_key == "test_subject":
        # Enrage in Phase 1 punishes Skills; specific card overrides calibrated from 500-seed ground truth
        if cid in {"DEFRAGMENT", "ECHO_FORM"}:
            return 2.0
        if cid in {"VOLTAIC", "BARRAGE", "BOOST_AWAY", "COOLANT"}:
            return 1.0
        if _phase5_macro_enabled() and cid == "BUFFER":
            return -1.0
        if cid == "SPINNER":
            return -1.2
        if cid == "CONSUMING_SHADOW":
            return -0.8
        if ctype == "power":
            return 0.75
        if ctype == "attack" and tier >= 6.5:
            return 0.45
        if (
            ctype == "skill"
            and tier < 8.2
            and not _is_focus_card(card, info)
            and cid not in {"GLACIER", "COOLHEADED", "SEEK", "HOLOGRAM", "FUSION", "SUPERCRITICAL", "TURBO", "SHATTER", "RAINBOW", "REINFORCED_BODY"}
        ):
            return -0.75
    return 0.0


def _calc_incoming_damage(enemies: list[Any]) -> int:
    """Sum incoming attack damage across alive enemies from their `intents` list."""
    total = 0
    for e in enemies:
        if not isinstance(e, dict):
            continue
        hp_val = e.get("hp")
        if hp_val is not None and int(hp_val) <= 0:
            continue
        intents = e.get("intents")
        if not intents and isinstance(e.get("intent"), dict):
            intents = [e["intent"]]
        if not isinstance(intents, list):
            continue
        for it in intents:
            if not isinstance(it, dict):
                continue
            itype = str(it.get("type") or "").lower()
            has_dmg = it.get("total_damage") is not None or it.get("damage") is not None
            if "attack" not in itype and not has_dmg:
                continue
            if it.get("total_damage") is not None:
                total += max(0, int(it.get("total_damage") or 0))
            else:
                dmg = max(0, int(it.get("damage") or 0))
                hits = max(1, int(it.get("hits") or 1))
                total += dmg * hits
    return total


def _score_card_for_deck(
    card: dict[str, Any],
    info: dict[str, Any],
    deck_stats: dict[str, Any],
    act: int,
    floor: int,
    relic_names: set[str],
    boss_key: str = "",
) -> float:
    if _is_curse_or_status(card):
        return -99.0

    cid = _normalize_id(card)
    tier = float(info.get("tier") or 4.0)
    role = str(info.get("role") or "").lower()
    if _EVOLVED_TIERS_BY_ACT and tier > 0.0 and role not in ("starter", "status", "curse"):
        act_key = 1 if act <= 1 else (2 if act == 2 else 3)
        act_delta = _EVOLVED_TIERS_BY_ACT.get(act_key, {}).get(cid)
        if act_delta is not None:
            tier = max(0.5, min(12.0, tier + _EVOLVED_TIERS_BY_ACT_SCALE * act_delta))
    orb = info.get("orb_channel")
    orb_count = int(info.get("orb_count") or 0)
    is_aoe = bool(info.get("is_aoe"))
    is_scaling = bool(info.get("is_scaling"))
    max_copies = int(info.get("max_copies") if info.get("max_copies") is not None else 2)
    cost = _effective_card_cost(card)
    ctype = str(card.get("type") or "").lower()
    existing = deck_stats["copies"].get(cid, 0)

    score = tier
    if os.environ.get("STS2_ACT_PHASED_TIERS", "1").strip().lower() not in ("0", "false", "no", "off"):
        if act <= 1:
            _a1_adj = {
                "REFRACT": 1.5,
                "ICE_LANCE": 1.2,
                "NULL": 1.0,
                "GLASSWORK": 1.1,
                "SHADOW_SHIELD": 0.9,
                "COLD_SNAP": 0.6,
                "CHARGE_BATTERY": 0.5,
                "BARRAGE": -1.3,
                "TURBO": -0.9,
                "HOLOGRAM": -0.8,
                "SKIM": -0.6,
                "SWEEPING_BEAM": -1.0,
                "HYPERBEAM": -1.5,
                "SYNTHESIS": -1.5,
            }.get(cid, 0.0)
            score += _a1_adj
        else:
            _a23_adj = {
                "COMPACT": 1.6,
                "VOLTAIC": 1.5,
                "CREATIVE_AI": 1.3,
                "SUNDER": 0.9,
                "BOOST_AWAY": 0.8,
                "SKIM": 0.7,
                "THUNDER": 0.7,
                "ECHO_FORM": 0.8,
                "DEFRAGMENT": 0.7,
                "CAPACITOR": 0.6,
            }.get(cid, 0.0)
            score += _a23_adj
    if ctype == "power":
        score += _POWER_TIER_OFFSET
    elif ctype == "attack":
        score += _ATTACK_TIER_OFFSET
    elif ctype == "skill":
        score += _SKILL_TIER_OFFSET
    # Upgrade & enchantment value on offered reward cards
    if card.get("upgraded"):
        score += 0.85
    if card.get("enchantment"):
        score += 0.65

    # Relic synergies
    has_focus_relic = any("data disk" in r or "mummified" in r for r in relic_names)
    has_slot_relic = any("inserter" in r or "runic capacitor" in r for r in relic_names)
    has_mummified_hand = any("mummified hand" in r for r in relic_names)
    has_orange_pellets = any("orange pellets" in r for r in relic_names)
    has_snecko = any("snecko" in r for r in relic_names)
    has_choker = any("velvet choker" in r for r in relic_names)
    has_pyramid = any("runic pyramid" in r for r in relic_names)
    effective_focus = deck_stats["focus"] + (1 if has_focus_relic else 0)
    effective_slots = deck_stats["orb_slots"] + (1 if has_slot_relic else 0)
    unique_orb_types = int(deck_stats.get("unique_orb_types") or 0)
    core_scaling_count = int(deck_stats.get("core_scaling") or 0)
    power_count = int(deck_stats.get("powers") or 0)

    if has_mummified_hand and ctype == "power":
        score += 1.35
    if has_orange_pellets and cid == "BIASED_COGNITION":
        score += 1.4
    if has_slot_relic and cid in {"DUALCAST", "SHATTER", "QUADCAST"}:
        score += 0.6
    if has_snecko:
        if cost >= 2:
            score += 1.1
        elif cost == 0:
            score -= 0.7
    if has_choker:
        if cost == 0:
            score -= 0.8
        elif cost >= 2 and tier >= 7.0:
            score += 0.6
    if has_pyramid and cid in {"COMPACT", "RECYCLE", "SCAVENGE", "TURBO", "SUPERCRITICAL"}:
        score += 1.1

    is_perm_focus = _is_focus_card(card, info)
    is_temp_focus = cid in _TEMP_FOCUS_IDS
    is_core_scaling = cid in _CORE_SCALING_IDS or is_perm_focus

    # Permanent Focus synergy: Defect's primary win condition
    if is_perm_focus:
        orb_support = min(deck_stats["frost"] + deck_stats["lightning"] + deck_stats["orbs"], 6)
        score += 1.1 + 0.22 * orb_support
        if deck_stats["focus"] == 0:
            score += 1.15
        elif deck_stats["focus"] == 1:
            score += 0.55
    elif is_temp_focus:
        # Temporary 1-turn focus (e.g. Hotfix) is weak filler compared to real scaling/frontload
        score -= 1.2
        if act == 1:
            score -= 0.6

    # Boss-readiness Scaling urgency: actively draft Focus & Orb-scaling cards
    # (Defragment, Biased Cognition, Coolant, Thunder, Hailstorm, Buffer, Shatter,
    # Echo Form, Capacitor, Loop, Spinner, Consuming Shadow, Subroutine, Signal Boost)
    # so we NEVER enter Act 1/2/3 Bosses with 0-1 scaling cards!
    prime_scaling_count = int(deck_stats.get("prime_scaling") or 0) + (1 if has_focus_relic else 0)
    if is_core_scaling and (existing == 0 or is_perm_focus) and not (cid == "CAPACITOR" and act == 1 and deck_stats["orbs"] < 3):
        scaling_bonus = 0.0
        if core_scaling_count == 0:
            scaling_bonus += 2.4 if act == 1 else 3.2
            if power_count == 0 and ctype == "power":
                scaling_bonus += 0.3
        elif core_scaling_count == 1:
            scaling_bonus += 1.5 if act == 1 else 2.2
        elif power_count == 0 and ctype == "power":
            scaling_bonus += 1.4 if act == 1 else 2.0
        elif core_scaling_count == 2 and act >= 2:
            scaling_bonus += 0.85
        score += scaling_bonus * _SCALING_URGENCY
    # Prime Boss win-condition urgency (Defragment / Biased Cognition / Echo Form / Coolant):
    # never let Buffer/Hailstorm/Spinner count satisfy Focus/Echo hunger.
    if (cid in _PRIME_SCALING_IDS or is_perm_focus) and prime_scaling_count == 0 and (existing == 0 or is_perm_focus):
        score += 2.0 if act == 1 else 2.8
    if cid == "CAPACITOR" and act == 1 and deck_stats["orbs"] < 3:
        # +2 orb slots in early Act 1 delays evoking starter Lightning without orb generators
        score -= 1.4
    if cid == "COOLANT":
        # Block per unique Orb type at start of turn
        score += 0.55 * min(max(unique_orb_types, 1), 4)
    elif cid == "HAILSTORM":
        # AoE damage at end of turn if we have Frost
        if deck_stats["frost"] >= 1:
            score += 0.55 * min(deck_stats["frost"], 4)
        else:
            score -= 0.9
    elif cid == "THUNDER":
        # Extra damage whenever evoking Lightning; only worthwhile with real Lightning density
        if deck_stats["lightning"] >= 2:
            score += 0.3 * min(deck_stats["lightning"] - 1, 3)
            if deck_stats["copies"].get("VOLTAIC", 0) > 0:
                score += 0.35
        else:
            score -= 0.5
    elif cid == "SPINNER":
        # Channels 1 Glass every turn: AoE + unique Orb diversity for Coolant / Compile Driver
        score += 0.85 if act <= 2 else 0.5
        if deck_stats["copies"].get("COOLANT", 0) > 0 or deck_stats["copies"].get("COMPILE_DRIVER", 0) > 0:
            score += 0.55
    elif cid == "FUSION":
        # 1E Plasma orb in STS2 = +1 Energy every turn + unique Orb type!
        if deck_stats["plasma"] == 0:
            score += 0.9
        if deck_stats["expensive"] >= 2 or deck_stats["copies"].get("COOLANT", 0) > 0:
            score += 0.55
    elif cid == "COMPILE_DRIVER":
        # Only shines once deck has >= 2 unique orb types (just Lightning = 7 dmg draw 1)
        if unique_orb_types <= 1:
            score -= 0.85
        elif unique_orb_types == 2:
            score += 0.4
        else:
            score += 1.05
    elif cid == "HOLOGRAM":
        if act >= 2 or deck_stats["core_scaling"] >= 2:
            score += 0.65
    elif cid == "CONSUMING_SHADOW":
        # Channels 2 Dark + evokes leftmost orb at end of turn
        if deck_stats["frost"] >= 1 or effective_slots >= 1 or power_count == 0:
            score += 0.7
    elif cid in {"SHATTER", "QUADCAST"}:
        # Premier Orb finishers (Shatter evokes ALL orbs twice!)
        if deck_stats["orbs"] >= 2:
            score += 0.45 * min(deck_stats["orbs"], 4)
    elif cid == "VOLTAIC":
        if deck_stats["lightning"] >= 2:
            score += 0.45 * min(deck_stats["lightning"], 4)
            if deck_stats["copies"].get("THUNDER", 0) > 0:
                score += 0.5
        elif deck_stats["lightning"] == 1:
            score += 0.25
        else:
            score -= 0.4
    elif cid == "BALL_LIGHTNING":
        # Strong Act 1 frontload, but negative win-correlation when over-drafted in Act 2-3
        if act == 2:
            score -= 1.8
        elif act >= 3:
            score -= 2.6
    elif cid == "SIGNAL_BOOST":
        # Dead draw without >= 2 Powers in deck; insane with >= 3 Powers
        if power_count == 0:
            score -= 2.4
        elif power_count == 1:
            score -= 1.0
        else:
            score += 0.9 * min(power_count - 1, 3)
    elif cid == "SUBROUTINE":
        # Costs 1E + 1 draw: needs >= 3 Powers to be net energy positive!
        if power_count <= 1:
            score -= 2.6
        elif power_count == 2:
            score -= 0.6
        else:
            score += 0.9 * min(power_count - 2, 3)
    elif cid == "SYNTHESIS":
        if power_count >= 2:
            score += 0.5 * min(power_count, 4)
    elif cid in _STATUS_PAYOFF_IDS:
        # Status-Creation Package synergy
        sc_cnt = int(deck_stats.get("status_creators") or 0)
        if sc_cnt >= 2:
            score += 0.6 * min(sc_cnt, 4)
        elif sc_cnt == 0 and cid in {"FLAK_CANNON", "SMOKESTACK", "TRASH_TO_TREASURE", "ITERATION"}:
            score -= 0.8
    # Frost synergy: primary defensive engine
    if orb == "Frost" or "frost" in role:
        if effective_focus >= 1:
            score += 0.9 + 0.25 * min(effective_focus, 3)
        if deck_stats["frost"] == 0:
            score += 1.2
        elif deck_stats["frost"] == 1:
            score += 0.75
        elif deck_stats["frost"] <= 3:
            score += 0.3
        elif deck_stats["frost"] >= 5:
            score -= 1.0
        if orb_count >= 2:
            score += 0.4
        if deck_stats["copies"].get("HAILSTORM", 0) > 0:
            score += 0.55

    # Orb slot synergy
    non_frost_orbs = deck_stats["lightning"] + deck_stats["dark"] + deck_stats["glass"]
    if _is_orb_slot_card(card, info):
        if deck_stats["orbs"] >= 2 and effective_slots == 0:
            score += 1.0
        if effective_focus >= 1 and deck_stats["frost"] >= 1 and effective_slots == 0:
            score += 0.65
        if deck_stats["frost"] >= 2 and non_frost_orbs >= 2 and effective_slots == 0:
            score += 0.5
        if effective_slots >= 1:
            score -= 2.2
    # Act 2-3 Boss readiness: overcome negative evolved_card_tiers deltas when stuck at 3 orb slots or 0 Focus
    # (NEVER applied in Act 1 so Act 1 frontload tempo stays 100% intact!)
    if act >= 2:
        if _is_orb_slot_card(card, info) and effective_slots == 0:
            score += 3.5
        true_focus = deck_stats["focus"] + (1 if any("data disk" in r for r in relic_names) else 0)
        if (
            true_focus == 0
            and cid in {"DEFRAGMENT", "BIASED_COGNITION", "LOOP", "ECHO_FORM", "COOLANT", "FUSION", "SUPERCRITICAL"}
            and (existing == 0 or cid in {"DEFRAGMENT", "BIASED_COGNITION"})
        ):
            score += 2.5

    # Orb-slot coherence: with Frost >= 2 and no Capacitor/Modded/slot relic (orb_slots <= 3),
    # penalize adding a 3rd+ non-Frost orb generator that pushes out our Frost wall!
    if (
        cid in {"SPINNER", "CONSUMING_SHADOW", "REFRACT", "LIGHTNING_ROD"}
        and deck_stats["frost"] >= 2
        and effective_slots == 0
        and non_frost_orbs >= 2
    ):
        score -= 1.6 if non_frost_orbs == 2 else 2.2
        if cid in {"SPINNER", "CONSUMING_SHADOW"}:
            score -= 0.4
        if effective_focus >= 1:
            score -= 0.4
    # Lightning / Glass / Dark orbs
    if orb in ("Lightning", "Glass"):
        if effective_focus >= 1:
            score += 0.6
        if act == 1 and deck_stats["orbs"] < 4:
            score += 0.5
        if orb == "Lightning" and deck_stats["copies"].get("THUNDER", 0) > 0:
            score += 0.55
        if orb == "Glass" and deck_stats["glass"] == 0 and (deck_stats["copies"].get("COOLANT", 0) > 0 or deck_stats["copies"].get("COMPILE_DRIVER", 0) > 0):
            score += 0.45
    elif orb == "Dark":
        if deck_stats["frost"] >= 2 and deck_stats["dark"] == 0:
            score += 0.9
        elif deck_stats["dark"] >= 2:
            score -= 1.1

    # AoE importance in Act 1 & Act 2 multi-enemy fights
    if is_aoe:
        if act == 1:
            if deck_stats["aoe"] == 0:
                score += 1.5
            elif deck_stats["aoe"] == 1:
                score += 0.45
            else:
                score -= 0.7
        elif act == 2:
            if deck_stats["aoe"] == 0:
                score += 1.6
            elif deck_stats["aoe"] == 1:
                score += 0.75
            else:
                score -= 0.6
        else:
            if deck_stats["aoe"] == 0:
                score += 0.5

    # Act 1 frontload & survival floor: prioritize immediate damage/AoE and Frost/Block over slow setup
    non_starter_attacks = max(0, deck_stats["attacks"] - deck_stats["strikes"])
    non_starter_block = max(0, deck_stats["block"] - deck_stats["defends"])

    if act == 1:
        if cid in _ACT1_FRONTLOAD_ATTACK_IDS:
            if non_starter_attacks < 2:
                score += 1.35
            elif non_starter_attacks < 4:
                score += 0.75
            else:
                score += 0.25
        elif ctype == "attack" and tier >= 5.5:
            if non_starter_attacks == 0:
                score += 1.0
            elif non_starter_attacks == 1:
                score += 0.45

        if cid in _ACT1_SURVIVAL_BLOCK_IDS:
            if non_starter_block < 2:
                score += 1.25
            elif non_starter_block < 4:
                score += 0.65
            else:
                score += 0.25

        if cid in _SLOW_SETUP_IDS:
            # Slow setup cards hurt Act 1 survival before frontload & block floor are established
            lacks_floor = non_starter_attacks < 2 or non_starter_block < 2
            score -= 1.5 if lacks_floor else 0.75
    elif act >= 2 and ctype == "attack" and orb != "Frost" and not is_scaling:
        if act >= 3 and tier < 8.5:
            score -= 1.8 if orb is None else 1.1
        elif act == 2 and deck_stats["deck_size"] >= 17 and tier < 8.5 and not (is_aoe and deck_stats["aoe"] == 0):
            score -= 1.3 if orb is None else 0.8
    # Scaling & Boss readiness for other non-core scaling cards
    if is_scaling and not is_core_scaling and cid not in _SLOW_SETUP_IDS:
        if act >= 2 and deck_stats["scaling"] < 3:
            score += 0.65 * _SCALING_URGENCY
        elif act == 1 and deck_stats["scaling"] == 0 and non_starter_attacks >= 2 and non_starter_block >= 2:
            score += 0.5 * _SCALING_URGENCY
        elif deck_stats["scaling"] >= 4:
            score -= 1.0

    # Draw & Energy consistency
    if _is_draw_card(card, info):
        if deck_stats["deck_size"] >= 15 and deck_stats["draw"] < 3:
            score += 0.75
        elif deck_stats["draw"] < 2:
            score += 0.45
        elif deck_stats["draw"] >= 4:
            score -= 0.75

    if _is_energy_card(card, info):
        if deck_stats["expensive"] >= 3 and deck_stats["energy"] < 2:
            score += 0.9
        elif deck_stats["energy"] >= 2:
            score -= 0.9

    # Curve protection: avoid clogging hand with 2+ cost cards on 3 energy
    if cost >= 2 and deck_stats["energy"] == 0 and not has_snecko:
        if deck_stats["expensive"] >= 4 and tier < 8.5 and not is_core_scaling:
            score -= 1.6
        elif deck_stats["expensive"] >= 3 and tier < 7.2 and not is_core_scaling:
            score -= 0.9

    # 0-cost synergy check
    if cid in {"ALL_FOR_ONE", "SCRAPE", "FERAL", "ONE_FOR_ALL"}:
        if deck_stats["zero_cost"] >= 4:
            score += 1.2
        else:
            score -= 1.5

    # Boss-aware drafting adjustment
    if boss_key:
        score += _boss_card_bonus(boss_key, card, info, deck_stats, act=act, floor=floor)

    # Strict copy-count / max_copies enforcement
    if existing > 0:
        if max_copies <= 0:
            score -= 6.0
        elif cid in ("ECHO_FORM", "CAPACITOR") and existing == 1:
            # Allow 2nd copy with mild penalty (Aeonglass wins average 0.68 Echo Forms)
            score -= 1.5
        elif max_copies == 1 or cid in _STRICT_SINGLETON_SETUP_IDS:
            # Heavily penalize drafting a 2nd copy of any max_copies==1 card or slow setup power
            extra_setup_pen = 1.5 if cid in _STRICT_SINGLETON_SETUP_IDS else 0.0
            score -= (4.8 + extra_setup_pen) * existing
        elif existing >= max_copies:
            penalty = 3.0 if (is_perm_focus or cid in {"GLACIER", "SEEK"}) else 4.5
            score -= penalty * (existing - max_copies + 1)
        else:
            soft_pen = 0.35 if (is_perm_focus or orb == "Frost") else 0.85
            score -= soft_pen * existing

    return score



def _skip_threshold_for_deck(deck_size: int, act: int, deck_stats: dict[str, Any]) -> float:
    eff_sz = deck_size - max(-6.0, min(8.0, _TARGET_DECK_SIZE - 18.0))
    if eff_sz <= 13:
        thresh = 4.8
    elif eff_sz <= 16:
        thresh = 5.8
    elif eff_sz <= 19:
        thresh = 6.8
    elif eff_sz <= 22:
        thresh = 7.6
    elif eff_sz <= 25:
        thresh = 8.4
    else:
        thresh = 9.2

    if act >= 3 and eff_sz >= 18:
        thresh += 0.5

    return thresh + _SKIP_OFFSET

def choose_card_reward(
    state: dict[str, Any],
    card_info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> int | None:
    """Choose the best card from a card_reward decision, or None to skip."""
    cards = state.get("cards") or []
    if not cards:
        return None

    info_fn = _resolve_card_info_fn(card_info_fn)
    if _use_macro_ppo_enabled() and _macro_ppo_mode() == "direct":
        handled, ppo_pick = _choose_card_reward_with_macro_ppo(
            state, cards, bool(state.get("can_skip", True)), info_fn
        )
        if handled:
            return ppo_pick
    if _use_rust_macro_mcts_enabled():
        handled, mcts_pick = _choose_card_reward_with_rust_macro_mcts(
            state, cards, bool(state.get("can_skip", True)), info_fn
        )
        if handled:
            return mcts_pick
    player = state.get("player") or {}
    deck = player.get("deck") or []
    deck_stats = _analyze_deck(deck, info_fn)
    deck_size = int(player.get("deck_size") or deck_stats["deck_size"])
    deck_stats["deck_size"] = deck_size

    ctx = state.get("context") or {}
    act = int(ctx.get("act") or state.get("act") or 1)
    floor = int(ctx.get("floor") or state.get("floor") or 1)
    boss_key = _canonical_boss_key(ctx)
    relic_names = {str(r.get("name") or "").lower() for r in (player.get("relics") or []) if isinstance(r, dict)}
    can_skip = bool(state.get("can_skip", True))
    threshold = _skip_threshold_for_deck(deck_size, act, deck_stats)
    power_count = int(deck_stats.get("powers") or 0)
    core_scaling_count = int(deck_stats.get("core_scaling") or 0)
    orb_slot_count = int(deck_stats.get("orb_slots") or 0)

    best_any_idx: int | None = None
    best_any_score = float("-inf")
    best_pick_idx: int | None = None
    best_pick_score = float("-inf")
    net_bonuses = _score_card_reward_with_macro_net(state, cards, info_fn) if _use_net_enabled() else None
    real_deck_bonuses = (
        _score_card_reward_with_real_deck_net(state, cards)
        if _use_real_deck_net_enabled()
        else None
    )
    ppo_bonuses = (
        _score_card_reward_with_macro_ppo(state, cards, can_skip, info_fn)
        if (_use_macro_ppo_enabled() and _macro_ppo_mode() != "direct")
        else None
    )
    macro_v2_bonuses = (
        _score_card_reward_with_macro_value_v2(state, cards)
        if _use_macro_value_v2_enabled()
        else None
    )

    for i, card in enumerate(cards):
        info = _safe_card_info(card, info_fn)
        sc = _score_card_for_deck(card, info, deck_stats, act, floor, relic_names, boss_key=boss_key)
        if net_bonuses is not None:
            sc += net_bonuses[i]
        if real_deck_bonuses is not None:
            sc += real_deck_bonuses[i]
        if ppo_bonuses is not None:
            sc += ppo_bonuses[i]
        if macro_v2_bonuses is not None:
            sc += macro_v2_bonuses[i]
        idx = int(card.get("index", i))
        if sc > best_any_score:
            best_any_score = sc
            best_any_idx = idx

        # Never let low/mid-tier bloat sneak past lean-deck caps via synergy bonuses,
        # EXCEPT permanent Focus or needed Core Scaling Powers when our deck lacks scaling!
        cid = _normalize_id(card)
        tier = float(info.get("tier") or 4.0)
        effective_base_tier = (
            tier
            + (0.6 if card.get("upgraded") else 0.0)
            + (0.4 if card.get("enchantment") else 0.0)
        )
        orb = info.get("orb_channel")
        role = str(info.get("role") or "").lower()
        cost = _effective_card_cost(card)
        existing = deck_stats["copies"].get(cid, 0)
        max_copies = int(info.get("max_copies") if info.get("max_copies") is not None else 2)
        is_frost_card = orb == "Frost" or "frost" in role
        perm_focus = _is_focus_card(card, info)
        is_never_skip = (
            cid in _NEVER_SKIP_S_TIER_IDS
            and existing < max_copies
            and not (cid in _STRICT_SINGLETON_SETUP_IDS and existing > 0)
        ) or (
            cid == "HAILSTORM" and existing == 0 and deck_stats["frost"] >= 1
        ) or (
            cid in {"COOLHEADED", "HOLOGRAM"} and existing < 2 and (deck_stats["frost"] < 3 or deck_stats["draw"] < 3)
        )
        needed_core_scaling = (
            cid in _CORE_SCALING_IDS
            and (power_count < 2 or core_scaling_count < 3)
            and existing == 0
        )
        needed_frost = is_frost_card and deck_stats["frost"] < 3 and cost <= 2

        # Keep Frost, Focus & S-tier Core Scaling exemptions so we never skip win-cons
        card_threshold = threshold
        if is_never_skip or perm_focus:
            card_threshold -= 1.4
        elif deck_size <= 17:
            if needed_core_scaling:
                card_threshold -= 1.1
            elif needed_frost:
                card_threshold -= 0.85
        elif deck_size < 21 and (needed_core_scaling or needed_frost):
            card_threshold -= 0.7

        if sc >= card_threshold and sc > best_pick_score:
            best_pick_score = sc
            best_pick_idx = idx
    if not can_skip:
        return best_any_idx
    return best_pick_idx
def _score_upgrade_candidate(
    card: dict[str, Any],
    info: dict[str, Any],
    deck_stats: dict[str, Any],
) -> float:
    if _is_curse_or_status(card):
        return -1000.0

    cid = _normalize_id(card)
    upg_prio = float(info.get("upgrade_priority") if info.get("upgrade_priority") is not None else (info.get("tier") or 4.0))

    # Starters (Strike / Defend) strictly at the bottom of upgrade priority
    if _is_strike(card):
        return -20.0 + upg_prio * 0.5
    if _is_defend(card):
        return -15.0 + upg_prio * 0.5

    # Primary driver: upgrade_priority (weighted strongly so it governs ordering)
    score = upg_prio * 2.2

    # Explicit high-impact core upgrade bonuses (STS2 Defect pool; Echo Form demoted)
    core_bonuses = {
        "DEFRAGMENT": 4.6,
        "BIASED_COGNITION": 4.0,
        "LOOP": 3.8,
        "GLACIER": 3.6,
        "COOLANT": 3.4,
        "VOLTAIC": 3.4,
        "SHATTER": 3.4,
        "HAILSTORM": 3.2,
        "THUNDER": 3.2,
        "NULL": 3.0,
        "DARKNESS": 3.0,
        "SIGNAL_BOOST": 3.0,
        "COOLHEADED": 3.0,
        "BUFFER": 2.8,
        "ZAP": 2.6,
        "HOLOGRAM": 2.0,
        "DUALCAST": 2.0,
        "CAPACITOR": 2.0,
        "QUADCAST": 1.8,
    }
    if cid in core_bonuses:
        score += core_bonuses[cid]
    elif cid in _UPGRADE_HIGH_IDS:
        score += 1.0

    if _is_focus_card(card, info):
        score += 2.2
    elif info.get("orb_channel") == "Frost":
        score += 0.9
    elif info.get("is_aoe"):
        score += 0.7

    # Concrete upgrade delta from after_upgrade
    after = card.get("after_upgrade")
    if isinstance(after, dict):
        old_cost = int(card.get("cost") or 0)
        new_cost = after.get("cost")
        if new_cost is not None and int(new_cost) < old_cost:
            cost_drop = old_cost - int(new_cost)
            # 1 -> 0 cost is huge (Zap, Dualcast, etc.)
            score += 2.2 * cost_drop + (0.9 if int(new_cost) == 0 else 0.0)

        old_stats = card.get("stats") or {}
        new_stats = after.get("stats") or {}
        if isinstance(old_stats, dict) and isinstance(new_stats, dict):
            for k, new_val in new_stats.items():
                if not isinstance(new_val, (int, float)):
                    continue
                old_val = old_stats.get(k, 0)
                if not isinstance(old_val, (int, float)):
                    continue
                delta = new_val - old_val
                if delta <= 0:
                    continue
                kl = k.lower()
                if "focus" in kl:
                    score += 2.0 * delta
                elif "card" in kl or "draw" in kl:
                    score += 1.2 * delta
                elif "repeat" in kl or "slot" in kl or "orb" in kl:
                    score += 1.1 * delta
                elif "block" in kl:
                    score += 0.25 * delta
                elif "damage" in kl:
                    score += 0.20 * delta

        removed_kws = {str(k).lower() for k in (after.get("removed_keywords") or [])}
        added_kws = {str(k).lower() for k in (after.get("added_keywords") or [])}
        if "exhaust" in removed_kws:
            score += 1.2
        if "ethereal" in removed_kws and cid != "ECHO_FORM":
            score += 1.8
        if "innate" in added_kws and (_is_focus_card(card, info) or info.get("is_scaling") or info.get("orb_channel") == "Frost"):
            score += 0.8

    return score


def _score_removal_candidate(
    card: dict[str, Any],
    info: dict[str, Any],
    deck_stats: dict[str, Any],
) -> float:
    """Higher score = MORE desirable to remove or transform.

    Strictly prioritizes: Curse/Status > Strike > Defend > lowest-tier card.
    """
    # Band 1 (1000+): Curses & Statuses always removed first
    if _is_curse_or_status(card):
        return 1000.0 + _bane_harm_score(card, deck_stats=deck_stats)

    upgraded = bool(card.get("upgraded"))
    enchanted = bool(card.get("enchantment"))
    tier = float(info.get("tier") or 4.0)

    # Band 2 (500-540): Strikes strictly before Defends and non-starters
    if _is_strike(card):
        base = 530.0 if not upgraded else 515.0
        return base - (5.0 if enchanted else 0.0)

    # Band 3 (300-340): Defends strictly before non-starters
    if _is_defend(card):
        base = 330.0 if not upgraded else 315.0
        return base - (5.0 if enchanted else 0.0)

    # Band 4 (< 200): Non-starter cards strictly ordered by lowest tier first
    score = 150.0 - tier * 12.0
    if upgraded:
        score -= 6.0
    if enchanted:
        score -= 8.0
    if _is_focus_card(card, info) or info.get("orb_channel") == "Frost":
        score -= 20.0
    return score

def _score_neow_combo(
    combo: tuple[int, ...],
    cards: list[dict[str, Any]],
    infos: list[dict[str, Any]],
    boss_key: str = "",
) -> float:
    total = 0.0
    has_focus = False
    has_frost = False
    has_orb = False
    has_draw = False
    has_energy = False
    has_frontload = False
    has_aoe = False
    has_block = False
    has_scaling = False
    power_count = 0
    orb_card_count = 0
    orb_types_added: set[str] = {"Lightning"}  # Starter Cracked Core + Zap
    expensive_count = 0
    heavy_count = 0  # effective cost >= 3 (including Refract, Meteor Strike, Tempest, Ice Lance, Sunder, Echo Form)
    ultra_heavy_count = 0  # cost >= 4 (e.g. Meteor Strike)
    slow_setup_count = 0
    roles: set[str] = set()
    ids_seen: Counter[str] = Counter()

    # Track distinct card indices covering the 3 balanced package pillars:
    # (1) Frontload / AoE, (2) Frost / Block, (3) Focus / Orb / Draw / Scaling
    frontload_aoe_idxs: set[int] = set()
    frost_block_idxs: set[int] = set()
    engine_idxs: set[int] = set()

    for idx in combo:
        card = cards[idx]
        info = infos[idx]
        if _is_negative_or_bane_card(card):
            total -= 50.0
            continue

        cid = _normalize_id(card)
        ids_seen[cid] += 1

        tier = float(info.get("tier") or 4.0)
        total += tier
        if card.get("upgraded"):
            total += 0.9
        if card.get("enchantment"):
            total += 0.6

        role = str(info.get("role") or "").lower()
        roles.add(role)
        orb = info.get("orb_channel")
        ctype = str(card.get("type") or "").lower()
        raw_cost = _safe_int_cost(card)
        eff_cost = _effective_card_cost(card)

        if os.environ.get("STS2_ACT_PHASED_TIERS", "1").strip().lower() not in ("0", "false", "no", "off"):
            _a1_adj = {
                "REFRACT": 1.5,
                "ICE_LANCE": 1.2,
                "NULL": 1.0,
                "GLASSWORK": 1.1,
                "SHADOW_SHIELD": 0.9,
                "COLD_SNAP": 0.6,
                "CHARGE_BATTERY": 0.5,
                "BARRAGE": -1.3,
                "TURBO": -0.9,
                "HOLOGRAM": -0.8,
                "SKIM": -0.6,
                "SWEEPING_BEAM": -1.0,
                "HYPERBEAM": -1.5,
                "SYNTHESIS": -1.5,
            }.get(cid, 0.0)
            total += _a1_adj

        if ctype == "power":
            power_count += 1
        if cid != "ECHO_FORM":
            if eff_cost >= 2:
                expensive_count += 1
            if eff_cost >= 3:
                heavy_count += 1
        if raw_cost >= 4:
            ultra_heavy_count += 1

        if cid in _SLOW_SETUP_IDS and cid != "ECHO_FORM":
            slow_setup_count += 1
        if cid in _TEMP_FOCUS_IDS:
            total -= 1.3

        # Proven Act 1+2 Neow carries vs Floor-0 underperformers
        _neow_carry_bonuses = {
            "ECHO_FORM": 2.2,
            "DEFRAGMENT": 2.2,
            "GLACIER": 1.6,
            "COOLANT": 1.5,
            "MODDED": 1.5,
            "ICE_LANCE": 1.4,
            "BIASED_COGNITION": 1.2,
            "SHADOW_SHIELD": 1.0,
            "COLD_SNAP": 0.8,
            "LIGHTNING_ROD": 0.6,
            "SUNDER": 0.6,
            "DOOM_AND_GLOOM": 0.6,
            "GO_FOR_THE_EYES": 0.4,
            "SKIM": -0.5,
            "SWEEPING_BEAM": -0.6,
            "SYNTHESIS": -0.6,
            "BUFFER": -0.8,
        }
        if cid in _neow_carry_bonuses:
            total += _neow_carry_bonuses[cid]
        if boss_key:
            total += _boss_card_bonus(boss_key, card, info)

        if _is_focus_card(card, info):
            has_focus = True
            engine_idxs.add(idx)
        if orb == "Frost" or "frost" in role:
            has_frost = True
            has_block = True
            orb_types_added.add("Frost")
            frost_block_idxs.add(idx)
            engine_idxs.add(idx)
        if orb is not None or int(info.get("orb_count") or 0) > 0:
            has_orb = True
            orb_card_count += 1
            if orb:
                orb_types_added.add(str(orb))
            if cid == "RAINBOW":
                orb_types_added.update(("Lightning", "Frost", "Dark"))
            engine_idxs.add(idx)
        if _is_draw_card(card, info) or cid in {"SEEK", "HOLOGRAM"}:
            has_draw = True
            engine_idxs.add(idx)
        if _is_energy_card(card, info):
            has_energy = True

        if info.get("is_aoe"):
            has_aoe = True
            has_frontload = True
            frontload_aoe_idxs.add(idx)
        if cid in _ACT1_FRONTLOAD_ATTACK_IDS or cid == "LIGHTNING_ROD" or (ctype == "attack" and tier >= 5.5 and raw_cost <= 3):
            has_frontload = True
            frontload_aoe_idxs.add(idx)

        if (
            cid in _ACT1_SURVIVAL_BLOCK_IDS
            or cid in {"BUFFER", "HOLOGRAM", "SELF_REPAIR"}
            or "block" in role
            or ((card.get("stats") or {}).get("block", 0) or 0) > 0
        ):
            has_block = True
            frost_block_idxs.add(idx)

        if info.get("is_scaling"):
            has_scaling = True

    # Combo-level synergy & anti-trap checks in Neow (starter deck has 0 Powers, 1 Lightning orb)
    if ids_seen.get("SIGNAL_BOOST", 0) > 0:
        total += 0.6 if power_count >= 1 else -3.6
    if ids_seen.get("SUBROUTINE", 0) > 0:
        total += 0.2 if power_count >= 2 else -3.4
    if ids_seen.get("HAILSTORM", 0) > 0:
        total += 2.2 if has_frost else -1.8
    if ids_seen.get("COOLANT", 0) > 0:
        total += 0.8 * min(len(orb_types_added), 4)
    if ids_seen.get("COMPILE_DRIVER", 0) > 0:
        total += 0.5 if len(orb_types_added) >= 3 else (-0.2 if len(orb_types_added) == 2 else -1.4)
    if ids_seen.get("SHATTER", 0) > 0:
        total += 1.0 if orb_card_count >= 2 else (-0.9 if orb_card_count == 0 else 0.0)
    if ids_seen.get("CAPACITOR", 0) > 0:
        # +2 orb slots in Neow delays evoking starter Lightning unless paired with orb generators
        if orb_card_count == 0:
            total -= 2.0
        elif orb_card_count == 1:
            total -= 1.0
        if not has_frontload or not has_block:
            total -= 0.8

    # Package synergy & balanced 3-pillar bonuses:
    # Pillar 1: Frontload / AoE, Pillar 2: Frost / Block, Pillar 3: Focus / Orb / Scaling
    if has_focus and has_frost:
        total += 3.6
    elif has_focus and has_orb:
        total += 3.0
    elif has_focus:
        total += 1.8  # Defect starts with Zap + Cracked Core, so Focus is already strong

    if has_frontload:
        total += 1.9
    else:
        total -= 1.8  # Entering Act 1 with 0 damage cards loses to Bygone Effigy / Byrdonis / Vantom
    if has_aoe:
        total += 1.0
    if has_frost:
        total += 2.2
    elif has_block:
        total += 1.1
    else:
        total -= 1.4  # Need defensive floor for Act 1 Elites/Boss
    if has_orb or has_draw or has_scaling:
        total += 1.2
    if has_draw:
        total += 0.5

    has_pillar_1 = bool(frontload_aoe_idxs)
    has_pillar_2 = bool(frost_block_idxs)
    has_pillar_3 = bool(engine_idxs)
    if has_pillar_1 and has_pillar_2 and has_pillar_3:
        # Strong reward for a complete balanced 3-card starter package
        total += 2.8
        if len(frontload_aoe_idxs | frost_block_idxs | engine_idxs) == len(combo):
            total += 0.6

    total += 0.45 * len(roles)

    # Curve discipline: strongly penalize multiple 3+ cost / X-cost cards in Neow (3 starting energy!)
    if heavy_count >= 3:
        total -= 12.0
    elif heavy_count == 2:
        total -= 6.0
    elif heavy_count == 1 and expensive_count >= 3:
        total -= 4.5

    if expensive_count >= 3 and heavy_count == 0:
        total -= 3.5
    elif expensive_count == 2 and heavy_count <= 1:
        total -= 1.3

    # Meteor Strike (5-cost) without energy generation is unplayable in Act 1
    if ultra_heavy_count >= 1 and not has_energy:
        total -= 4.0 * ultra_heavy_count

    # Avoid drafting multiple slow setup cards in Neow before Act 1 combat floor exists
    if slow_setup_count >= 2:
        total -= 2.5 * (slow_setup_count - 1)
    elif slow_setup_count == 1 and (not has_frontload or not has_block):
        total -= 1.2

    # Slight penalty for duplicate picks in initial draft unless Focus/Glacier
    for cid, cnt in ids_seen.items():
        if cnt > 1 and cid not in {"DEFRAGMENT", "BIASED_COGNITION", "GLACIER"}:
            total -= 1.5 * (cnt - 1)

    return total

def _normalize_enchantment_id(raw: Any) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if " / " in s:
        s = s.split(" / ", 1)[0].strip()
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    s = s.upper().replace("'", "").replace("’", "")
    return s.replace(" ", "_").replace("-", "_")


def _record_blitz_shop_action(context: dict[str, Any], entry: dict[str, Any]) -> None:
    loc = (context.get("act"), context.get("floor"))
    etype = str(entry.get("type") or "")
    ench = _normalize_enchantment_id(entry.get("enchantment") or entry.get("enchantment_name") or "")
    if not ench and "glam" in etype.lower():
        ench = "GLAM"
    _SHOP_CONTEXT.last_loc = loc
    _SHOP_CONTEXT.last_type = etype
    _SHOP_CONTEXT.last_enchantment = ench
    _SHOP_CONTEXT.last_enchantment_amount = int(entry.get("enchantment_amount") or 1)


def _get_blitz_shop_hint(context: dict[str, Any]) -> str:
    loc = (context.get("act"), context.get("floor"))
    if getattr(_SHOP_CONTEXT, "last_loc", None) == loc:
        return str(getattr(_SHOP_CONTEXT, "last_type", "") or "")
    return ""


_ANCIENT_TRANSFORM_RELICS = frozenset({"ASTROLABE", "NEW_LEAF", "CLAWS"})
_ANCIENT_REMOVE_RELICS = frozenset({
    "EMPTY_CAGE",
    "BIIIG_HUG",
    "PRESERVED_FOG",
    "PRECISE_SCISSORS",
    "PRECARIOUS_SHEARS",
    "PAELS_TOOTH",
})
_ANCIENT_UPGRADE_RELICS = frozenset({"YUMMY_COOKIE", "POMANDER"})
_ANCIENT_ENCHANT_RELICS = frozenset({"ELECTRIC_SHRYMP", "TRI_BOOMERANG", "PAELS_GROWTH"})


def _record_event_action(context: dict[str, Any], option: dict[str, Any]) -> None:
    loc = (context.get("act"), context.get("floor"))
    key = _extract_event_option_relic_key(option)
    hint = ""
    if key in _ANCIENT_TRANSFORM_RELICS:
        hint = "transform"
    elif key in _ANCIENT_REMOVE_RELICS:
        hint = "remove"
    elif key in _ANCIENT_UPGRADE_RELICS:
        hint = "upgrade"
    elif key in _ANCIENT_ENCHANT_RELICS:
        hint = "enchant"
    _EVENT_CONTEXT.last_loc = loc
    _EVENT_CONTEXT.last_key = key
    _EVENT_CONTEXT.last_hint = hint


def _get_event_hint(context: dict[str, Any]) -> str:
    loc = (context.get("act"), context.get("floor"))
    if getattr(_EVENT_CONTEXT, "last_loc", None) == loc:
        return str(getattr(_EVENT_CONTEXT, "last_hint", "") or "")
    return ""

_KNOWN_ENCHANTMENT_IDS = (
    "ROYALLY_APPROVED",
    "SLUMBERING_ESSENCE",
    "TEZCATARAS_EMBER",
    "SOULS_POWER",
    "PERFECT_FIT",
    "CORRUPTED",
    "VIGOROUS",
    "MOMENTUM",
    "INSTINCT",
    "SLITHER",
    "NIMBLE",
    "SPIRAL",
    "ADROIT",
    "STEADY",
    "IMBUED",
    "SHARP",
    "SWIFT",
    "GOOPY",
    "CLONE",
    "GLAM",
    "SOWN",
    "INKY",
)


def _get_blitz_shop_enchantment(state: dict[str, Any], context: dict[str, Any]) -> str:
    """Resolve the active enchantment ID for a card_select prompt (Blitz shop or explicit state)."""
    explicit = _normalize_enchantment_id(state.get("enchantment") or state.get("enchantment_name") or "")
    if explicit:
        return explicit

    loc = (context.get("act"), context.get("floor"))
    if getattr(_SHOP_CONTEXT, "last_loc", None) == loc:
        tracked = str(getattr(_SHOP_CONTEXT, "last_enchantment", "") or "")
        if tracked:
            return tracked
        last_type = str(getattr(_SHOP_CONTEXT, "last_type", "") or "").lower()
        if "glam" in last_type:
            return "GLAM"

    # Fallback: parse known enchantment names from prompt/title if provided
    prompt = " ".join(
        str(state.get(k) or "")
        for k in ("prompt", "_select_hint", "source", "title", "reason")
    )
    if prompt:
        norm_prompt = _normalize_enchantment_id(prompt)
        for ench_id in _KNOWN_ENCHANTMENT_IDS:
            if ench_id in norm_prompt:
                return ench_id
    return ""


# Enchantment target affinity tables (from STS2 v0.113.1 game_reference.md)
_ENCH_MULTI_HIT_ATTACK_IDS = {
    "BARRAGE", "GUNK_UP", "REFRACT", "UPROAR", "RIP_AND_TEAR", "HELIX_DRILL",
}
_ENCH_SPAM_ATTACK_IDS = {
    "CLAW", "FTL", "MOMENTUM_STRIKE", "GO_FOR_THE_EYES", "BEAM_CELL",
    "TESLA_COIL", "HELIX_DRILL", "ADAPTIVE_STRIKE",
}
_ENCH_AOE_ATTACK_IDS = {
    "SWEEPING_BEAM", "SHATTER", "DOOM_AND_GLOOM", "HYPERBEAM",
}
_ENCH_BIG_NUKE_ATTACK_IDS = {
    "SUNDER", "METEOR_STRIKE", "ICE_LANCE", "HYPERBEAM", "REFRACT",
    "ADAPTIVE_STRIKE", "DOOM_AND_GLOOM", "SYNTHESIS", "CORE_SURGE", "ROCKET_PUNCH",
}
_ENCH_BLOCK_TARGET_IDS = {
    "BOOST_AWAY", "COOLHEADED", "GLASSWORK", "GLACIER", "REINFORCED_BODY",
    "CHARGE_BATTERY", "EQUILIBRIUM", "HOLOGRAM", "AUTO_SHIELDS", "SHADOW_SHIELD",
    "LEAP", "COMPACT", "FIGHT_THROUGH", "BOOT_SEQUENCE", "GENETIC_ALGORITHM",
    "LIGHTNING_ROD",
}
_ENCH_REPLAY_PRIME_IDS = {
    "DEFRAGMENT", "ECHO_FORM", "BIASED_COGNITION", "CAPACITOR", "SPINNER",
    "ELECTRODYNAMICS", "BUFFER", "GLACIER", "SEEK", "SHATTER", "REFRACT",
    "COOLANT", "HAILSTORM", "THUNDER", "LOOP", "FISSION", "CONSUMING_SHADOW",
    "QUADCAST", "SELF_REPAIR", "ICE_LANCE", "GENETIC_ALGORITHM", "RAINBOW",
}
_ENCH_RETAIN_PRIME_IDS = {
    "BUFFER", "SHATTER", "BIASED_COGNITION", "SIGNAL_BOOST", "CORE_SURGE",
    "VOLTAIC", "FISSION", "SEEK", "REINFORCED_BODY", "EQUILIBRIUM",
    "SUPERCRITICAL", "SUNDER", "DUALCAST", "QUADCAST", "HOLOGRAM",
}
_ENCH_EXHAUST_PRIME_IDS = {
    "SEEK", "FISSION", "CORE_SURGE", "GENETIC_ALGORITHM", "SUPERCRITICAL",
    "CHILL", "BOOT_SEQUENCE", "RAINBOW", "REBOOT", "WHITE_NOISE",
    "SCAVENGE", "SELF_REPAIR", "DOUBLE_ENERGY",
}
_ENCH_INNATE_SETUP_IDS = {
    "DEFRAGMENT", "BIASED_COGNITION", "SEEK", "ECHO_FORM", "ELECTRODYNAMICS",
    "SPINNER", "CAPACITOR", "BUFFER", "LOOP", "COOLANT", "HAILSTORM",
    "THUNDER", "GLACIER", "CONSUMING_SHADOW", "SELF_REPAIR",
}


def _score_enchant_candidate(
    card: dict[str, Any],
    info: dict[str, Any],
    enchantment: str,
    deck_stats: dict[str, Any],
    relic_names: set[str],
) -> float:
    """Score how well a card benefits from a specific STS2 Enchantment."""
    if _is_negative_or_bane_card(card):
        return -1000.0

    cid = _normalize_id(card)
    ctype = str(card.get("type") or "").lower()
    cost = _safe_int_cost(card)
    eff_cost = _effective_card_cost(card)
    tier = float(info.get("tier") or 4.0)
    desc = str(card.get("description") or "").lower()
    keywords = {str(k).lower() for k in (card.get("keywords") or [])}
    stats = card.get("stats") if isinstance(card.get("stats"), dict) else {}
    dmg_stat = float(stats.get("damage") or 0)
    block_stat = float(stats.get("block") or 0)
    has_exhaust = "exhaust" in keywords or "exhaust." in desc or "exhaust\n" in desc or desc.endswith("exhaust")
    has_retain = "retain" in keywords or "retain" in desc
    has_innate = "innate" in keywords or "innate" in desc

    score = tier * 1.4
    if card.get("upgraded"):
        score += 1.0
    # Avoid overwriting an existing enchantment (cards can only hold 1 enchantment)
    if card.get("enchantment"):
        score -= 5.0

    is_starter_strike = _is_strike(card)
    is_starter_defend = _is_defend(card)
    if is_starter_strike:
        score -= 7.0
    elif is_starter_defend:
        score -= 6.5

    ench = _normalize_enchantment_id(enchantment)

    # --- Damage enchantments ---
    if ench == "SHARP":
        # +X damage on every hit: premier on multi-hit and low-cost repeatable attacks
        if ctype != "attack":
            score -= 12.0
        if cid in _ENCH_MULTI_HIT_ATTACK_IDS:
            score += 9.5
        elif cid in _ENCH_SPAM_ATTACK_IDS:
            score += 7.0
        elif cid in _ENCH_AOE_ATTACK_IDS or info.get("is_aoe"):
            score += 6.0
        elif ctype == "attack":
            score += 3.5 + (2.0 if cost <= 1 else 0.0)
        if "times" in desc or "×" in desc:
            score += 3.5

    elif ench == "VIGOROUS":
        # First time played deals +X damage: AoE, multi-hit, or frontload openers
        if ctype != "attack":
            score -= 12.0
        if cid in _ENCH_AOE_ATTACK_IDS or info.get("is_aoe"):
            score += 8.0
        if cid in _ENCH_MULTI_HIT_ATTACK_IDS:
            score += 7.5
        if cid in {"SUNDER", "BALL_LIGHTNING", "CORE_SURGE", "COLD_SNAP", "FTL"}:
            score += 5.5
        if cost <= 2 and ctype == "attack":
            score += 2.0

    elif ench == "INSTINCT":
        # Attack damage is doubled: highest base-damage Attacks
        if ctype != "attack":
            score -= 15.0
        if cid in _ENCH_BIG_NUKE_ATTACK_IDS:
            score += 9.0
        if dmg_stat > 0:
            score += min(dmg_stat * 0.45, 11.0)
        if cid in _ENCH_AOE_ATTACK_IDS or info.get("is_aoe"):
            score += 3.0

    elif ench == "CORRUPTED":
        # +50% damage, lose 2 HP: put on high-damage finishers played once, NOT 0-cost spam
        if ctype != "attack":
            score -= 15.0
        if cid in _ENCH_BIG_NUKE_ATTACK_IDS:
            score += 8.5
        if dmg_stat > 0:
            score += min(dmg_stat * 0.35, 9.0)
        if cid in _ENCH_SPAM_ATTACK_IDS or cost == 0:
            score -= 6.0

    elif ench == "MOMENTUM":
        # +X damage this combat each time played: spammy 0E / repeatable Attacks
        if ctype != "attack":
            score -= 12.0
        if cid in _ENCH_SPAM_ATTACK_IDS:
            score += 9.0
        elif cid in _ENCH_MULTI_HIT_ATTACK_IDS:
            score += 6.5
        if cost == 0 and ctype == "attack":
            score += 4.5
        elif cost == 1 and ctype == "attack":
            score += 2.0
        if has_exhaust:
            score -= 8.0

    elif ench == "INKY":
        # Applies Weak (AoE if card targets AllEnemies): AoE Attacks first!
        if cid in _ENCH_AOE_ATTACK_IDS or info.get("is_aoe"):
            score += 9.5
        elif ctype == "attack" and cost <= 1:
            score += 4.5
        elif ctype == "attack":
            score += 2.5
        if cid == "GO_FOR_THE_EYES":
            score -= 2.5  # already applies Weak

    elif ench == "TEZCATARAS_EMBER":
        # Costs 0, +X damage, Eternal: put on the most expensive high-impact Attacks
        if ctype != "attack":
            score -= 10.0
        if cid in {"METEOR_STRIKE", "SUNDER", "ICE_LANCE", "REFRACT", "HYPERBEAM", "DOOM_AND_GLOOM", "FLAK_CANNON", "UPROAR"}:
            score += 9.5
        score += eff_cost * 3.8
        if dmg_stat > 0:
            score += min(dmg_stat * 0.25, 5.0)

    # --- Block enchantments ---
    elif ench == "NIMBLE":
        # +X Block on this card: cheap/repeatable/core Block cards
        has_block_effect = block_stat > 0 or cid in _ENCH_BLOCK_TARGET_IDS or "block" in desc
        if not has_block_effect:
            score -= 12.0
        if cid in _ENCH_BLOCK_TARGET_IDS:
            score += 7.5
        if cost <= 1 and has_block_effect:
            score += 3.5  # played more often -> more total Block
        if cid in {"GLACIER", "REINFORCED_BODY", "HOLOGRAM", "EQUILIBRIUM", "CHARGE_BATTERY", "BOOST_AWAY", "GLASSWORK"}:
            score += 3.0
        if has_exhaust and cid != "GENETIC_ALGORITHM":
            score -= 3.5

    elif ench == "ADROIT":
        # Adds "Gain X Block" to this card: 0-cost or frequently played Attacks/Skills
        if cid in {"CLAW", "FTL", "MOMENTUM_STRIKE", "COOLHEADED", "ZAP", "DUALCAST", "TESLA_COIL", "GO_FOR_THE_EYES", "SKIM", "BALL_LIGHTNING", "COLD_SNAP", "HOTFIX"}:
            score += 7.5
        if cost == 0:
            score += 5.0
        elif cost == 1 and ctype in ("attack", "skill"):
            score += 2.5
        if ctype == "power" or has_exhaust:
            score -= 5.0  # only played once per fight

    elif ench == "GOOPY":
        # Gains Exhaust; permanently +1 Block each play: cheap Block cards we don't mind exhausting
        if cid in {"LEAP", "CHARGE_BATTERY", "AUTO_SHIELDS", "BOOT_SEQUENCE", "SHADOW_SHIELD", "GLASSWORK", "BOOST_AWAY", "FIGHT_THROUGH"}:
            score += 6.5
        elif block_stat > 0 and cost <= 1:
            score += 4.5
        if cid in {"GLACIER", "COOLHEADED", "HOLOGRAM", "REINFORCED_BODY", "EQUILIBRIUM"}:
            score -= 4.0  # adding Exhaust hurts core repeatable block engines
        if is_starter_defend:
            score += 4.5  # making Defend scale + exhaust is actually decent vs ruining a key card

    # --- Replay enchantments (Glam / Spiral) ---
    elif ench in {"GLAM", "SPIRAL"}:
        # Replay: highest-impact playable cards (Powers > Glacier/Seek/Shatter/Refract/Orb engines)
        if cid in _ENCH_REPLAY_PRIME_IDS:
            score += 8.0
        if _is_focus_card(card, info):
            score += 5.5
        elif cid in _CORE_SCALING_IDS:
            score += 4.5
        elif ctype == "power":
            score += 3.2
        elif info.get("orb_channel") == "Frost" or cid in {"SEEK", "SHATTER", "FISSION", "QUADCAST", "REFRACT"}:
            score += 3.5
        # Spiral replays EVERY time played, so repeatable non-Power Skills/Attacks gain extra value too
        if ench == "SPIRAL" and ctype in ("skill", "attack") and not has_exhaust and tier >= 7.5:
            score += 2.5
        if cid in {"METEOR_STRIKE", "ECHO_FORM"} and ench == "GLAM" and cost >= 3:
            # Echo Form played twice gives 2 Echo stacks (insane!), Meteor Strike gives 6 Plasma if affordable
            if cid == "ECHO_FORM":
                score += 2.5
            elif deck_stats.get("energy", 0) == 0:
                score -= 3.5  # unplayable 5E card wastes Glam if we can never cast it

    # --- Draw / Energy / Cost-reduction enchantments ---
    elif ench == "SWIFT":
        # First time played, draw X card(s): 0-cost cards and turn-1 staples
        if cost == 0:
            score += 8.0
        elif cost == 1:
            score += 3.5
        elif cost >= 3:
            score -= 3.0
        if cid in {"ZAP", "DUALCAST", "BOOST_AWAY", "HOTFIX", "TURBO", "SUPERCRITICAL", "CHILL", "BOOT_SEQUENCE", "COOLHEADED", "DEFRAGMENT", "SEEK", "FTL", "GO_FOR_THE_EYES", "MODDED"}:
            score += 5.0

    elif ench == "SOWN":
        # First time played each combat, gain X Energy: 0-1E turn-1 staples
        if cid in {"ZAP", "COOLHEADED", "DEFRAGMENT", "SEEK", "BALL_LIGHTNING", "COLD_SNAP", "GLASSWORK", "SPINNER", "LOOP", "THUNDER", "HAILSTORM", "COOLANT", "CHILL"}:
            score += 7.0
        if cost == 0:
            score += 6.0
        elif cost == 1:
            score += 4.0
        elif cost >= 3:
            score -= 3.5

    elif ench == "SLITHER":
        # When drawn, randomize cost 0..3: ONLY put on 2-3E+ cards! NEVER 0-1E cards!
        if eff_cost >= 4:
            score += 14.0
        elif eff_cost == 3:
            score += 12.0
        elif eff_cost == 2:
            score += 7.5
        elif eff_cost == 1:
            score -= 14.0
        else:
            score -= 22.0
        if cid in {"ECHO_FORM", "METEOR_STRIKE", "ICE_LANCE", "REFRACT", "VOLTAIC", "SUNDER", "GLACIER", "ELECTRODYNAMICS", "CONSUMING_SHADOW", "BUFFER", "CREATIVE_AI", "HYPERBEAM", "DOOM_AND_GLOOM"}:
            score += 4.5

    elif ench == "SLUMBERING_ESSENCE":
        # If in hand at EOT, cost -1 until played: high-cost core cards (great with Equilibrium/Pyramid)
        score += eff_cost * 4.5
        if eff_cost <= 1:
            score -= 8.0
        if cid in {"ECHO_FORM", "METEOR_STRIKE", "ICE_LANCE", "REFRACT", "VOLTAIC", "SUNDER", "GLACIER", "ELECTRODYNAMICS", "BUFFER", "CONSUMING_SHADOW", "HYPERBEAM"}:
            score += 5.5
        if any("pyramid" in r for r in relic_names) or deck_stats["copies"].get("EQUILIBRIUM", 0) > 0:
            if eff_cost >= 2:
                score += 2.5

    elif ench == "IMBUED":
        # Auto-played for free at start of combat: expensive Powers & high-impact setup
        if cid in {"ECHO_FORM", "CREATIVE_AI", "ELECTRODYNAMICS", "CAPACITOR", "SPINNER", "DEFRAGMENT", "BIASED_COGNITION", "BUFFER", "COOLANT", "LOOP", "HAILSTORM", "THUNDER", "CONSUMING_SHADOW"}:
            score += 9.0
        if ctype == "power":
            score += 5.0
        score += eff_cost * 3.0
        if cid in {"METEOR_STRIKE", "GLACIER", "ICE_LANCE", "SELF_REPAIR"}:
            score += 4.5

    # --- Utility / Retention / Exhaust-removal / Cloning enchantments ---
    elif ench == "STEADY":
        # Gains Retain: situational/combo/defense cards
        if has_retain:
            score -= 10.0  # redundant
        if cid in _ENCH_RETAIN_PRIME_IDS:
            score += 8.5
        if info.get("orb_channel") == "Frost" or "block" in str(info.get("role") or "").lower():
            score += 3.0
        if cid in {"CORE_SURGE", "BIASED_COGNITION"}:
            score += 2.5

    elif ench == "ROYALLY_APPROVED":
        # Gains Innate + Retain: key setup Powers & Seek
        if cid in _ENCH_INNATE_SETUP_IDS:
            score += 9.0
        if _is_focus_card(card, info) or cid in _CORE_SCALING_IDS:
            score += 4.5
        if has_innate and has_retain:
            score -= 8.0

    elif ench == "SOULS_POWER":
        # Loses Exhaust: strong Exhaust cards ONLY
        if cid in _ENCH_EXHAUST_PRIME_IDS:
            score += 11.0
        elif has_exhaust:
            score += 7.5
        else:
            score -= 12.0

    elif ench == "PERFECT_FIT":
        # Placed on top of Draw Pile when shuffled: key scaling/draw/Frost
        if cid in {"SEEK", "DEFRAGMENT", "BIASED_COGNITION", "SKIM", "GLACIER", "COOLHEADED", "ECHO_FORM", "BUFFER", "SHATTER", "SPINNER", "ELECTRODYNAMICS"}:
            score += 8.0
        if _is_focus_card(card, info) or cid in _CORE_SCALING_IDS:
            score += 3.5
        if has_exhaust:
            score -= 6.0  # exhausted cards never reshuffle!

    elif ench == "CLONE":
        # Can be duplicated at Rest Sites: best scaling / upgraded win-con
        if cid in {"DEFRAGMENT", "BIASED_COGNITION", "GLACIER", "SEEK", "ECHO_FORM", "BUFFER", "COOLHEADED", "ELECTRODYNAMICS", "SPINNER", "SHATTER", "COOLANT", "HAILSTORM"}:
            score += 8.5
        if card.get("upgraded"):
            score += 2.5
        if _is_focus_card(card, info):
            score += 4.0

    else:
        # Unknown / generic enchantment: favor highest-impact non-starter playable cards
        if _is_focus_card(card, info):
            score += 3.0
        elif cid in _CORE_SCALING_IDS:
            score += 2.2
        elif info.get("orb_channel") == "Frost" or info.get("is_aoe"):
            score += 1.5

    return score


def _detect_select_mode(
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    deck: list[dict[str, Any]],
    min_select: int,
    max_select: int,
) -> str:
    ctx = state.get("context") or {}
    room_type = str(ctx.get("room_type") or state.get("room_type") or "").lower()
    prompt = " ".join(
        str(state.get(k) or "")
        for k in ("prompt", "_select_hint", "source", "title", "reason")
    ).lower().strip()
    in_combat = (
        room_type in ("monster", "elite", "boss", "combat")
        or "combat" in room_type
        or bool(state.get("in_combat"))
        or bool(state.get("combat"))
        or bool(state.get("enemies"))
    )

    # 0. Explicit select_mode emitted by Sts2Headless (highest priority)
    raw_select_mode = str(state.get("select_mode") or "").strip().lower()
    if raw_select_mode:
        if raw_select_mode in ("upgrade", "remove", "transform", "enchant"):
            return raw_select_mode
        if raw_select_mode == "duplicate":
            return "best"
        if raw_select_mode == "add":
            act_m = int(ctx.get("act") or state.get("act") or 1)
            floor_m = int(ctx.get("floor") or state.get("floor") or 1)
            has_starters_m = any(_is_strike(c) or _is_defend(c) for c in cards)
            if min_select == 3 and len(cards) >= 8 and not in_combat and act_m == 1 and floor_m <= 1 and not has_starters_m:
                return "neow"
            return "combat_fetch" if in_combat else "best"

    # Explicit enchantment payload
    if state.get("enchantment") or state.get("enchantment_name"):
        return "enchant"
    # Explicit prompt/hint overrides
    if prompt:
        if in_combat:
            if any(k in prompt for k in ("discard", "gambler", "brew", "prepared", "survivor", "exhaust", "recycle", "scry", "purity", "burn")):
                return "combat_discard"
            if any(k in prompt for k in ("seek", "hologram", "hand", "draw", "play", "copy", "duplicate", "return", "memories", "secret", "fetch")):
                return "combat_fetch"
            if any(k in prompt for k in ("upgrade", "smith", "armament")):
                return "upgrade"
        if any(k in prompt for k in ("upgrade", "smith")):
            return "upgrade"
        if "transform" in prompt:
            return "transform"
        if any(k in prompt for k in ("remove", "purge", "exhaust", "discard", "recycle")):
            return "remove"
        if any(k in prompt for k in ("enchant", "glam")):
            return "enchant"
        if any(k in prompt for k in ("duplicate", "copy", "seek", "hand")):
            return "best"

    # 1. Neow Blitz draft (ONLY Act 1 Floor 1, non-deck draft pool with no starter Strikes/Defends).
    #    Never misclassify Act 2 Astrolabe (min_select=3 over player deck) as Neow!
    act = int(ctx.get("act") or state.get("act") or 1)
    floor = int(ctx.get("floor") or state.get("floor") or 1)
    has_starter_cards = any(_is_strike(c) or _is_defend(c) for c in cards)
    if (
        min_select == 3
        and len(cards) >= 8
        and not in_combat
        and act == 1
        and floor <= 1
        and not has_starter_cards
    ):
        return "neow"

    # 2. Rest site SMITH
    if "rest" in room_type:
        return "upgrade"

    # 3. Combat selection (Skill/Attack/Power Potion / Discovery / Seek / Hologram vs Gambler's Brew discard)
    if in_combat:
        # Optional 1-card (or 2-of-N) combat selections are ALWAYS pick-best prompts:
        # Skill/Attack/Power/Colorless Potion (min=0, max=1, 3 cards), Discovery, Choice's Paradox,
        # Liquid Memories, Droplet of Precognition, Touch of Insanity, Seek+.
        if min_select == 0 and (max_select == 1 or (max_select == 2 and len(cards) > 2)):
            return "combat_fetch"
        # Optional multi-card discard/exhaust prompts (Gambler's Brew, Gambling Chip: max_select == len(cards);
        # Purity: max_select >= 3).
        if min_select == 0:
            return "combat_discard"
        # Forced multi-discard (e.g. max_select == len(cards) >= 3 with min_select == 1)
        if max_select == len(cards) and len(cards) >= 3 and min_select == 1:
            return "combat_discard"
        return "combat_fetch"
    # 4. Blitz Shop tracked context (CardUpgrade / CardRemoval / CardTransform / CardEnchant / Glam)
    if "shop" in room_type or "merchant" in room_type:
        shop_hint = _get_blitz_shop_hint(ctx).lower()
        if "upgrade" in shop_hint:
            return "upgrade"
        if "transform" in shop_hint:
            return "transform"
        if "removal" in shop_hint or "remove" in shop_hint:
            return "remove"
        if "enchant" in shop_hint or "glam" in shop_hint:
            return "enchant"
    # 4b. Ancient / Event tracked context (Astrolabe -> transform, Empty Cage / Biiig Hug -> remove, etc.)
    event_hint = _get_event_hint(ctx)
    if event_hint in ("transform", "remove", "upgrade", "enchant"):
        return event_hint
    # Stateless Astrolabe safety net (Act 2+ pick-3 from deck containing Strikes/Defends -> transform)
    if min_select == 3 and max_select == 3 and act >= 2 and has_starter_cards:
        return "transform"
    has_any_after_upgrade = any(c.get("after_upgrade") is not None for c in cards)
    all_unupgraded_upgradable = all(
        (not c.get("upgraded")) and (c.get("after_upgrade") is not None) for c in cards
    )
    any_upgraded = any(bool(c.get("upgraded")) for c in cards)
    any_curse_or_unupgradable = any(_is_curse_or_status(c) or c.get("after_upgrade") is None for c in cards)

    deck_has_upgraded = any(bool(c.get("upgraded")) for c in deck)
    deck_has_unupgradable = any(_is_curse_or_status(c) or c.get("after_upgrade") is None for c in deck)

    # Enchantment filters often restrict to only Attacks or only Skills while deck has both
    card_types = {str(c.get("type") or "").lower() for c in cards}
    deck_types = {str(c.get("type") or "").lower() for c in deck}
    if len(card_types) == 1 and len(deck_types) >= 2 and len(cards) < len(deck):
        only_type = next(iter(card_types))
        if only_type in ("attack", "skill", "power"):
            return "best"

    # If cards contain upgraded cards or unupgradable cards/curses, it cannot be an Upgrade screen
    if any_upgraded or any_curse_or_unupgradable:
        # In shop or event with deck cards including Strikes/Defends/Curses -> Removal/Transform
        if "shop" in room_type or "merchant" in room_type:
            return "remove"
        if any(_is_strike(c) or _is_defend(c) or _is_curse_or_status(c) for c in cards):
            return "remove"
        return "best"

    # If deck has upgraded or unupgradable cards that were excluded from `cards`, it's Upgrade!
    if all_unupgraded_upgradable and (deck_has_upgraded or deck_has_unupgradable) and len(cards) < len(deck):
        return "upgrade"

    # In shop without upgrade evidence (e.g. standard shop card removal on unupgraded deck)
    if "shop" in room_type or "merchant" in room_type:
        if not has_any_after_upgrade:
            return "remove"
        # Standard shop only opens card_select for Card Removal (or relic pickup like Kifuda enchant)
        if max_select == 1 and len(cards) >= len(deck) - 1 and any(_is_strike(c) or _is_defend(c) for c in cards):
            return "remove"
        return "upgrade"

    # Event / generic fallback: if after_upgrade is present on all offered cards and no curses
    if all_unupgraded_upgradable and has_any_after_upgrade:
        return "upgrade"

    if any(_is_strike(c) or _is_defend(c) or _is_curse_or_status(c) for c in cards):
        return "remove"

    return "best"


def choose_card_select(
    state: dict[str, Any],
    card_info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[int]:
    """Choose card indices for a card_select decision."""
    cards = state.get("cards") or []
    n = len(cards)
    if n == 0:
        return []

    min_select = int(state.get("min_select", 1))
    max_select = int(state.get("max_select", max(1, min_select)))
    min_select = max(0, min(min_select, n))
    max_select = max(min_select, min(max_select, n))
    if max_select == 0:
        return []

    info_fn = _resolve_card_info_fn(card_info_fn)
    player = state.get("player") or {}
    deck = player.get("deck") or []
    deck_stats = _analyze_deck(deck, info_fn)
    infos = [_safe_card_info(c, info_fn) for c in cards]

    mode = _detect_select_mode(state, cards, deck, min_select, max_select)

    def _idx_of(pos: int) -> int:
        val = cards[pos].get("index", pos)
        try:
            ival = int(val)
        except Exception:
            ival = pos
        return ival if 0 <= ival < n else pos

    if mode == "neow":
        boss_key = _canonical_boss_key(state.get("context") or {})
        k = min_select
        if n <= 16 and k <= 4:
            scored_combos: list[tuple[float, tuple[int, ...]]] = []
            for combo in combinations(range(n), k):
                sc = _score_neow_combo(combo, cards, infos, boss_key=boss_key)
                scored_combos.append((sc, combo))
            if scored_combos:
                scored_combos.sort(key=lambda x: x[0], reverse=True)
                if _use_rust_macro_mcts_enabled() and _rust_macro_hook_enabled("STS2_RUST_MACRO_NEOW", False):
                    mcts_combo = _choose_neow_with_rust_macro_mcts(state, cards, scored_combos[:10])
                    if mcts_combo is not None:
                        return [_idx_of(p) for p in mcts_combo]
                top_k = scored_combos[:12]
                net_bonuses = _score_neow_combos_with_macro_net(
                    state, cards, [c for _, c in top_k], info_fn
                )
                real_deck_bonuses = (
                    _score_neow_combos_with_real_deck_net(state, cards, [c for _, c in top_k])
                    if _use_real_deck_net_enabled()
                    else None
                )
                v2_enabled = _use_macro_value_v2_enabled()
                v2_pool = scored_combos[:120] if v2_enabled else top_k
                macro_v2_bonuses = (
                    _score_neow_combos_with_macro_value_v2(state, cards, [c for _, c in v2_pool])
                    if v2_enabled
                    else None
                )
                cand_pool = v2_pool if macro_v2_bonuses is not None else top_k
                if net_bonuses is not None or real_deck_bonuses is not None or macro_v2_bonuses is not None:
                    best_idx = max(
                        range(len(cand_pool)),
                        key=lambda idx: (
                            cand_pool[idx][0]
                            + (net_bonuses[idx] if (net_bonuses is not None and idx < len(net_bonuses)) else 0.0)
                            + (real_deck_bonuses[idx] if (real_deck_bonuses is not None and idx < len(real_deck_bonuses)) else 0.0)
                            + (macro_v2_bonuses[idx] if macro_v2_bonuses is not None else 0.0)
                        ),
                    )
                    best_combo = cand_pool[best_idx][1]
                else:
                    best_combo = top_k[0][1]
                return [_idx_of(p) for p in best_combo]

        # Fallback greedy for unusually large pools
        ranked = sorted(
            range(n),
            key=lambda i: (
                float(infos[i].get("tier") or 4.0)
                + (0.9 if cards[i].get("upgraded") else 0.0)
                + _boss_card_bonus(boss_key, cards[i], infos[i])
            ),
            reverse=True,
        )
        return [_idx_of(p) for p in ranked[:k]]

    if mode == "upgrade":
        scored = [(_score_upgrade_candidate(cards[i], infos[i], deck_stats), i) for i in range(n)]
        scored.sort(key=lambda x: x[0], reverse=True)
        if _use_rust_macro_mcts_enabled():
            mcts_pos = _choose_card_select_upgrade_with_rust_macro_mcts(
                state, cards, scored, min_select, max_select
            )
            if mcts_pos is not None:
                return [_idx_of(p) for p in mcts_pos]
        if _use_macro_value_v2_enabled() and len(scored) >= 2:
            top_k = scored[:6]
            v2_upg = _score_upgrade_candidates_with_macro_value_v2(state, cards, [i for _, i in top_k])
            if v2_upg is not None and len(v2_upg) == len(top_k):
                v2_mean = sum(v2_upg) / len(v2_upg)
                reranked = sorted(
                    ((sc + (b - v2_mean), i) for (sc, i), b in zip(top_k, v2_upg)),
                    key=lambda x: x[0],
                    reverse=True,
                )
                scored = reranked + scored[6:]
        chosen_pos = [i for sc, i in scored[:max_select] if sc > 0.0]
        if len(chosen_pos) < min_select:
            chosen_pos = [i for _, i in scored[:min_select]]
        return [_idx_of(p) for p in chosen_pos]
    if mode == "transform":
        # NEVER transform a Curse into another Curse (can become Eternal Ascender's Bane or Normality!).
        # Always transform Strikes > Defends > lowest-tier non-curse cards.
        def _transform_val(i: int) -> float:
            if _is_curse_or_status(cards[i]) or _is_negative_or_bane_card(cards[i]):
                return -1000.0
            return _score_removal_candidate(cards[i], infos[i], deck_stats)
        scored = [(_transform_val(i), i) for i in range(n)]
        scored.sort(key=lambda x: x[0], reverse=True)
        if min_select == 0:
            chosen_pos = [i for sc, i in scored[:max_select] if sc >= 250.0]
            return [_idx_of(p) for p in chosen_pos]
        chosen_pos = [i for _, i in scored[:min_select]]
        for sc, i in scored[min_select:max_select]:
            if sc >= 450.0:
                chosen_pos.append(i)
        return [_idx_of(p) for p in chosen_pos]

    if mode == "remove":
        scored = [(_score_removal_candidate(cards[i], infos[i], deck_stats), i) for i in range(n)]
        scored.sort(key=lambda x: x[0], reverse=True)
        if _use_rust_macro_mcts_enabled():
            mcts_pos = _choose_card_select_remove_with_rust_macro_mcts(
                state, cards, scored, min_select, max_select
            )
            if mcts_pos is not None:
                return [_idx_of(p) for p in mcts_pos]
        if _use_macro_value_v2_enabled() and len(scored) >= 2:
            top_k = scored[:6]
            v2_rem = _score_remove_candidates_with_macro_value_v2(
                state, cards, [i for _, i in top_k], include_skip=(min_select == 0)
            )
            if v2_rem is not None and len(v2_rem) >= len(top_k):
                v2_base = v2_rem[-1] if (min_select == 0 and len(v2_rem) > len(top_k)) else (sum(v2_rem[: len(top_k)]) / len(top_k))
                reranked = sorted(
                    ((sc + (b - v2_base), i) for (sc, i), b in zip(top_k, v2_rem[: len(top_k)])),
                    key=lambda x: x[0],
                    reverse=True,
                )
                scored = reranked + scored[6:]
        if min_select == 0:
            # Optional removal: only remove genuinely bad cards (Curses, Strikes, Defends)
            chosen_pos = [i for sc, i in scored[:max_select] if sc >= 250.0]
            return [_idx_of(p) for p in chosen_pos]
        # Required minimum, plus optional extras only if they are Curses or Strikes
        chosen_pos = [i for _, i in scored[:min_select]]
        for sc, i in scored[min_select:max_select]:
            if sc >= 450.0:
                chosen_pos.append(i)
        return [_idx_of(p) for p in chosen_pos]
    if mode == "combat_discard":
        # Gambler's Brew / Prepared / Survivor / Gambling Chip / Scry / Recycle:
        # Discard Curses/Statuses > Strikes > Defends > weak/unplayable cards.
        combat_info = state.get("combat") if isinstance(state.get("combat"), dict) else {}
        energy = combat_info.get("energy", state.get("energy"))
        enemies = combat_info.get("enemies") or state.get("enemies") or []
        incoming_dmg = _calc_incoming_damage(enemies)

        def _combat_discard_val(i: int) -> float:
            card = cards[i]
            info = infos[i]
            # Higher score = MORE desirable to discard
            if _is_negative_or_bane_card(card):
                return 1000.0 + _bane_harm_score(card, player, deck_stats)
            if _is_strike(card):
                return 520.0 if not card.get("upgraded") else 505.0
            if _is_defend(card):
                # Still discard Defends ahead of real cards; slightly lower priority if taking heavy damage
                return (310.0 if incoming_dmg >= 15 else 340.0) - (10.0 if card.get("upgraded") else 0.0)

            tier = float(info.get("tier") or 4.0)
            cost = int(card.get("cost") or 0)
            val = 120.0 - tier * 12.0
            if card.get("upgraded"):
                val -= 8.0
            if _is_focus_card(card, info) or info.get("orb_channel") == "Frost":
                val -= 25.0
            if isinstance(energy, (int, float)) and cost > int(energy) and cost > 0:
                val += 18.0
            return val

        scored = [(_combat_discard_val(i), i) for i in range(n)]
        scored.sort(key=lambda x: x[0], reverse=True)
        if min_select == 0:
            # Gambler's Brew / optional discard: discard Curses, Statuses, Strikes, Defends, and sub-5.0 junk
            chosen_pos = [i for sc, i in scored[:max_select] if sc >= 65.0]
            return [_idx_of(p) for p in chosen_pos]
        chosen_pos = [i for _, i in scored[:min_select]]
        for sc, i in scored[min_select:max_select]:
            if sc >= 250.0:
                chosen_pos.append(i)
        return [_idx_of(p) for p in chosen_pos]

    if mode == "combat_fetch":
        # Online Rust Combat MCTS for mid-combat card_select (Hologram, Seek,
        # Skill/Power/Attack/Colorless Potion, Discovery, Liquid Memories):
        last_combat_state = state.get("_last_combat_state")
        if (
            isinstance(last_combat_state, dict)
            and os.environ.get("STS2_USE_RUST_MCTS", "0").strip().lower() in ("1", "true", "yes", "on")
            and _rust_macro_hook_enabled("STS2_RUST_COMBAT_SELECT", True)
        ):
            try:
                repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                rust_py_dir = os.path.join(repo_root, "rust_sim", "python")
                if rust_py_dir not in sys.path:
                    sys.path.insert(0, rust_py_dir)
                from sts2_sim import choose_combat_select_rust

                sel_rollouts = _rust_macro_rollouts("STS2_RUST_SELECT_ROLLOUTS", 64)
                rust_chosen = choose_combat_select_rust(
                    last_combat_state,
                    state,
                    num_rollouts=sel_rollouts,
                )
                if rust_chosen is not None and (len(rust_chosen) >= min_select or min_select == 0):
                    return rust_chosen
            except Exception:
                pass

        # Seek, Hologram, Secret Technique, Liquid Memories, etc.:
        # Pick highest-impact card for current combat state.
        combat_info = state.get("combat") if isinstance(state.get("combat"), dict) else {}
        energy = combat_info.get("energy", state.get("energy"))
        enemies = combat_info.get("enemies") or state.get("enemies") or []
        alive_enemies = [e for e in enemies if isinstance(e, dict) and (e.get("hp") is None or int(e.get("hp")) > 0)]
        multi_enemy = len(alive_enemies) >= 2
        incoming_dmg = _calc_incoming_damage(alive_enemies)

        hp = int(player.get("hp") or 50)
        max_hp = max(1, int(player.get("max_hp") or 75))
        hp_ratio = hp / max_hp
        need_defense = hp_ratio < 0.55 or incoming_dmg >= 14

        def _combat_fetch_val(i: int) -> float:
            card = cards[i]
            info = infos[i]
            # Negative / Curse / Status / Knowledge Demon Dominion Banes:
            # Return negative harm score so positive cards always win, and if FORCED
            # to pick among banes we deterministically pick the LEAST harmful one.
            if _is_negative_or_bane_card(card):
                return -_bane_harm_score(card, player, deck_stats)

            cid = _normalize_id(card)
            upgraded = bool(card.get("upgraded"))
            cost = _safe_int_cost(card)
            val = float(info.get("tier") or 4.0)
            if upgraded:
                val += 1.0

            # Explicit high-impact Defect combat plays (Hologram / Seek / Liquid Memories)
            if cid in _COMBAT_FETCH_BONUS_IDS:
                val += _COMBAT_FETCH_BONUS_IDS[cid]
                if cid == "COOLHEADED" and upgraded:
                    val += 0.9  # Coolheaded+ draws 2 + channels Frost
                elif cid == "DUALCAST" and (upgraded or cost == 0):
                    val += 1.1  # 0-cost Dualcast+ is a massive free double-evoke
                elif cid == "SELF_REPAIR":
                    val += 1.2 if hp_ratio < 0.85 else -0.8
                elif cid == "BUFFER" and need_defense:
                    val += 1.3
                elif cid == "ELECTRODYNAMICS" and multi_enemy:
                    val += 1.5
                elif cid == "GLACIER" and need_defense:
                    val += 1.2
            elif _is_focus_card(card, info):
                val += 3.0
            elif info.get("orb_channel") == "Frost":
                val += 1.6 + (1.2 if need_defense else 0.0)
            elif info.get("is_aoe"):
                val += 1.0 + (1.4 if multi_enemy else 0.0)

            if need_defense and (
                cid in _ACT1_SURVIVAL_BLOCK_IDS
                or cid in {"BUFFER", "SELF_REPAIR", "GLACIER", "REINFORCED_BODY", "AUTO_SHIELDS", "EQUILIBRIUM"}
                or "block" in str(info.get("role") or "").lower()
            ):
                val += 1.3

            # When min_select==0 and max_select==1 (Skill/Attack/Power/Colorless Potion, Discovery,
            # Touch of Insanity, Liquid Memories), the chosen card typically costs 0 this turn/combat!
            is_free_generate = (min_select == 0 and max_select == 1 and not isinstance(energy, (int, float)))
            if is_free_generate:
                if cost >= 3:
                    val += 1.2
                elif cost == 2:
                    val += 0.65
                elif cost == 0:
                    val += 0.25
            elif cost == 0:
                val += 0.9
            elif isinstance(energy, (int, float)) and cost > int(energy):
                # Fetching a card we can't afford this turn is much worse unless it's a 0-cost/Hologram play
                val -= 2.2
            elif cost >= 3 and cid not in {"ECHO_FORM", "METEOR_STRIKE", "SUNDER", "REFRACT"}:
                val -= 0.5

            if cid in _COMBAT_FETCH_LOW_IMPACT_IDS:
                val -= 2.0
            if _is_strike(card):
                val -= 5.0
            elif _is_defend(card):
                val -= 2.8 if need_defense else 4.0
            return val

        ranked = sorted(range(n), key=_combat_fetch_val, reverse=True)
        # For Seek+ (min=1, max=2) or multi-fetch, take up to max_select strong cards.
        # For optional 1-card fetch/potions (min=0, max=1), ALWAYS take the best non-negative card!
        k = max_select if max_select <= 2 else min_select
        chosen_pos = [
            i for i in ranked[:k]
            if (not _is_negative_or_bane_card(cards[i])) and (_combat_fetch_val(i) > 0.0 or (min_select == 0 and max_select == 1))
        ]
        if len(chosen_pos) < min_select:
            chosen_pos = ranked[:min_select]
        return [_idx_of(p) for p in chosen_pos]

    if mode == "enchant":
        ctx = state.get("context") or {}
        enchantment = _get_blitz_shop_enchantment(state, ctx)
        relic_names = {str(r.get("name") or "").lower() for r in (player.get("relics") or []) if isinstance(r, dict)}
        scored = [
            (_score_enchant_candidate(cards[i], infos[i], enchantment, deck_stats, relic_names), i)
            for i in range(n)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        # For optional enchant (min_select == 0), skip harmful/negative fits (e.g. Slither on 0-1E cards)
        chosen_pos = [i for sc, i in scored[:max_select] if sc > 0.0]
        if len(chosen_pos) < min_select:
            chosen_pos = [i for _, i in scored[:min_select]]
        return [_idx_of(p) for p in chosen_pos]

    # mode == "best" (duplicate, reward-like selection)
    def _best_val(i: int) -> float:
        card = cards[i]
        info = infos[i]
        if _is_negative_or_bane_card(card):
            return -_bane_harm_score(card, player, deck_stats)
        val = float(info.get("tier") or 4.0)
        if card.get("upgraded"):
            val += 0.8
        if _is_focus_card(card, info):
            val += 2.0
        elif info.get("orb_channel") == "Frost":
            val += 1.2
        elif info.get("is_aoe") or info.get("is_scaling"):
            val += 0.9
        if _is_strike(card):
            val -= 4.0
        elif _is_defend(card):
            val -= 3.5
        return val

    ranked = sorted(range(n), key=_best_val, reverse=True)
    chosen_pos = [i for i in ranked[:max_select] if _best_val(i) > 1.0]
    if len(chosen_pos) < min_select:
        chosen_pos = ranked[:min_select]
    return [_idx_of(p) for p in chosen_pos]

def choose_blitz_shop(
    state: dict[str, Any],
    card_info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    tried_indices: set[int] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Choose the best Blitz shop action: ('buy_blitz_entry', {'index': idx}) or ('leave_room', {})."""
    choices_rem = int(state.get("blitz_choices_remaining") or 0)
    if choices_rem <= 0:
        return ("leave_room", {})

    tried = tried_indices if tried_indices is not None else set()
    entries = state.get("blitz_entries") or []
    player = state.get("player") or {}
    context = state.get("context") or {}
    gold = int(player.get("gold") or 0)

    eligible = [
        e for e in entries
        if bool(e.get("available", e.get("is_stocked", False)))
        and e.get("index") not in tried
        and int(e.get("cost") or 0) <= gold
    ]
    if not eligible:
        return ("leave_room", {})
    if _use_macro_ppo_enabled() and _macro_ppo_mode() == "direct":
        ppo_shop_act = _choose_blitz_shop_with_macro_ppo(
            state, eligible, choices_rem, context, _resolve_card_info_fn(card_info_fn)
        )
        if ppo_shop_act is not None:
            return ppo_shop_act

    evaluator = _get_blitz_evaluator()
    deck = player.get("deck") or []
    has_upgradable = any((not c.get("upgraded")) and (c.get("after_upgrade") is not None) for c in deck)
    deck_size = int(player.get("deck_size") or len(deck))
    hp = float(player.get("hp") or 75)
    max_hp = max(1.0, float(player.get("max_hp") or 75))
    hp_ratio = hp / max_hp
    extra_curses = sum(
        1 for c in deck
        if _is_curse_or_status(c) and _normalize_id(c) not in {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE"}
    )

    # 1. Compute base evaluator scores for every eligible entry
    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in eligible:
        etype = str(entry.get("type") or "")
        etype_low = etype.lower()
        # Guard against un-actionable shop services
        if ("upgrade" in etype_low) and ("reward" not in etype_low) and ("rarecard" not in etype_low) and deck and not has_upgradable:
            score = -10.0
        elif "removal" in etype_low and deck_size <= 6:
            score = -5.0
        else:
            try:
                score = float(evaluator(entry, player, context))
            except Exception:
                score = _fallback_evaluate_blitz_entry(entry, player, context)
        scored.append((score, entry))

    info_fn = _resolve_card_info_fn(card_info_fn)
    if _exact_shop_bundles_enabled() and _use_macro_value_v2_enabled():
        exact_entry = _choose_blitz_shop_exact_bundles(
            state, eligible, scored, choices_rem, info_fn, context
        )
        if exact_entry is not None:
            _record_blitz_shop_action(context, exact_entry)
            return ("buy_blitz_entry", {"index": int(exact_entry["index"])})
    net_bonuses = _score_blitz_shop_with_macro_net(state, eligible, info_fn)
    if net_bonuses is not None:
        scored = [
            (sc + bonus if sc > -5.0 else sc, entry)
            for (sc, entry), bonus in zip(scored, net_bonuses)
        ]
    if _use_macro_ppo_enabled() and _macro_ppo_mode() != "direct":
        ppo_shop_bonuses = _score_blitz_shop_with_macro_ppo(state, eligible, choices_rem, info_fn)
        if ppo_shop_bonuses is not None:
            scored = [
                (sc + bonus if sc > -5.0 else sc, entry)
                for (sc, entry), bonus in zip(scored, ppo_shop_bonuses)
            ]
    if _use_rust_shop_mcts_enabled():
        mcts_shop_bonuses = _score_blitz_shop_with_rust_macro_mcts(state, eligible, info_fn)
        if mcts_shop_bonuses is not None:
            scored = [
                (sc + bonus if sc > -5.0 else sc, entry)
                for (sc, entry), bonus in zip(scored, mcts_shop_bonuses)
            ]
    if _use_macro_value_v2_enabled():
        v2_shop_bonuses = _score_blitz_shop_with_macro_value_v2(state, eligible, info_fn)
        if v2_shop_bonuses is not None:
            scored = [
                (sc + bonus if sc > -5.0 else sc, entry)
                for (sc, entry), bonus in zip(scored, v2_shop_bonuses)
            ]
    shop_act = int(context.get("act") or state.get("act") or 1)
    removal_scores = [sc for sc, e in scored if str(e.get("type") or "") == "CardRemoval" and sc > 0.0]
    has_card_removal = bool(removal_scores)
    # Only treat CardRemoval as a valid curse-cleansing partner when it is actually competitive
    # enough to be bought within `choices_rem` after receiving its post-curse purge boost (+2.4).
    card_removal_viable = False
    if removal_scores and choices_rem >= 2:
        rem_post_curse_sc = max(removal_scores) + 2.4
        other_non_rem_scores = sorted(
            (sc for sc, e in scored if str(e.get("type") or "") != "CardRemoval" and sc > 0.0),
            reverse=True,
        )
        cutoff_idx = choices_rem - 1
        card_removal_viable = cutoff_idx >= len(other_non_rem_scores) or rem_post_curse_sc >= other_non_rem_scores[cutoff_idx]
    has_prime_scaling = any(
        _normalize_id(c) in _PRIME_SCALING_IDS for c in deck
    ) or any(
        "data disk" in f"{r.get('name') or ''} {r.get('id') or ''}".lower().replace("_", " ")
        for r in (player.get("relics") or [])
        if isinstance(r, dict)
    )
    # 2. Contextual shop-wide synergy adjustments (strict TwoMoreChoices marginal-value check)
    adjusted: list[tuple[float, dict[str, Any]]] = []
    non_tmc_scores = sorted(
        (sc for sc, e in scored if str(e.get("type") or "") != "TwoMoreChoices" and sc > 0.0),
        reverse=True,
    )
    non_rem_non_tmc_scores = sorted(
        (sc for sc, e in scored if str(e.get("type") or "") not in ("TwoMoreChoices", "CardRemoval") and sc > 0.0),
        reverse=True,
    )
    tmc_min_marginal = 10.2 if shop_act == 1 else 9.0
    shop_boss_key = _canonical_boss_key(context)
    potions = player.get("potions") or []
    has_sozu = any(
        (
            re.sub(r"[^a-z0-9]+", "_", str(r.get("id") or "").lower().replace("relic.", "").replace("'", "").replace("\u2019", "")).strip("_").upper() == "SOZU"
            or re.sub(r"[^a-z0-9]+", "_", str(r.get("name") or "").lower().replace("'", "").replace("\u2019", "")).strip("_").upper() == "SOZU"
        )
        if isinstance(r, dict)
        else re.sub(r"[^a-z0-9]+", "_", str(r or "").lower().replace("relic.", "").replace("'", "").replace("\u2019", "")).strip("_").upper() == "SOZU"
        for r in (player.get("relics") or [])
    )
    for sc, entry in scored:
        etype = str(entry.get("type") or "")
        adj = sc
        if etype == "Potions" and has_sozu:
            adjusted.append((-100.0, entry))
            continue
        if etype == "TwoMoreChoices":
            # Only worth taking if uncursed AND the marginal extra item is genuinely high value!
            marginal_idx = choices_rem  # 0-indexed: the extra item we wouldn't otherwise afford
            if marginal_idx < len(non_tmc_scores) and extra_curses == 0:
                marginal_val = non_tmc_scores[marginal_idx]
                if card_removal_viable and choices_rem >= 2:
                    # With CardRemoval in the shop, removing the Curse trades Strike Removal for the
                    # (choices_rem)-th non-removal item (0-indexed: choices_rem - 1).
                    alt_idx = choices_rem - 1
                    alt_val = non_rem_non_tmc_scores[alt_idx] if alt_idx < len(non_rem_non_tmc_scores) else 0.0
                    if alt_val >= 9.5 and marginal_val >= 8.2:
                        adj = max(adj, alt_val + 2.2)
                    else:
                        adj -= 3.5
                elif marginal_val >= tmc_min_marginal:
                    # Truly strong 4th item (Relic/Upgrade/RareCardReward/Potions) outweighs 1 curse
                    adj = max(adj, marginal_val + 1.5)
                else:
                    # Never take a permanent Curse just to buy mediocre 4th items!
                    adj -= 5.0
            else:
                adj = -5.0
        elif card_removal_viable and choices_rem >= 2 and etype == "FullHealAndMaxHp" and hp_ratio < (0.55 if shop_act >= 3 else 0.48) and extra_curses == 0:
            adj = max(adj, 13.0)
        elif (
            shop_act >= 2
            and card_removal_viable
            and choices_rem >= 2
            and etype in ("UpgradedRareCardReward", "CardRewardOfEachRarity")
            and not has_prime_scaling
            and extra_curses == 0
        ):
            # Act 2+ only, and only when CardRemoval is genuinely competitive enough to purge the Curse!
            adj += 2.2
        elif etype == "Potions" and shop_act == 3 and _count_real_potions(potions) == 0:
            # Eliminates the zero-potion Act 3 Boss cliff (39% vs 66-72%)
            adj = max(adj, 13.6 if _phase5_macro_enabled() else 12.8)
            if os.environ.get("STS2_SHOP_POT_BOOST_V2", "0").strip().lower() in ("1", "true", "yes", "on"):
                adj += 4.0
            elif os.environ.get("STS2_SHOP_ZERO_POT_BOOST", "0").strip().lower() in ("1", "true", "yes", "on"):
                adj += 3.5
        elif etype == "Potions" and shop_act == 3 and _count_real_potions(potions) == 1:
            if _phase5_macro_enabled() and shop_boss_key in ("aeonglass", "queen"):
                adj = max(adj, 12.0) + 1.8
            elif _phase4_macro_enabled() and shop_boss_key == "aeonglass":
                adj = max(adj, 11.4) + 1.8
            else:
                adj = max(adj, 10.8) + 1.8
            if os.environ.get("STS2_SHOP_POT_BOOST_V2", "0").strip().lower() in ("1", "true", "yes", "on") and shop_boss_key in ("aeonglass", "test_subject"):
                adj += 2.5
        elif etype == "Potions" and shop_act == 2 and _count_real_potions(potions) == 0:
            # Ensure we never enter Act 2 Boss (Insatiable -55.6pp / Kaiser Crab -37.7pp) with 0 real potions!
            if _phase5_macro_enabled():
                adj = max(adj, 13.4 if shop_boss_key in ("kaiser_crab", "the_insatiable") else 12.8)
            else:
                adj = max(adj, 11.8)
            if os.environ.get("STS2_SHOP_POT_BOOST_V2", "0").strip().lower() in ("1", "true", "yes", "on"):
                adj += 3.5
        elif (
            (_phase4_macro_enabled() or _phase5_macro_enabled())
            and etype == "Potions"
            and shop_act == 2
            and shop_boss_key in ("kaiser_crab", "the_insatiable")
            and _count_real_potions(potions) == 1
        ):
            # 1p->2+p jumps +21.9pp vs Kaiser Crab and +15.5pp vs Insatiable
            adj = max(adj, 12.2 if _phase5_macro_enabled() else 11.4)
        elif _phase5_macro_enabled() and etype == "Potions" and shop_act == 1 and _count_real_potions(potions) == 0:
            # Guarantee strong Potions priority at 0 real potions in Act 1 too
            adj = max(adj, 12.0 if shop_boss_key == "waterfall_giant" else 11.6)
        if etype == "FullHealAndMaxHp" and shop_act == 3 and shop_boss_key == "aeonglass" and hp_ratio < 0.65:
            is_cursed_entry = bool(entry.get("cursed") or entry.get("is_cursed"))
            if not _phase4_macro_enabled() or not is_cursed_entry or card_removal_viable:
                adj += 2.5
        adjusted.append((adj, entry))

    adjusted.sort(key=lambda x: x[0], reverse=True)
    positive = [(sc, e) for sc, e in adjusted if sc > 0.0]
    if not positive:
        return ("leave_room", {})

    # 3. Determine planned top-K purchases in this shop and execute them in optimal sequence!
    # Sequencing rules (strictly positive EV):
    #   (0) TwoMoreChoices FIRST (immediately expands choices_rem)
    #   (1) TwoRelics / Relic early (Eggs upgrade subsequent rewards; Whetstone/War Paint avoid upgrade overlap;
    #       TwoRelics BEFORE CardRemoval so Removal can purge a nasty curse!)
    #   (2) Other planned cursed entries (FullHealAndMaxHp / UpgradedRareCardReward / CardRewardOfEachRarity)
    #       BEFORE CardRemoval so Removal can purge a nasty curse!
    #   (3) Card-adding rewards (RareCardReward / UpgradedRareCard / UpgradedCardReward / CardRewards / CardTransform)
    #       BEFORE CardUpgrade / CardEnchant / Glam so we can upgrade/enchant the newly drafted Rare!
    #   (4) CardRemoval BEFORE RandomUpgrades (avoid upgrading a Strike/Curse we're about to remove!)
    #   (5) Glam BEFORE CardRemoval if CardRemoval is also planned (so Removal can purge Glam's curse!)
    planned_k = min(len(positive), choices_rem)
    planned = [e for _, e in positive[:planned_k]]
    if any(str(e.get("type") or "") == "TwoMoreChoices" for e in planned):
        planned_k = min(len(positive), choices_rem + 1)
        planned = [e for _, e in positive[:planned_k]]

    planned_types = {str(e.get("type") or "") for e in planned}
    has_planned_removal = "CardRemoval" in planned_types

    def _buy_priority(entry: dict[str, Any]) -> tuple[int, float]:
        etype = str(entry.get("type") or "")
        sc = next((s for s, e in positive if e is entry), 0.0)
        if etype == "TwoMoreChoices":
            return (0, -sc)
        if etype == "TwoRelics":
            return (1, -sc)
        if etype == "Relic":
            return (2, -sc)
        if etype in ("FullHealAndMaxHp", "UpgradedRareCardReward", "CardRewardOfEachRarity"):
            return (3, -sc)
        if etype in ("RareCardReward", "UpgradedRareCard", "UpgradedCardReward", "EnchantedCardReward", "CardRewards", "ColorlessCardReward", "PrismaticCardReward", "CardPacks"):
            return (4, -sc)
        if etype == "Glam":
            # Buy Glam after RareCardReward (might hit a prime target) and BEFORE CardRemoval!
            return (5 if has_planned_removal else 8, -sc)
        if etype == "CardRemoval":
            return (6, -sc)
        if etype == "CardTransform":
            # Buy CardTransform AFTER CardRemoval (so Removal handles curses) and BEFORE CardUpgrade/RandomUpgrades!
            return (7, -sc)
        if etype in ("CardUpgrade", "CardEnchant"):
            return (8, -sc)
        if etype == "RandomUpgrades":
            return (9, -sc)
        return (10, -sc)
    planned.sort(key=_buy_priority)
    best_entry = planned[0]
    _record_blitz_shop_action(context, best_entry)
    return ("buy_blitz_entry", {"index": int(best_entry["index"])})

def choose_rest_site(
    state: dict[str, Any],
    card_info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> int:
    """Choose the best rest site option index (Heal vs Smith before Blitz bosses)."""
    options = state.get("options") or []
    if not options:
        return 0

    enabled = [o for o in options if o.get("is_enabled", True)]
    if not enabled:
        return int(options[0].get("index", 0))

    player = state.get("player") or {}
    hp = int(player.get("hp") or 1)
    max_hp = max(1, int(player.get("max_hp") or 1))
    hp_ratio = hp / max_hp

    ctx = state.get("context") or {}
    act = int(ctx.get("act") or state.get("act") or 1)

    heal_opt = next((o for o in enabled if str(o.get("option_id") or "").upper() == "HEAL"), None)
    smith_opt = next((o for o in enabled if str(o.get("option_id") or "").upper() == "SMITH"), None)

    deck = player.get("deck") or []
    info_fn = _resolve_card_info_fn(card_info_fn)
    if _use_macro_ppo_enabled() and _macro_ppo_mode() == "direct":
        ppo_rest_idx = _choose_rest_site_with_macro_ppo(state, heal_opt, smith_opt, info_fn)
        if ppo_rest_idx is not None:
            return ppo_rest_idx
    upgradable = [
        c for c in deck
        if (not c.get("upgraded"))
        and (c.get("after_upgrade") is not None or ("after_upgrade" not in c and not _is_curse_or_status(c)))
    ]
    if _use_rust_macro_mcts_enabled() and heal_opt is not None and smith_opt is not None:
        mcts_rest_idx = _choose_rest_site_with_rust_macro_mcts(
            state, heal_opt, smith_opt, upgradable, info_fn
        )
        if mcts_rest_idx is not None:
            return mcts_rest_idx
    has_core_smith = any(
        _normalize_id(c) in _CORE_SCALING_IDS
        or _is_focus_card(c, _safe_card_info(c, info_fn))
        or _safe_card_info(c, info_fn).get("orb_channel") == "Frost"
        or "frost" in str(_safe_card_info(c, info_fn).get("role") or "").lower()
        for c in upgradable
    )

    # In Blitz, RestSite is ALWAYS directly before the Act Boss.
    # Act 1: heal < 0.72; Act 2: heal < 0.68 if unupgraded core scaling/Frost to smith else < 0.80;
    # Act 3+: heal < 0.78.
    rest_boss_key = _canonical_boss_key(ctx)
    p45_macro = _phase4_macro_enabled() or _phase5_macro_enabled()
    has_s_tier_smith = any(
        _normalize_id(c) in {
            "DEFRAGMENT", "BIASED_COGNITION", "LOOP", "GLACIER",
            "COOLANT", "VOLTAIC", "SHATTER", "HAILSTORM", "THUNDER",
            "NULL", "DARKNESS", "SIGNAL_BOOST", "COOLHEADED", "ZAP",
        }
        or float(_safe_card_info(c, info_fn).get("upgrade_priority") or 0.0) >= 8.0
        for c in upgradable
    )
    if act <= 1:
        if rest_boss_key == "waterfall_giant":
            heal_threshold = 0.76
        elif rest_boss_key in ("lagavulin_matriarch", "soul_fysh"):
            heal_threshold = 0.68
        else:
            heal_threshold = 0.62 if (smith_opt is not None and has_s_tier_smith) else 0.66
    elif act == 2:
        heal_threshold = _REST_HEAL_ACT2 if (smith_opt is not None and has_core_smith) else min(0.95, _REST_HEAL_ACT2 + 0.12)
        if rest_boss_key in ("kaiser_crab", "the_insatiable"):
            heal_threshold = max(heal_threshold, 0.78 if p45_macro else 0.72)
    else:
        heal_threshold = _REST_HEAL_ACT3
        if rest_boss_key == "aeonglass":
            heal_threshold = max(heal_threshold, 0.88 if p45_macro else 0.80)
        elif rest_boss_key in ("queen", "test_subject"):
            heal_threshold = max(heal_threshold, 0.84 if p45_macro else 0.76)
    net_heal_bias = (
        _rest_site_net_heal_bias(state, player, deck, upgradable, info_fn)
        if (heal_opt is not None and smith_opt is not None and _use_net_enabled())
        else 0.0
    )
    ppo_heal_bias = (
        _rest_site_macro_ppo_heal_bias(state, heal_opt, smith_opt, info_fn)
        if (_use_macro_ppo_enabled() and _macro_ppo_mode() != "direct")
        else 0.0
    )
    v2_heal_bias = 0.0
    if heal_opt is not None and smith_opt is not None and upgradable and hp < max_hp and _use_macro_value_v2_enabled():
        relics = player.get("relics") or []
        has_regal_pillow = any(
            "regal pillow" in str(r.get("name") or "").lower()
            or "regal_pillow" in str(r.get("id") or "").lower()
            for r in relics
            if isinstance(r, dict)
        )
        heal_amt = max(1, int(max_hp * 0.30)) + (15 if has_regal_pillow else 0)
        hp_after_heal = min(max_hp, hp + heal_amt)
        deck_stats = _analyze_deck(deck, info_fn)
        best_smith = max(
            upgradable,
            key=lambda c: _score_upgrade_candidate(c, _safe_card_info(c, info_fn), deck_stats),
        )
        v2_rest = _score_rest_site_with_macro_value_v2(state, hp_after_heal, best_smith)
        if v2_rest is not None:
            v2_w = max(1.0, abs(_macro_value_v2_weight()))
            v2_diff = (v2_rest[0] - v2_rest[1]) / v2_w
            v2_heal_bias = max(-0.18, min(0.18, v2_diff * 2.5))
            if _phase5_macro_enabled() and ((act == 2 and hp_ratio < 0.72) or (act >= 3 and hp_ratio < 0.84)):
                v2_heal_bias = max(0.0, v2_heal_bias)
    eff_heal_offset = 0.0 if act <= 1 else _HEAL_OFFSET
    heal_threshold = max(0.0, min(1.0, heal_threshold + eff_heal_offset + net_heal_bias + ppo_heal_bias + v2_heal_bias))
    if heal_opt is not None and hp_ratio < heal_threshold:
        return int(heal_opt["index"])

    if smith_opt is not None:
        # If only Strikes/Defends remain upgradable and we are missing meaningful HP, heal instead
        has_good_upgrade = any(
            not _is_strike(c) and not _is_defend(c) and float(_safe_card_info(c, info_fn).get("upgrade_priority") or 0) >= 4.0
            for c in upgradable
        )
        if not has_good_upgrade and upgradable and heal_opt is not None and hp_ratio < 0.88:
            return int(heal_opt["index"])
        return int(smith_opt["index"])
    if heal_opt is not None and hp < max_hp:
        return int(heal_opt["index"])

    return int(enabled[0].get("index", 0))


def choose_event_option(
    state: dict[str, Any],
    card_info_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> int:
    """Choose the best unlocked option index in an event_choice decision."""
    options = state.get("options") or []
    if not options:
        return 0

    unlocked = [o for o in options if not o.get("is_locked", False)]
    if not unlocked:
        unlocked = options

    event_name = str(state.get("event_name") or "")
    player = state.get("player") or {}
    context = state.get("context") or {}

    # Always pick Neow's Blitz option when offered
    for opt in unlocked:
        text_key = str(opt.get("text_key") or "").upper()
        title = str(opt.get("title") or "").upper()
        desc = str(opt.get("description") or "").upper()
        if "BLITZ" in text_key or "BLITZ" in title or ("NEOW" in event_name.upper() and "BLITZ" in desc):
            return int(opt.get("index", 0))

    scorer = _get_event_scorer()
    heur_scores: list[float] = []
    for opt in unlocked:
        try:
            score = float(scorer(event_name, opt, player, context))
        except Exception:
            score = _fallback_score_event_option(event_name, opt, player, context)
        heur_scores.append(score)

    if _use_rust_macro_mcts_enabled() and _rust_macro_hook_enabled("STS2_RUST_MACRO_ANCIENTS", True):
        mcts_opt_idx = _choose_event_option_with_rust_macro_mcts(
            state, unlocked, event_name, heur_scores, _resolve_card_info_fn(card_info_fn)
        )
        if mcts_opt_idx is not None:
            chosen_opt = next((o for o in unlocked if int(o.get("index", -1)) == int(mcts_opt_idx)), None)
            if chosen_opt is not None:
                _record_event_action(context, chosen_opt)
            return mcts_opt_idx

    if _use_macro_value_v2_enabled():
        v2_event_bonuses = _score_event_options_with_macro_value_v2(
            state, unlocked, event_name, _resolve_card_info_fn(card_info_fn)
        )
        if v2_event_bonuses is not None:
            heur_scores = [sc + (b / 12.0) for sc, b in zip(heur_scores, v2_event_bonuses)]

    best_i = max(range(len(unlocked)), key=lambda i: heur_scores[i])
    _record_event_action(context, unlocked[best_i])
    return int(unlocked[best_i].get("index", best_i))
