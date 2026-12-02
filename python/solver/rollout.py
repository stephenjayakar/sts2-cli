"""Multi-turn determinized Monte Carlo rollout evaluator for STS2 Defect combat.

Evaluates top candidate turn-1 plans from beam search by rolling forward
`horizon` additional turns (default 2: Turns 2 & 3) across `k_samples`
(default 4) deterministic Common-Random-Numbers shuffles of `draw_pile`
(reshuffling `discard_pile` + turn-1 cards when `draw_pile` runs out).

Pure Python stdlib only; designed for < 2 ms per Elite/Boss decision.
"""

from __future__ import annotations

import os
import random
import re
from typing import Any, Optional


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


# Weight of multi-turn rollout EV when combined with Turn-1 beam score:
#   combined = beam_delta + _ROLLOUT_WEIGHT * rollout_ev
# Rollout lethal/death (+/-50000) and real multi-turn scaling/survival swings
# decisively override Turn-1 linear weights without letting 2-turn horizon noise
# throw away strong Turn-1 plays.
_ROLLOUT_WEIGHT = _env_float("STS2_ROLLOUT_WEIGHT", 0.45)
_ROLLOUT_HP_W = _env_float("STS2_ROLLOUT_HP_W", 45.0)
_ROLLOUT_DMG_W = _env_float("STS2_ROLLOUT_DMG_W", 6.0)

# ---------------------------------------------------------------------------
# Fast Text / Key Helpers
# ---------------------------------------------------------------------------

_NORM_RE = re.compile(r"[^A-Za-z0-9]+")


def _text(val: Any) -> str:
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
    s = _text(raw_id).strip()
    if s:
        if "." in s:
            s = s.split(".")[-1]
        s = s.rstrip("+").strip()
        return _NORM_RE.sub("_", s).strip("_").upper()
    s = _text(raw_name).strip().rstrip("+").strip()
    return _NORM_RE.sub("_", s).strip("_").upper()


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Lightweight Rollout Card Representation & Defect Card Knowledge Table
# ---------------------------------------------------------------------------

class _RCard:
    __slots__ = (
        "key",
        "card_type",      # "Attack", "Skill", "Power", "Status", "Curse"
        "cost",           # int; -1 for X-cost
        "damage",         # base damage per hit
        "hits",           # attack hit count
        "is_aoe",
        "block",
        "orbs",           # tuple of (orb_type, count) where count is int or -1 for X or -2 for enemies
        "evoke_front",    # int times to evoke front orb (-1 for X)
        "evoke_all",      # int times to evoke all orbs
        "recursion",      # bool
        "fission",        # bool (True = remove/evoke all for draw+energy)
        "fission_upg",    # bool
        "focus",          # permanent focus gain (negative for Hyperbeam)
        "bias",           # Biased Cognition (-1 focus/turn)
        "orb_slots",      # orb slot delta
        "echo_form",      # echo form stacks gained
        "loop",           # loop stacks gained
        "coolant",        # coolant stacks gained
        "buffer",         # buffer stacks gained
        "hailstorm",      # hailstorm dmg gained
        "electrodynamics",
        "thunder",        # thunder stacks gained
        "storm",          # storm stacks gained
        "consuming_shadow",
        "spinner",        # Glass orb per turn
        "energy_gain",    # immediate energy gain
        "energy_next",    # next turn energy gain
        "double_energy",
        "draw",           # cards drawn
        "seek",           # tutor cards from draw pile
        "weak",           # weak applied
        "vuln",           # vulnerable applied
        "str_gain",
        "dex_gain",
        "self_repair",
        "is_exhaust",
        "is_ethereal",
        "is_retain",
        "is_x_cost",
        "is_unplayable",
        "is_barrage",
        "is_sunder",
        "is_auto_shields",
        "is_claw",
        "is_frantic_escape",
        "is_darkness",
        "is_compile_driver",
        "is_free_power",
        "is_double_power",
        "is_reboot",
        "is_reinforced_body",
        "is_tempest",
        "is_equilibrium",
        "eot_dmg",        # Burn/Wither/Decay end-of-turn damage if left in hand
        "priority_cat",   # 0=power/setup, 1=energy/tutor, 2=frost/block, 3=attack/orb, 4=evoke/draw, 9=skip
    )

    def __init__(self, key: str, card_type: str, cost: int) -> None:
        self.key = key
        self.card_type = card_type
        self.cost = cost
        self.damage = 0
        self.hits = 1
        self.is_aoe = False
        self.block = 0
        self.orbs: tuple[tuple[str, int], ...] = ()
        self.evoke_front = 0
        self.evoke_all = 0
        self.recursion = False
        self.fission = False
        self.fission_upg = False
        self.focus = 0
        self.bias = False
        self.orb_slots = 0
        self.echo_form = 0
        self.loop = 0
        self.coolant = 0
        self.buffer = 0
        self.hailstorm = 0
        self.electrodynamics = False
        self.thunder = 0
        self.storm = 0
        self.consuming_shadow = False
        self.spinner = False
        self.energy_gain = 0
        self.energy_next = 0
        self.double_energy = False
        self.draw = 0
        self.seek = 0
        self.weak = 0
        self.vuln = 0
        self.str_gain = 0
        self.dex_gain = 0
        self.self_repair = 0
        self.is_exhaust = False
        self.is_ethereal = False
        self.is_retain = False
        self.is_x_cost = False
        self.is_unplayable = False
        self.is_barrage = False
        self.is_sunder = False
        self.is_auto_shields = False
        self.is_claw = False
        self.is_frantic_escape = False
        self.is_darkness = False
        self.is_compile_driver = False
        self.is_free_power = False
        self.is_double_power = False
        self.is_reboot = False
        self.is_reinforced_body = False
        self.is_tempest = False
        self.is_equilibrium = False
        self.eot_dmg = 0
        self.priority_cat = 3


_X_COST_KEYS = frozenset({
    "TEMPEST", "MULTI_CAST", "REINFORCED_BODY", "WHIRLWIND", "SKEWER",
    "MALAISE", "DOPPELGANGER", "COLLECT", "CONJURE_BLADE", "EXPUNGER",
    "TRANSMUTATION", "ERADICATE",
})

_UNPLAYABLE_KEYS = frozenset({
    "WOUND", "DAZED", "BURN", "VOID", "INJURY", "CURSE_OF_THE_BELL",
    "CLUMSY", "REGRET", "SHAME", "DOUBT", "DECAY", "NORMALITY", "PAIN",
    "WRITHE", "PARASITE", "ASCENDERS_BANE", "NECRONOMICURSE", "SOOT",
    "WITHER", "BECKON", "INFECTION", "TOXIC", "GREED", "GUILTY", "FOLLY",
})

_EXHAUST_KEYS = frozenset({
    "CHILL", "BOOT_SEQUENCE", "GENETIC_ALGORITHM", "SEEK", "FISSION",
    "REBOOT", "RAINBOW", "WHITE_NOISE", "CORE_SURGE", "DOUBLE_ENERGY",
    "SUPERCRITICAL", "ENERGY_SURGE", "PANACEA", "MASTER_OF_STRATEGY",
    "DARK_SHACKLES", "APPARITION", "APOTHEOSIS", "LUMINESCE", "DISCOVERY",
    "SECRET_TECHNIQUE", "SECRET_WEAPON", "THINKING_AHEAD", "ADRENALINE",
    "OFFERING", "SEEING_RED", "HOLOGRAM", "TEMPEST",
})

_ETHEREAL_KEYS = frozenset({
    "ECHO_FORM", "DAZED", "VOID", "CLUMSY", "ASCENDERS_BANE", "APPARITION",
})

# Static base/upgraded defaults: key -> dict of base stats (used when deck stats unavailable)
# Format: (dmg, hits, aoe, blk, orbs_tuple, extras_dict)
_STATIC_CARDS: dict[str, dict[str, Any]] = {
    # Starters
    "STRIKE_DEFECT": {"dmg": 6, "dmg_u": 9},
    "STRIKE": {"dmg": 6, "dmg_u": 9},
    "DEFEND_DEFECT": {"blk": 5, "blk_u": 8},
    "DEFEND": {"blk": 5, "blk_u": 8},
    "ZAP": {"orbs": (("Lightning", 1),)},
    "DUALCAST": {"evoke_front": 2},
    # Focus / Powers / Scaling
    "DEFRAGMENT": {"focus": 1, "focus_u": 2},
    "BIASED_COGNITION": {"focus": 4, "focus_u": 5, "bias": True},
    "CAPACITOR": {"orb_slots": 2, "orb_slots_u": 3},
    "CONSUME": {"focus": 2, "focus_u": 3, "orb_slots": -1},
    "HOTFIX": {"focus": 2, "focus_u": 3},
    "FOCUSED_STRIKE": {"dmg": 9, "dmg_u": 12, "focus": 1, "focus_u": 2},
    "SYNCHRONIZE": {"focus": 1, "focus_u": 2},
    "MODDED": {"orb_slots": 1, "draw": 1},
    "ECHO_FORM": {"echo_form": 1, "ethereal": True},
    "LOOP": {"loop": 1, "loop_u": 2},
    "COOLANT": {"coolant": 2, "coolant_u": 3},
    "BUFFER": {"buffer": 1, "buffer_u": 2},
    "HAILSTORM": {"hailstorm": 6, "hailstorm_u": 9},
    "ELECTRODYNAMICS": {"electrodynamics": True, "orbs": (("Lightning", 2),), "orbs_u": (("Lightning", 3),)},
    "THUNDER": {"thunder": 8, "thunder_u": 11},
    "STORM": {"storm": 1},
    "CONSUMING_SHADOW": {"consuming_shadow": True, "orbs": (("Dark", 2),)},
    "SPINNER": {"spinner": True},
    "SELF_REPAIR": {"self_repair": 7, "self_repair_u": 10},
    "MACHINE_LEARNING": {"draw": 1},
    "SUBROUTINE": {"energy_next": 1},
    "SIGNAL_BOOST": {"double_power": True},
    "AMPLIFY": {"double_power": True},
    "INFLAME": {"str_gain": 2, "str_gain_u": 3},
    "FOOTWORK": {"dex_gain": 2, "dex_gain_u": 3},
    "METALLICIZE": {"blk": 3, "blk_u": 4},
    "AFTERIMAGE": {"blk": 3},
    "APOTHEOSIS": {"str_gain": 1, "dex_gain": 1, "exhaust": True},
    # Frost / Block
    "GLACIER": {"blk": 6, "blk_u": 9, "orbs": (("Frost", 2),)},
    "COOLHEADED": {"orbs": (("Frost", 1),), "draw": 1, "draw_u": 2},
    "COLD_SNAP": {"dmg": 6, "dmg_u": 9, "orbs": (("Frost", 1),)},
    "CHILL": {"orbs": (("Frost", -2),), "exhaust": True},
    "ICE_LANCE": {"dmg": 11, "dmg_u": 15, "orbs": (("Frost", 3),)},
    "HIBERNATE": {"blk": 8, "blk_u": 11, "orbs": (("Frost", 2),)},
    "EQUILIBRIUM": {"blk": 13, "blk_u": 16, "equilibrium": True},
    "REINFORCED_BODY": {"blk": 7, "blk_u": 9, "x_cost": True, "reinforced_body": True},
    "AUTO_SHIELDS": {"blk": 11, "blk_u": 15, "auto_shields": True},
    "BOOT_SEQUENCE": {"blk": 10, "blk_u": 13, "exhaust": True},
    "GENETIC_ALGORITHM": {"blk": 8, "blk_u": 10, "exhaust": True},
    "LEAP": {"blk": 9, "blk_u": 12},
    "CHARGE_BATTERY": {"blk": 7, "blk_u": 10, "energy_next": 1},
    "BOOST_AWAY": {"blk": 6, "blk_u": 9},
    "FIGHT_THROUGH": {"blk": 13, "blk_u": 17},
    "STACK": {"blk": 8, "blk_u": 11},
    "DARK_SHACKLES": {"blk": 9, "blk_u": 15, "exhaust": True},
    "APPARITION": {"blk": 30, "exhaust": True, "ethereal": True},
    "PANACEA": {"exhaust": True},
    "COMPACT": {"blk": 6, "blk_u": 9},
    "LIGHTNING_ROD": {"blk": 4, "blk_u": 7, "orbs": (("Lightning", 1),)},
    # Lightning / Glass / Dark / Plasma / Evoke
    "BALL_LIGHTNING": {"dmg": 7, "dmg_u": 10, "orbs": (("Lightning", 1),)},
    "TEMPEST": {"orbs": (("Lightning", -1),), "x_cost": True, "tempest": True, "exhaust": True},
    "VOLTAIC": {"orbs": (("Lightning", 2),)},
    "TESLA_COIL": {"dmg": 5, "dmg_u": 8, "orbs": (("Lightning", 1),)},
    "GLASSWORK": {"blk": 5, "blk_u": 8, "orbs": (("Glass", 1),)},
    "REFRACT": {"dmg": 9, "dmg_u": 12, "hits": 2, "orbs": (("Glass", 2),)},
    "DOOM_AND_GLOOM": {"dmg": 10, "dmg_u": 14, "aoe": True, "orbs": (("Dark", 1),)},
    "DARKNESS": {"orbs": (("Dark", 1),), "is_darkness": True},
    "NULL": {"dmg": 10, "dmg_u": 14, "orbs": (("Dark", 1),)},
    "SHADOW_SHIELD": {"blk": 11, "blk_u": 15, "orbs": (("Dark", 1),)},
    "RAINBOW": {"orbs": (("Lightning", 1), ("Frost", 1), ("Dark", 1)), "exhaust": True},
    "FUSION": {"orbs": (("Plasma", 1),)},
    "METEOR_STRIKE": {"dmg": 24, "dmg_u": 30, "orbs": (("Plasma", 3),)},
    "CHAOS": {"orbs": (("Lightning", 1),)},
    "THE_MAGICIAN": {"orb_slots": 1, "orbs": (("Lightning", 2),)},
    "QUADCAST": {"evoke_front": 4},
    "MULTI_CAST": {"evoke_front": -1, "x_cost": True},
    "RECURSION": {"recursion": True},
    "FISSION": {"fission": True, "exhaust": True},
    "SHATTER": {"dmg": 11, "dmg_u": 15, "aoe": True, "evoke_all": 2},
    # Energy & Draw
    "TURBO": {"energy_gain": 2, "energy_gain_u": 3},
    "DOUBLE_ENERGY": {"double_energy": True, "exhaust": True},
    "SUPERCRITICAL": {"energy_gain": 4, "energy_gain_u": 6, "exhaust": True},
    "ENERGY_SURGE": {"energy_gain": 2, "energy_gain_u": 3, "exhaust": True},
    "SCAVENGE": {"energy_next": 2, "energy_next_u": 3},
    "SKIM": {"draw": 3, "draw_u": 4},
    "OVERCLOCK": {"draw": 2, "draw_u": 3},
    "SEEK": {"seek": 1, "seek_u": 2, "exhaust": True},
    "COMPILE_DRIVER": {"dmg": 7, "dmg_u": 10, "compile_driver": True},
    "REBOOT": {"draw": 4, "draw_u": 6, "reboot": True, "exhaust": True},
    "HOLOGRAM": {"blk": 3, "blk_u": 5, "draw": 1},
    "MASTER_OF_STRATEGY": {"draw": 3, "draw_u": 4, "exhaust": True},
    "FINESSE": {"blk": 2, "blk_u": 4, "draw": 1},
    "FLASH_OF_STEEL": {"dmg": 3, "dmg_u": 6, "draw": 1},
    "ADRENALINE": {"energy_gain": 1, "energy_gain_u": 2, "draw": 2, "exhaust": True},
    "LUMINESCE": {"energy_gain": 2, "exhaust": True},
    "FUEL": {"energy_gain": 1, "draw": 1},
    # Attacks
    "CORE_SURGE": {"dmg": 11, "dmg_u": 15, "exhaust": True},
    "SUNDER": {"dmg": 24, "dmg_u": 32, "sunder": True},
    "HYPERBEAM": {"dmg": 26, "dmg_u": 34, "aoe": True, "focus": -3},
    "SWEEPING_BEAM": {"dmg": 6, "dmg_u": 9, "aoe": True, "draw": 1},
    "BARRAGE": {"dmg": 5, "dmg_u": 7, "barrage": True},
    "FTL": {"dmg": 5, "dmg_u": 6, "draw": 1},
    "GO_FOR_THE_EYES": {"dmg": 3, "dmg_u": 4, "weak": 1, "weak_u": 2},
    "BEAM_CELL": {"dmg": 3, "dmg_u": 4, "vuln": 1, "vuln_u": 2},
    "SYNTHESIS": {"dmg": 10, "dmg_u": 14, "free_power": True},
    "ADAPTIVE_STRIKE": {"dmg": 18, "dmg_u": 23},
    "MOMENTUM_STRIKE": {"dmg": 10, "dmg_u": 13},
    "HELIX_DRILL": {"dmg": 3, "dmg_u": 5, "hits": 3},
    "UPROAR": {"dmg": 5, "dmg_u": 7, "hits": 2},
    "RIP_AND_TEAR": {"dmg": 7, "dmg_u": 9, "hits": 2},
    "ROCKET_PUNCH": {"dmg": 13, "dmg_u": 14, "draw": 1},
    "GUNK_UP": {"dmg": 4, "dmg_u": 5, "hits": 3},
    "REBOUND": {"dmg": 9, "dmg_u": 12},
    "CLAW": {"dmg": 3, "dmg_u": 5, "claw": True},
    "ALL_FOR_ONE": {"dmg": 10, "dmg_u": 14},
    "SCRAPE": {"dmg": 7, "dmg_u": 10, "draw": 2},
    "FLAK_CANNON": {"dmg": 8, "dmg_u": 11},
    "BULLSEYE": {"dmg": 8, "dmg_u": 11},
    "STREAMLINE": {"dmg": 15, "dmg_u": 20},
    "MELTER": {"dmg": 10, "dmg_u": 14},
    "NEOWS_FURY": {"dmg": 10, "dmg_u": 14},
    "BLIND": {"weak": 2},
    "TRIP": {"vuln": 2},
    "FRANTIC_ESCAPE": {"frantic_escape": True},
}


def _build_deck_lookup(state: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    """Map (card_key, cost) and (card_key, -99) to full deck card dict for upgrade/stat fidelity."""
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    player = state.get("player") or {}
    deck = player.get("deck") or []
    for c in deck:
        if not isinstance(c, dict):
            continue
        k = _norm_key(c.get("id"), c.get("name"))
        cost = _safe_int(c.get("cost"), 0)
        lookup[(k, cost)] = c
        if (k, -99) not in lookup or c.get("upgraded"):
            lookup[(k, -99)] = c
    for c in (state.get("hand") or []):
        if not isinstance(c, dict):
            continue
        k = _norm_key(c.get("id"), c.get("name"))
        cost = _safe_int(c.get("cost"), 0)
        lookup[(k, cost)] = c
        if (k, -99) not in lookup:
            lookup[(k, -99)] = c
    return lookup


def _compile_rcard(
    raw: dict[str, Any],
    deck_lookup: dict[tuple[str, int], dict[str, Any]],
    cache: dict[tuple[str, int, str, bool], _RCard],
) -> _RCard:
    key = _norm_key(raw.get("id"), raw.get("name"))
    cost = _safe_int(raw.get("cost"), 0)
    ctype = str(raw.get("type") or "Skill")
    # Match full card info from deck if available
    ref = raw if ("stats" in raw or "upgraded" in raw) else (
        deck_lookup.get((key, cost)) or deck_lookup.get((key, -99)) or raw
    )
    upgraded = bool(ref.get("upgraded")) or _text(raw.get("name", "")).rstrip().endswith("+")

    ckey = (key, cost, ctype, upgraded)
    cached = cache.get(ckey)
    if cached is not None:
        return cached

    rc = _RCard(key, ctype, max(0, cost))
    kws = {str(k).lower() for k in (ref.get("keywords") or [])}
    stats_raw = ref.get("stats") or {}
    stats: dict[str, int] = {}
    if isinstance(stats_raw, dict):
        for sk, sv in stats_raw.items():
            stats[str(sk).lower()] = _safe_int(sv, 0)

    if ctype in ("Status", "Curse") or key in _UNPLAYABLE_KEYS or "unplayable" in kws:
        if key == "FRANTIC_ESCAPE":
            rc.is_frantic_escape = True
            rc.priority_cat = 1
        elif key == "SLIMED":
            rc.is_exhaust = True
            rc.priority_cat = 9
        else:
            rc.is_unplayable = True
            rc.priority_cat = 9
            if key == "BURN":
                rc.eot_dmg = stats.get("damage", 4 if upgraded else 2)
            elif key == "WITHER":
                rc.eot_dmg = stats.get("damage", 6)
            elif key == "DECAY":
                rc.eot_dmg = stats.get("damage", 2)
            elif key == "INFECTION":
                rc.eot_dmg = stats.get("damage", 3)
            elif key == "TOXIC":
                rc.eot_dmg = stats.get("damage", 5)
            elif key == "BECKON":
                rc.eot_dmg = stats.get("hploss", stats.get("damage", 6))
        if key in _ETHEREAL_KEYS or "ethereal" in kws:
            rc.is_ethereal = True
        cache[ckey] = rc
        return rc

    if key in _X_COST_KEYS or cost < 0:
        rc.is_x_cost = True
        rc.cost = 0
    if key in _EXHAUST_KEYS or "exhaust" in kws:
        rc.is_exhaust = True
    if key in _ETHEREAL_KEYS or "ethereal" in kws:
        rc.is_ethereal = True
    if "retain" in kws:
        rc.is_retain = True

    spec = _STATIC_CARDS.get(key)
    if spec is not None:
        rc.damage = spec.get("dmg_u", spec.get("dmg", 0)) if upgraded else spec.get("dmg", 0)
        rc.hits = spec.get("hits", 1)
        rc.is_aoe = bool(spec.get("aoe", False))
        rc.block = spec.get("blk_u", spec.get("blk", 0)) if upgraded else spec.get("blk", 0)
        orbs_v = spec.get("orbs_u", spec.get("orbs")) if upgraded else spec.get("orbs")
        if orbs_v:
            rc.orbs = orbs_v
        rc.evoke_front = spec.get("evoke_front", 0)
        rc.evoke_all = spec.get("evoke_all", 0)
        rc.recursion = bool(spec.get("recursion", False))
        rc.fission = bool(spec.get("fission", False))
        rc.fission_upg = rc.fission and upgraded
        rc.focus = spec.get("focus_u", spec.get("focus", 0)) if upgraded else spec.get("focus", 0)
        rc.bias = bool(spec.get("bias", False))
        rc.orb_slots = spec.get("orb_slots_u", spec.get("orb_slots", 0)) if upgraded else spec.get("orb_slots", 0)
        rc.echo_form = spec.get("echo_form", 0)
        if key == "ECHO_FORM" and upgraded:
            rc.is_ethereal = False
        rc.loop = spec.get("loop_u", spec.get("loop", 0)) if upgraded else spec.get("loop", 0)
        rc.coolant = spec.get("coolant_u", spec.get("coolant", 0)) if upgraded else spec.get("coolant", 0)
        rc.buffer = spec.get("buffer_u", spec.get("buffer", 0)) if upgraded else spec.get("buffer", 0)
        rc.hailstorm = spec.get("hailstorm_u", spec.get("hailstorm", 0)) if upgraded else spec.get("hailstorm", 0)
        rc.electrodynamics = bool(spec.get("electrodynamics", False))
        rc.thunder = spec.get("thunder_u", spec.get("thunder", 0)) if upgraded else spec.get("thunder", 0)
        rc.storm = spec.get("storm", 0)
        rc.consuming_shadow = bool(spec.get("consuming_shadow", False))
        rc.spinner = bool(spec.get("spinner", False))
        if key == "SPINNER" and upgraded:
            rc.orbs = (("Glass", 1),)
        rc.energy_gain = spec.get("energy_gain_u", spec.get("energy_gain", 0)) if upgraded else spec.get("energy_gain", 0)
        rc.energy_next = spec.get("energy_next_u", spec.get("energy_next", 0)) if upgraded else spec.get("energy_next", 0)
        rc.double_energy = bool(spec.get("double_energy", False))
        rc.draw = spec.get("draw_u", spec.get("draw", 0)) if upgraded else spec.get("draw", 0)
        rc.seek = spec.get("seek_u", spec.get("seek", 0)) if upgraded else spec.get("seek", 0)
        rc.weak = spec.get("weak_u", spec.get("weak", 0)) if upgraded else spec.get("weak", 0)
        rc.vuln = spec.get("vuln_u", spec.get("vuln", 0)) if upgraded else spec.get("vuln", 0)
        rc.str_gain = spec.get("str_gain_u", spec.get("str_gain", 0)) if upgraded else spec.get("str_gain", 0)
        rc.dex_gain = spec.get("dex_gain_u", spec.get("dex_gain", 0)) if upgraded else spec.get("dex_gain", 0)
        rc.self_repair = spec.get("self_repair_u", spec.get("self_repair", 0)) if upgraded else spec.get("self_repair", 0)
        if spec.get("exhaust"):
            rc.is_exhaust = True
        if spec.get("ethereal") and not (key == "ECHO_FORM" and upgraded):
            rc.is_ethereal = True
        rc.is_barrage = bool(spec.get("barrage", False))
        rc.is_sunder = bool(spec.get("sunder", False))
        rc.is_auto_shields = bool(spec.get("auto_shields", False))
        rc.is_claw = bool(spec.get("claw", False))
        rc.is_frantic_escape = bool(spec.get("frantic_escape", False))
        rc.is_darkness = bool(spec.get("is_darkness", False))
        rc.is_compile_driver = bool(spec.get("compile_driver", False))
        rc.is_free_power = bool(spec.get("free_power", False))
        rc.is_double_power = bool(spec.get("double_power", False))
        rc.is_reboot = bool(spec.get("reboot", False))
        rc.is_reinforced_body = bool(spec.get("reinforced_body", False))
        rc.is_tempest = bool(spec.get("tempest", False))
        rc.is_equilibrium = bool(spec.get("equilibrium", False))

    # Override numeric damage/block/focus from live deck stats when present
    if stats:
        st_dmg = stats.get("damage", 0)
        if st_dmg > 0:
            rc.damage = st_dmg
        st_blk = stats.get("block", 0)
        if st_blk > 0:
            rc.block = st_blk
        st_hits = stats.get("hitcount", 0)
        if st_hits > 1 and ctype == "Attack":
            rc.hits = st_hits
        st_foc = stats.get("focuspower", 0) or stats.get("focus", 0)
        if st_foc > 0 and key != "HYPERBEAM":
            rc.focus = st_foc
        if spec is None:
            # Generic fallback for unknown cards using stats
            if stats.get("cards", 0) > 0 and ctype != "Power":
                rc.draw = stats["cards"]
            if stats.get("energy", 0) > 0 and ctype != "Power":
                rc.energy_gain = stats["energy"]
            if stats.get("weakpower", 0) > 0:
                rc.weak = stats["weakpower"]
            if stats.get("vulnerablepower", 0) > 0:
                rc.vuln = stats["vulnerablepower"]
            if stats.get("bufferpower", 0) > 0:
                rc.buffer = stats["bufferpower"]
            if ref.get("target_type") == "AllEnemies":
                rc.is_aoe = True
            if ctype == "Attack" and rc.damage <= 0:
                rc.damage = max(6, cost * 7)
            elif ctype == "Skill" and rc.block <= 0 and rc.draw <= 0 and rc.energy_gain <= 0:
                rc.block = max(5, cost * 5) if cost > 0 else 3

    # Assign greedy priority category
    has_frost = any(o[0] == "Frost" for o in rc.orbs)
    if (
        rc.echo_form > 0
        or rc.focus > 0
        or rc.buffer > 0
        or rc.orb_slots > 0
        or rc.loop > 0
        or rc.coolant > 0
        or rc.electrodynamics
        or rc.hailstorm > 0
        or rc.thunder > 0
        or rc.consuming_shadow
        or rc.spinner
        or rc.str_gain > 0
        or rc.dex_gain > 0
        or rc.self_repair > 0
        or rc.storm > 0
        or ctype == "Power"
    ):
        rc.priority_cat = 0
    elif rc.energy_gain > 0 or rc.double_energy or rc.seek > 0 or rc.fission or rc.is_double_power:
        rc.priority_cat = 1
    elif has_frost or rc.block > 0 or rc.is_reinforced_body:
        rc.priority_cat = 2
    elif rc.damage > 0 or rc.orbs or rc.is_tempest:
        rc.priority_cat = 3
    elif rc.evoke_front != 0 or rc.evoke_all > 0 or rc.recursion or rc.draw > 0 or rc.is_reboot:
        rc.priority_cat = 4
    else:
        rc.priority_cat = 4

    cache[ckey] = rc
    return rc


# ---------------------------------------------------------------------------
# Fast Orb & Enemy Helpers for Rollout
# ---------------------------------------------------------------------------

def _orb_vals(otype: str, focus: int) -> tuple[int, int]:
    if otype == "Lightning":
        return max(0, 3 + focus), max(0, 8 + focus)
    if otype == "Frost":
        return max(0, 2 + focus), max(0, 5 + focus)
    if otype == "Dark":
        return max(0, 6 + focus), max(0, 6 + focus)
    if otype == "Glass":
        return max(0, 4 + focus), max(0, 8 + focus)
    if otype == "Plasma":
        return 1, 2
    return 0, 0


def _adjust_orbs_focus(orbs: list[list[Any]], delta: int) -> None:
    if delta == 0 or not orbs:
        return
    for o in orbs:
        ot = o[0]
        if ot == "Plasma":
            continue
        if ot == "Dark":
            o[1] = max(0, o[1] + delta)
        else:
            o[1] = max(0, o[1] + delta)
            o[2] = max(0, o[2] + delta)


def _hit_enemy(enemies: list[list[Any]], pos: int, dmg: int) -> bool:
    """Apply dmg to enemy [hp, blk, weak_turns, vuln_turns, slippery, intangible, str]."""
    if dmg <= 0:
        return False
    e = enemies[pos]
    if e[0] <= 0:
        return False
    if e[4] > 0:  # Slippery
        dmg = 1
        e[4] -= 1
    elif e[5]:  # Intangible
        dmg = 1
    if e[1] > 0:
        absorbed = e[1] if e[1] < dmg else dmg
        e[1] -= absorbed
        dmg -= absorbed
    if dmg > 0:
        e[0] = e[0] - dmg if e[0] > dmg else 0
    return e[0] == 0


def _pick_target(enemies: list[list[Any]], ctx: Any) -> int:
    """Fast target selector: respect CrabRage, non-minions, focus lowest HP alive."""
    crab_init = ctx.crab_init
    if len(crab_init) >= 2:
        alive_crabs = [p for p in crab_init if enemies[p][0] > 0]
        if len(alive_crabs) >= 2 and max(enemies[p][0] for p in alive_crabs) > 60:
            # Hit higher-HP crab arm to keep them balanced
            return max(alive_crabs, key=lambda p: enemies[p][0] + enemies[p][1])

    best_pos = -1
    best_key = (9, 10**9)
    hp_w = ctx.enemy_hp_weights
    has_weights = len(hp_w) == len(enemies)
    max_w = max(hp_w) if has_weights and hp_w else 1.0
    has_non_minion = ctx.has_non_minion_init
    em_list = ctx.enemies_meta
    for pos, e in enumerate(enemies):
        if e[0] <= 0:
            continue
        em = em_list[pos]
        tier = 0
        if has_weights and hp_w[pos] < 0.4 * max_w:
            tier = 2
        elif has_non_minion and em.is_minion:
            if (ctx.room_type == "Boss" and em.max_hp > 120) or em.hp > 110:
                tier = 2
            elif (
                em.inc_dmg <= 0
                and not em.is_buffing
                and em.strength <= 0
                and "kin follower" not in em.name.lower()
            ):
                tier = 1
        k = (tier, e[0] + e[1])
        if k < best_key:
            best_key = k
            best_pos = pos
    return best_pos


def _all_combat_won(enemies: list[list[Any]], ctx: Any) -> bool:
    if ctx.has_adaptable_init or ctx.has_infested_init:
        return False
    if ctx.has_non_minion_init:
        for pos in ctx.non_minion_positions:
            if enemies[pos][0] > 0:
                return False
        return True
    for e in enemies:
        if e[0] > 0:
            return False
    return True


def _evoke_orb_rollout(
    orb: list[Any],
    enemies: list[list[Any]],
    electrodynamics: bool,
    thunder_stacks: int,
    block: int,
    energy: int,
    ctx: Any,
) -> tuple[int, int]:
    ot, _pv, ev = orb[0], orb[1], orb[2]
    if ot == "Frost":
        block += ev if ev > 0 else 0
    elif ot == "Plasma":
        energy += ev if ev > 0 else 2
    elif ot == "Glass":
        if ev > 0:
            for pos in range(len(enemies)):
                if enemies[pos][0] > 0:
                    _hit_enemy(enemies, pos, ev)
    elif ot == "Dark":
        if ev > 0:
            best_pos = -1
            best_hp = 10**9
            for pos, e in enumerate(enemies):
                if e[0] > 0 and e[0] < best_hp:
                    best_hp = e[0]
                    best_pos = pos
            if best_pos >= 0:
                _hit_enemy(enemies, best_pos, ev)
    elif ot == "Lightning":
        for dmg in ((ev, thunder_stacks) if thunder_stacks > 0 else (ev,)):
            if dmg <= 0:
                continue
            if electrodynamics:
                for pos in range(len(enemies)):
                    if enemies[pos][0] > 0:
                        _hit_enemy(enemies, pos, dmg)
            else:
                tp = _pick_target(enemies, ctx)
                if tp >= 0:
                    _hit_enemy(enemies, tp, dmg)
    return block, energy


def _channel_orb_rollout(
    otype: str,
    orbs: list[list[Any]],
    orb_slots: int,
    focus: int,
    enemies: list[list[Any]],
    electrodynamics: bool,
    thunder_stacks: int,
    block: int,
    energy: int,
    ctx: Any,
) -> tuple[int, int]:
    if orb_slots <= 0:
        return block, energy
    if len(orbs) >= orb_slots and orbs:
        front = orbs.pop(0)
        block, energy = _evoke_orb_rollout(
            front, enemies, electrodynamics, thunder_stacks, block, energy, ctx
        )
    pv, ev = _orb_vals(otype, focus)
    orbs.append([otype, pv, ev])
    return block, energy


# ---------------------------------------------------------------------------
# Enemy Future Turn Damage Estimator (Boss/Elite scaling aware)
# ---------------------------------------------------------------------------

def _estimate_enemy_turn_attacks(
    enemies: list[list[Any]],
    ctx: Any,
    future_turn_offset: int,
) -> tuple[int, list[int]]:
    """Return (expected_total_raw_dmg, list_of_hit_damages) for future turn (offset=1 for T2, 2 for T3)."""
    em_list = ctx.enemies_meta
    is_boss = ctx.room_type == "Boss"
    is_elite = ctx.room_type == "Elite"
    act = ctx.act

    # Baseline expected attack for enemies that buffed/defended on Turn 1
    if is_boss:
        base_fallback = 16 + 6 * act + 3 * future_turn_offset
    elif is_elite:
        base_fallback = 12 + 5 * act + 2 * future_turn_offset
    else:
        base_fallback = 8 + 3 * act

    hits: list[int] = []
    total = 0
    for pos, e in enumerate(enemies):
        if e[0] <= 0:
            continue
        em = em_list[pos]
        # Plow (Ceremonial Beast): stunned if HP <= plow_amount on turn 2
        if em.plow_amount > 0 and em.hp > em.plow_amount and e[0] <= em.plow_amount and future_turn_offset == 1:
            continue

        # Estimate Strength scaling on future turns (buffing enemies & Bosses scale)
        extra_str = e[6] - em.strength
        if em.is_buffing:
            extra_str += 2 * future_turn_offset
        elif is_boss and future_turn_offset >= 2:
            extra_str += 2

        is_weak = e[2] > 0

        if em.inc_dmg > 0 and em.attacks:
            # Enemy attacked on T1: model slight intent cycle (average 0.85x T1 on T2, 0.95x on T3 for Boss/Elite)
            scale = 0.88 if future_turn_offset == 1 else 0.95
            for per_hit, cnt in em.attacks:
                adj = max(1, int((per_hit + extra_str) * scale))
                if is_weak and not em.already_weak:
                    adj = max(1, int(adj * 0.75))
                if ctx.intangible:
                    adj = min(adj, 1)
                for _ in range(cnt):
                    hits.append(adj)
                    total += adj
        else:
            # Enemy was buffing/debuffing/defending on T1 -> likely attacking on T2/T3
            if em.is_minion:
                if em.max_hp <= 45:
                    est = 5 + 2 * act
                elif em.max_hp <= 95:
                    est = 8 + 2 * act + max(0, em.strength + extra_str)
                else:
                    est = 12 + 3 * act + max(0, em.strength + extra_str)
            else:
                est = base_fallback + max(0, em.strength + extra_str)
            if is_weak:
                est = max(1, int(est * 0.75))
            if ctx.intangible:
                est = min(est, 1)
            hits.append(est)
            total += est
    # CrabRage penalty if one arm dead and other > 60 HP
    if len(ctx.crab_init) >= 2:
        dead_crabs = sum(1 for p in ctx.crab_init if enemies[p][0] <= 0)
        alive_crabs = [p for p in ctx.crab_init if enemies[p][0] > 0]
        if dead_crabs > 0 and alive_crabs and max(enemies[p][0] for p in alive_crabs) > 60:
            enrage_extra = 12 * dead_crabs
            hits.append(enrage_extra)
            total += enrage_extra

    return total, hits


def _apply_enemy_hits_to_player(
    hits: list[int],
    block: int,
    buffer: int,
    tungsten_rod: int,
) -> tuple[int, int, int]:
    """Resolve enemy hit list against block -> buffer -> HP. Returns (hp_lost, rem_block, rem_buffer)."""
    rem_block = block
    rem_buffer = buffer
    hp_lost = 0
    for h in hits:
        if h <= 0:
            continue
        if rem_block >= h:
            rem_block -= h
            continue
        dmg = h - rem_block
        rem_block = 0
        if rem_buffer > 0:
            rem_buffer -= 1
            continue
        if tungsten_rod > 0:
            dmg = max(0, dmg - tungsten_rod)
        hp_lost += dmg
    return hp_lost, rem_block, rem_buffer


# ---------------------------------------------------------------------------
# Single-Turn Greedy Policy for Future Turns (Turns 2 & 3)
# ---------------------------------------------------------------------------

def _calc_passive_frost(orbs: list[list[Any]], has_cables: bool, passive_extra: int) -> int:
    blk = passive_extra
    for idx, o in enumerate(orbs):
        if o[0] == "Frost" and o[1] > 0:
            blk += o[1]
            if idx == 0 and has_cables:
                blk += o[1]
    return blk


def _card_play_score(
    rc: _RCard,
    energy: int,
    block: int,
    need_block: int,
    focus: int,
    orb_slots: int,
    orbs: list[list[Any]],
    alive_count: int,
    sandpit_rem: int,
    free_power: bool,
    double_power: bool,
    echo_left: int,
    horizon_left: int,
) -> float:
    """Super-fast greedy priority score for choosing the next card on future turns."""
    if rc.is_unplayable:
        return -1e9
    eff_cost = 0 if (free_power and rc.card_type == "Power") else rc.cost
    if not rc.is_x_cost and eff_cost > energy:
        return -1e9
    if rc.is_x_cost and energy <= 0 and not (rc.key == "MULTI_CAST" and orbs):
        return -1e9

    # Sandpit emergency (only play when sandpit <= 1 so we don't needlessly escalate its cost!)
    if rc.is_frantic_escape:
        if sandpit_rem <= 1:
            return 50000.0
        return -100.0

    # Don't play Hyperbeam if we have strong positive focus + Frost/Lightning orbs and non-lethal
    if rc.key == "HYPERBEAM" and focus >= 2 and any(o[0] == "Frost" for o in orbs):
        return -50.0

    # Don't play Auto-Shields when we already have block
    if rc.is_auto_shields and block > 0:
        return -50.0

    # Don't play Consume if orb_slots <= 1
    if rc.key == "CONSUME" and orb_slots <= 1:
        return -50.0

    # Don't play Dualcast/Quadcast/Multi-Cast/Recursion/Fission with no orbs
    if (rc.evoke_front != 0 or rc.recursion or rc.fission or rc.evoke_all > 0) and not orbs:
        if rc.damage <= 0:
            return -50.0

    mult = 2.0 if (echo_left > 0 or (double_power and rc.card_type == "Power")) else 1.0
    sc = 0.0

    # Priority Tier 1: Free energy / Seek / Fission / Core Scaling Powers (Focus, Echo, Buffer, Loop, Coolant, Capacitor)
    if rc.seek > 0:
        sc += 950.0
    if rc.energy_gain > 0:
        net_e = rc.energy_gain * mult - eff_cost
        if net_e > 0:
            sc += 920.0 + 40.0 * net_e
    if rc.double_energy and energy > eff_cost:
        sc += 910.0 + 35.0 * (energy - eff_cost)
    if rc.fission and len(orbs) >= 2:
        sc += 880.0 + 40.0 * len(orbs)

    # Powers & scaling
    if rc.echo_form > 0 and horizon_left >= 1:
        sc += 860.0 * horizon_left
    if rc.focus > 0:
        orb_mult = 1.0 + 0.4 * max(len(orbs), min(orb_slots, 3))
        sc += (780.0 + 45.0 * rc.focus * orb_mult) * mult
    if rc.buffer > 0:
        sc += (760.0 + (80.0 if need_block > 0 else 20.0)) * mult
    if rc.orb_slots > 0 and horizon_left >= 1:
        sc += (700.0 + 30.0 * rc.orb_slots) * mult
    if rc.loop > 0 and horizon_left >= 1:
        sc += (690.0 + 35.0 * rc.loop) * mult
    if rc.coolant > 0 and horizon_left >= 1:
        sc += (680.0 + 30.0 * rc.coolant) * mult
    if rc.electrodynamics:
        sc += 720.0 + (80.0 if alive_count >= 2 else 20.0)
    if rc.hailstorm > 0:
        sc += 640.0 + (60.0 if any(o[0] == "Frost" for o in orbs) else 0.0)
    if rc.thunder > 0 or rc.consuming_shadow or rc.spinner or rc.storm > 0:
        sc += 600.0
    if rc.str_gain > 0 or rc.dex_gain > 0:
        sc += 620.0
    if rc.self_repair > 0:
        sc += 580.0
    if rc.is_double_power:
        sc += 560.0

    # Priority Tier 2: Frost / Block when incoming damage > current + passive Frost block
    frost_cnt = sum((alive_count if c == -2 else (energy if c == -1 else c)) for ot, c in rc.orbs if ot == "Frost")
    est_blk = rc.block * (energy if rc.is_reinforced_body else 1)
    if frost_cnt > 0:
        frost_pv = max(0, 2 + focus)
        if need_block > 0:
            sc += (520.0 + 18.0 * frost_cnt * (1 + frost_pv) + 12.0 * min(need_block, est_blk)) * mult
        else:
            sc += (320.0 + 14.0 * frost_cnt * (1 + frost_pv) + 3.0 * est_blk) * mult
    elif est_blk > 0:
        if need_block > 0:
            useful_blk = min(need_block, int(est_blk * mult))
            sc += 420.0 + 16.0 * useful_blk
        else:
            # Don't waste energy on pure Defend when already fully blocked!
            if rc.damage <= 0 and not rc.orbs and rc.draw <= 0 and rc.energy_next <= 0:
                return -20.0
            sc += 20.0

    # Priority Tier 3: Attacks & Offensive Orbs (Lightning / Glass / Dark / Plasma)
    eff_dmg = rc.damage * (len(orbs) if rc.is_barrage else rc.hits)
    if rc.is_aoe and alive_count > 1:
        eff_dmg = int(eff_dmg * alive_count * 0.9)
    if eff_dmg > 0:
        sc += (240.0 + 9.0 * eff_dmg) * mult
        if rc.is_sunder:
            sc += 60.0
        if rc.weak > 0 and need_block > 0:
            sc += 80.0
        if rc.vuln > 0:
            sc += 45.0
        if rc.is_free_power:
            sc += 50.0

    for ot, cnt in rc.orbs:
        if ot == "Frost":
            continue
        actual_c = energy if cnt == -1 else (alive_count if cnt == -2 else cnt)
        if actual_c <= 0:
            continue
        if ot == "Plasma":
            sc += (460.0 + 60.0 * actual_c) * mult
        elif ot == "Glass":
            sc += (310.0 + 14.0 * max(0, 4 + focus) * actual_c * max(1, alive_count)) * mult
        elif ot == "Lightning":
            sc += (280.0 + 12.0 * max(0, 3 + focus) * actual_c) * mult
        elif ot == "Dark":
            sc += (270.0 + 10.0 * max(0, 6 + focus) * actual_c) * mult

    # Priority Tier 4: Dualcast / Evoke / Draw / Next-turn Energy
    if rc.evoke_front != 0 and orbs:
        f_ot, _f_pv, f_ev = orbs[0]
        times = energy if rc.evoke_front < 0 else rc.evoke_front
        if f_ot == "Plasma":
            sc += 740.0 + 30.0 * times
        elif f_ot == "Frost" and need_block > 0:
            sc += 460.0 + 14.0 * min(need_block, f_ev * times)
        elif f_ot == "Dark" and f_ev >= 14:
            sc += 420.0 + 8.0 * f_ev * times
        elif f_ot in ("Lightning", "Glass"):
            sc += 260.0 + 8.0 * f_ev * times
        elif need_block <= 0:
            sc += 120.0 + 4.0 * f_ev * times
    if rc.evoke_all > 0 and orbs:
        sc += 340.0 + 25.0 * len(orbs)
    if rc.recursion and orbs:
        f_ot, _f_pv, f_ev = orbs[0]
        if f_ot == "Plasma":
            sc += 720.0
        elif f_ot == "Frost" and need_block > 0:
            sc += 360.0 + 10.0 * min(need_block, f_ev)
        else:
            sc += 210.0 + 6.0 * f_ev
    if rc.draw > 0 or rc.is_compile_driver:
        draw_n = len({o[0] for o in orbs}) if rc.is_compile_driver else rc.draw
        if energy - eff_cost >= 1 or eff_cost == 0:
            sc += 340.0 + 25.0 * draw_n
        else:
            sc += 40.0 * draw_n
    if rc.energy_next > 0:
        sc += 180.0 + 35.0 * rc.energy_next
    if rc.weak > 0 and eff_dmg == 0 and need_block > 0:
        sc += 260.0
    if rc.vuln > 0 and eff_dmg == 0:
        sc += 160.0

    # Slight preference for cheaper / 0-cost cards when values are close
    sc -= 12.0 * eff_cost
    return sc


def _draw_cards_from_piles(
    n: int,
    hand: list[_RCard],
    draw_pile: list[_RCard],
    discard_pile: list[_RCard],
    rng: random.Random,
) -> None:
    for _ in range(n):
        if len(hand) >= 10:
            break
        if not draw_pile:
            if not discard_pile:
                break
            draw_pile.extend(discard_pile)
            discard_pile.clear()
            rng.shuffle(draw_pile)
        hand.append(draw_pile.pop())


# ---------------------------------------------------------------------------
# Core Multi-Turn Rollout Simulator for One Candidate + One Sample
# ---------------------------------------------------------------------------

def _simulate_sample(
    s: Any,
    ctx: Any,
    max_energy: int,
    init_str: int,
    init_dex: int,
    init_bias_stacks: int,
    init_spinner: bool,
    init_extra_draw: int,
    hand_rcards: list[_RCard],
    sample_draw_pile: list[_RCard],
    base_discard_pile: list[_RCard],
    reshuffle_seed: int,
    horizon: int,
    t1_eval_cache: dict[int, tuple[Any, ...]],
    combat_mod: Any,
) -> float:
    """Roll forward from Turn-1 candidate `_SimState` through `horizon` future turns."""
    # ---- 1. Turn-1 End-of-Turn & Turn-1 Enemy Attack (cached per candidate) ----
    sid = id(s)
    cached = t1_eval_cache.get(sid)
    if cached is None:
        enemies_t1, orbs_t1, end_block_t1, random_dmg_t1 = combat_mod._simulate_eot(s, ctx)
        eot_hits, eot_hploss_hits, _ = combat_mod._collect_eot_hand_effects(s, enemies_t1, ctx)
        unblocked_t1, raw_inc_t1, _painful_t1, rem_buffer_t1 = combat_mod._calc_unblocked_damage_detail(
            enemies_t1,
            ctx.enemies_meta,
            end_block_t1,
            s.buffer,
            ctx.intangible,
            tainted_added=s.tainted_added,
            init_back_pos=ctx.init_back_attack_pos,
            cur_back_pos=s.back_attack_pos,
            eot_hits=eot_hits,
            eot_hploss_hits=eot_hploss_hits,
            tungsten_rod=ctx.tungsten_rod,
        )
        # Compute Turn-1 draw/seek extras and hand discard list
        t1_extra_draw = 0
        t1_seek = 0
        t1_played_to_discard: list[_RCard] = []
        t1_unplayed_to_discard: list[_RCard] = []
        t1_retained: list[_RCard] = []
        t1_bias_added = 0
        t1_spinner_added = False
        retain_all_t1 = False
        pm = s.played_mask
        for hpos, rc in enumerate(hand_rcards):
            if pm & (1 << hpos):
                if rc.draw > 0:
                    t1_extra_draw += rc.draw
                elif rc.is_compile_driver:
                    t1_extra_draw += len({o[0] for o in orbs_t1})
                if rc.seek > 0:
                    t1_seek += rc.seek
                if rc.bias:
                    t1_bias_added += 1
                if rc.spinner:
                    t1_spinner_added = True
                if rc.is_equilibrium:
                    retain_all_t1 = True
                if rc.card_type != "Power" and not rc.is_exhaust:
                    t1_played_to_discard.append(rc)
            else:
                if s.hand_cleared:
                    if not rc.is_ethereal:
                        t1_unplayed_to_discard.append(rc)
                elif retain_all_t1 or rc.is_retain:
                    t1_retained.append(rc)
                elif not rc.is_ethereal:
                    t1_unplayed_to_discard.append(rc)

        cached = (
            enemies_t1,
            orbs_t1,
            end_block_t1,
            random_dmg_t1,
            unblocked_t1,
            raw_inc_t1,
            rem_buffer_t1,
            t1_extra_draw,
            t1_seek,
            t1_played_to_discard,
            t1_unplayed_to_discard,
            t1_retained,
            t1_bias_added,
            t1_spinner_added,
        )
        t1_eval_cache[sid] = cached

    (
        enemies_t1,
        orbs_t1,
        end_block_t1,
        random_dmg_t1,
        unblocked_t1,
        raw_inc_t1,
        rem_buffer_t1,
        t1_extra_draw,
        t1_seek,
        t1_played_to_discard,
        t1_unplayed_to_discard,
        t1_retained,
        t1_bias_added,
        t1_spinner_added,
    ) = cached

    # Clone mutable state for this sample
    # Enemy tuple in rollout: [hp, block, weak_turns, vuln_turns, slippery, intangible, strength]
    enemies: list[list[Any]] = []
    for pos, e in enumerate(enemies_t1):
        em = ctx.enemies_meta[pos]
        w_t = (1 if em.already_weak else 0) + (1 if e[3] else 0)
        v_t = (1 if em.already_vuln else 0) + (1 if e[4] else 0)
        enemies.append([e[0], e[1], w_t, v_t, e[5], e[6], em.strength])

    # Apply random_dmg_t1 deterministically to best target so Lightning/evoke dmg counts
    if random_dmg_t1 >= 1.0:
        tp = _pick_target(enemies, ctx)
        if tp >= 0:
            _hit_enemy(enemies, tp, int(random_dmg_t1))

    hp = ctx.player_hp - (unblocked_t1 + s.hp_lost_self)
    total_hp_lost = unblocked_t1 + s.hp_lost_self

    # Sandpit T1 check
    sandpit_rem = (ctx.sandpit_amount + s.frantic_escapes_played - 1) if ctx.sandpit_amount > 0 else 0
    if ctx.sandpit_amount > 0 and sandpit_rem <= 0:
        return -50000.0

    # T1 Win / Death checks
    if _all_combat_won(enemies, ctx):
        if hp <= 0:
            return -50000.0
        heal_bonus = min(max(0, ctx.player_max_hp - hp), s.self_repair_heal) * 20.0
        return 50000.0 - 200.0 * total_hp_lost + 600.0 + heal_bonus
    if hp <= 0:
        return -50000.0

    # Prepare mutable draw & discard piles for this sample
    rng = random.Random(reshuffle_seed)
    draw_pile = list(sample_draw_pile)
    discard_pile = list(base_discard_pile)
    discard_pile.extend(t1_played_to_discard)
    discard_pile.extend(t1_unplayed_to_discard)

    # Advance/resolve Turn-1 Seek & Draw cards against the sampled draw_pile!
    # This gives Seek/Skim/Coolheaded their real determinized value on Turn 1.
    orbs: list[list[Any]] = [[o[0], o[1], o[2]] for o in orbs_t1]
    focus = s.focus
    orb_slots = s.orb_slots
    buffer = rem_buffer_t1
    echo_stacks = s.echo_form_stacks
    loop_stacks = s.loop_stacks
    coolant_stacks = s.coolant_stacks
    electrodynamics = s.electrodynamics
    hailstorm_dmg = s.hailstorm_dmg
    thunder_stacks = s.thunder_stacks
    storm_stacks = s.storm_stacks
    consuming_shadow = s.consuming_shadow
    bias_stacks = init_bias_stacks + t1_bias_added
    spinner_active = init_spinner or t1_spinner_added
    str_amt = init_str + s.str_gained
    dex_amt = init_dex + s.dex_gained
    self_repair_heal = s.self_repair_heal
    rem_energy_carry = s.rem_energy if ctx.has_ice_cream else 0
    next_turn_energy = s.energy_next_turn_gained + (1 if (ctx.has_art_of_war and s.attacks_played_turn == 0) else 0)

    # Carry block from Turn 1
    carry_block = 0
    if end_block_t1 > raw_inc_t1:
        surplus = end_block_t1 - raw_inc_t1
        if ctx.retains_block:
            carry_block = surplus
        elif ctx.sturdy_clamp_block > 0:
            carry_block = min(ctx.sturdy_clamp_block, surplus)

    # Resolve Turn-1 Seek/Draw bonus plays using remaining Turn-1 energy (pre-EOT approximation)
    if (t1_seek > 0 or t1_extra_draw > 0) and (draw_pile or discard_pile):
        bonus_hand: list[_RCard] = []
        # Seek tutors highest-value cards from draw_pile
        for _ in range(t1_seek):
            if not draw_pile:
                break
            best_i = 0
            best_v = -1e9
            for idx_d, cand_rc in enumerate(draw_pile):
                v = _card_play_score(
                    cand_rc, max(s.rem_energy, max_energy), end_block_t1, 0,
                    focus, orb_slots, orbs, sum(1 for e in enemies if e[0] > 0),
                    sandpit_rem, s.free_power_next, s.double_power_next, 0, horizon,
                )
                if v > best_v:
                    best_v = v
                    best_i = idx_d
            bonus_hand.append(draw_pile.pop(best_i))
        if t1_extra_draw > 0:
            _draw_cards_from_piles(t1_extra_draw, bonus_hand, draw_pile, discard_pile, rng)
        # Play any cards from bonus_hand that fit in s.rem_energy (e.g. 0-cost or Seek targets!)
        b_energy = s.rem_energy
        b_free_power = s.free_power_next
        b_double_power = s.double_power_next
        while bonus_hand:
            alive_cnt = sum(1 for e in enemies if e[0] > 0)
            if alive_cnt == 0:
                break
            best_idx = -1
            best_sc = 0.0
            for idx_b, rc in enumerate(bonus_hand):
                sc = _card_play_score(
                    rc, b_energy, end_block_t1, 0,
                    focus, orb_slots, orbs, alive_cnt,
                    sandpit_rem, b_free_power, b_double_power, 0, horizon,
                )
                if sc > best_sc:
                    best_sc = sc
                    best_idx = idx_b
            if best_idx < 0:
                break
            rc = bonus_hand.pop(best_idx)
            eff_cost = 0 if (b_free_power and rc.card_type == "Power") else (b_energy if rc.is_x_cost else rc.cost)
            x_val = b_energy if rc.is_x_cost else 0
            b_energy -= eff_cost
            if b_free_power and rc.card_type == "Power":
                b_free_power = False
            reps = 2 if (b_double_power and rc.card_type == "Power") else 1
            if b_double_power and rc.card_type == "Power":
                b_double_power = False
            for _ in range(reps):
                if rc.focus != 0:
                    focus += rc.focus
                    _adjust_orbs_focus(orbs, rc.focus)
                if rc.bias:
                    bias_stacks += 1
                if rc.orb_slots != 0:
                    orb_slots = max(0, orb_slots + rc.orb_slots)
                    while len(orbs) > orb_slots:
                        orbs.pop()
                if rc.echo_form > 0:
                    echo_stacks += rc.echo_form
                if rc.loop > 0:
                    loop_stacks += rc.loop
                if rc.coolant > 0:
                    coolant_stacks += rc.coolant
                if rc.buffer > 0:
                    buffer += rc.buffer
                if rc.hailstorm > 0:
                    hailstorm_dmg += rc.hailstorm
                if rc.electrodynamics:
                    electrodynamics = True
                if rc.thunder > 0:
                    thunder_stacks += rc.thunder
                if rc.storm > 0:
                    storm_stacks += rc.storm
                if rc.consuming_shadow:
                    consuming_shadow = True
                if rc.spinner:
                    spinner_active = True
                if rc.str_gain > 0:
                    str_amt += rc.str_gain
                if rc.dex_gain > 0:
                    dex_amt += rc.dex_gain
                if rc.self_repair > 0:
                    self_repair_heal += rc.self_repair
                if rc.energy_gain > 0:
                    b_energy += rc.energy_gain
                if rc.double_energy:
                    b_energy *= 2
                if rc.energy_next > 0:
                    next_turn_energy += rc.energy_next
                if rc.damage > 0:
                    dmg_per = max(1, rc.damage + str_amt)
                    hits_n = len(orbs) if rc.is_barrage else rc.hits
                    if rc.is_aoe:
                        for pos in range(len(enemies)):
                            if enemies[pos][0] > 0:
                                mult_v = 1.5 if enemies[pos][3] > 0 else 1.0
                                for _h in range(hits_n):
                                    _hit_enemy(enemies, pos, int(dmg_per * mult_v))
                    else:
                        tp = _pick_target(enemies, ctx)
                        if tp >= 0:
                            mult_v = 1.5 if enemies[tp][3] > 0 else 1.0
                            for _h in range(hits_n):
                                if _hit_enemy(enemies, tp, int(dmg_per * mult_v)) and rc.is_sunder:
                                    b_energy += 3
                if rc.orbs:
                    for ot, cnt in rc.orbs:
                        c_n = x_val if cnt == -1 else (sum(1 for e in enemies if e[0] > 0) if cnt == -2 else cnt)
                        for _c in range(max(0, c_n)):
                            _, b_energy = _channel_orb_rollout(
                                ot, orbs, orb_slots, focus, enemies,
                                electrodynamics, thunder_stacks, 0, b_energy, ctx
                            )
                if rc.evoke_front != 0 and orbs:
                    ev_t = x_val if rc.evoke_front < 0 else rc.evoke_front
                    if ev_t > 0:
                        front = orbs.pop(0)
                        for _e in range(ev_t):
                            _, b_energy = _evoke_orb_rollout(
                                front, enemies, electrodynamics, thunder_stacks, 0, b_energy, ctx
                            )
                if storm_stacks > 0 and rc.card_type == "Power":
                    for _st in range(storm_stacks):
                        _, b_energy = _channel_orb_rollout(
                            "Lightning", orbs, orb_slots, focus, enemies,
                            electrodynamics, thunder_stacks, 0, b_energy, ctx
                        )
            if rc.card_type != "Power" and not rc.is_exhaust:
                discard_pile.append(rc)
        for rem_rc in bonus_hand:
            if not rem_rc.is_ethereal:
                discard_pile.append(rem_rc)
        if ctx.has_ice_cream:
            rem_energy_carry = b_energy

    # Dark orb EOT charge & Glass orb EOT decay after Turn 1
    for idx_o, o in enumerate(orbs):
        if o[0] == "Dark" and o[1] > 0:
            o[2] += o[1] * (2 if (idx_o == 0 and ctx.has_cables) else 1)
        elif o[0] == "Glass" and o[1] > 0:
            o[1] = max(0, o[1] - 1)

    retained_hand: list[_RCard] = list(t1_retained)
    has_artifact = ctx.has_artifact

    # ---- 2. Simulate Future Turns (Turns 2 .. 1 + horizon) ----
    for turn_offset in range(1, horizon + 1):
        horizon_left = horizon - turn_offset

        # Reset enemy block & decrement debuff durations
        for e in enemies:
            if e[0] > 0:
                e[1] = 0
                if e[2] > 0:
                    e[2] -= 1
                if e[3] > 0:
                    e[3] -= 1

        # Start-of-turn Biased Cognition focus decay
        if bias_stacks > 0:
            if has_artifact:
                has_artifact = False
            else:
                focus -= bias_stacks
                _adjust_orbs_focus(orbs, -bias_stacks)

        # Start-of-turn energy: max_energy + Ice Cream + next_turn_energy + Plasma passive
        energy = max_energy + rem_energy_carry + next_turn_energy
        rem_energy_carry = 0
        next_turn_energy = 0

        block = carry_block
        carry_block = 0

        # Start-of-turn Plasma passive (incl. Cables)
        for idx_o, o in enumerate(orbs):
            if o[0] == "Plasma":
                reps_p = 2 if (idx_o == 0 and ctx.has_cables) else 1
                energy += max(1, o[1]) * reps_p

        # Start-of-turn Loop triggers on front orb!
        if loop_stacks > 0 and orbs:
            f_o = orbs[0]
            ot, pv = f_o[0], f_o[1]
            if ot == "Frost" and pv > 0:
                block += pv * loop_stacks
            elif ot == "Plasma":
                energy += max(1, pv) * loop_stacks
            elif ot == "Dark" and pv > 0:
                f_o[2] += pv * loop_stacks
            elif ot == "Lightning" and pv > 0:
                for _ in range(loop_stacks):
                    if electrodynamics:
                        for pos in range(len(enemies)):
                            if enemies[pos][0] > 0:
                                _hit_enemy(enemies, pos, pv)
                    else:
                        tp = _pick_target(enemies, ctx)
                        if tp >= 0:
                            _hit_enemy(enemies, tp, pv)
            elif ot == "Glass" and pv > 0:
                for _ in range(loop_stacks):
                    for pos in range(len(enemies)):
                        if enemies[pos][0] > 0:
                            _hit_enemy(enemies, pos, pv)

        # Start-of-turn Coolant block (coolant_stacks * unique orb types)
        if coolant_stacks > 0 and orbs:
            block += coolant_stacks * len({o[0] for o in orbs})

        # Start-of-turn Spinner (channels 1 Glass orb)
        if spinner_active and orb_slots > 0:
            block, energy = _channel_orb_rollout(
                "Glass", orbs, orb_slots, focus, enemies,
                electrodynamics, thunder_stacks, block, energy, ctx
            )

        if _all_combat_won(enemies, ctx):
            heal_bonus = min(max(0, ctx.player_max_hp - hp), self_repair_heal) * 20.0
            return 50000.0 - 200.0 * total_hp_lost + 300.0 * (horizon_left + 1) + heal_bonus

        # Estimate incoming enemy damage this future turn (before playing cards)
        est_inc_dmg, _ = _estimate_enemy_turn_attacks(enemies, ctx, turn_offset)

        # Draw 5 cards (+ Machine Learning / extra draw)
        hand: list[_RCard] = retained_hand
        retained_hand = []
        _draw_cards_from_piles(5 + init_extra_draw, hand, draw_pile, discard_pile, rng)

        # Greedy turn loop
        echo_left = echo_stacks
        free_power = False
        double_power = False
        attacks_this_turn = 0
        retain_this_turn = False
        plays_guard = 0

        while hand and plays_guard < 16:
            plays_guard += 1
            alive_cnt = sum(1 for e in enemies if e[0] > 0)
            if alive_cnt == 0 or _all_combat_won(enemies, ctx):
                break

            passive_frost = _calc_passive_frost(orbs, ctx.has_cables, ctx.passive_block_extra)
            need_block = max(0, est_inc_dmg - (block + passive_frost))

            best_idx = -1
            best_sc = 0.0
            for idx_h, rc in enumerate(hand):
                sc = _card_play_score(
                    rc, energy, block, need_block,
                    focus, orb_slots, orbs, alive_cnt,
                    sandpit_rem, free_power, double_power, echo_left, horizon_left,
                )
                if sc > best_sc:
                    best_sc = sc
                    best_idx = idx_h

            if best_idx < 0:
                break

            rc = hand.pop(best_idx)
            eff_cost = 0 if (free_power and rc.card_type == "Power") else (energy if rc.is_x_cost else rc.cost)
            x_val = energy if rc.is_x_cost else 0
            energy -= eff_cost
            if free_power and rc.card_type == "Power":
                free_power = False

            reps = 1
            if echo_left > 0:
                reps += 1
                echo_left -= 1
            if double_power and rc.card_type == "Power":
                reps += 1
                double_power = False

            if rc.card_type == "Attack":
                attacks_this_turn += 1

            for _rep in range(reps):
                # Frantic Escape (Sandpit)
                if rc.is_frantic_escape:
                    sandpit_rem += 1

                # Scaling & Powers
                if rc.focus != 0:
                    focus += rc.focus
                    _adjust_orbs_focus(orbs, rc.focus)
                if rc.bias:
                    bias_stacks += 1
                if rc.orb_slots != 0:
                    orb_slots = max(0, orb_slots + rc.orb_slots)
                    while len(orbs) > orb_slots:
                        orbs.pop()
                if rc.echo_form > 0:
                    echo_stacks += rc.echo_form
                if rc.loop > 0:
                    loop_stacks += rc.loop
                if rc.coolant > 0:
                    coolant_stacks += rc.coolant
                if rc.buffer > 0:
                    buffer += rc.buffer
                if rc.hailstorm > 0:
                    hailstorm_dmg += rc.hailstorm
                if rc.electrodynamics:
                    electrodynamics = True
                if rc.thunder > 0:
                    thunder_stacks += rc.thunder
                if rc.storm > 0:
                    storm_stacks += rc.storm
                if rc.consuming_shadow:
                    consuming_shadow = True
                if rc.spinner:
                    spinner_active = True
                if rc.str_gain > 0:
                    str_amt += rc.str_gain
                if rc.dex_gain > 0:
                    dex_amt += rc.dex_gain
                if rc.self_repair > 0:
                    self_repair_heal += rc.self_repair
                if rc.is_free_power:
                    free_power = True
                if rc.is_double_power:
                    double_power = True
                if rc.is_equilibrium:
                    retain_this_turn = True

                # Block
                if rc.is_reinforced_body:
                    if x_val > 0:
                        block += max(0, rc.block + dex_amt) * x_val
                elif rc.block > 0:
                    if not (rc.is_auto_shields and block > 0):
                        block += max(0, rc.block + dex_amt)

                # Energy
                if rc.energy_gain > 0:
                    energy += rc.energy_gain
                if rc.double_energy:
                    energy *= 2
                if rc.energy_next > 0:
                    next_turn_energy += rc.energy_next

                # Damage & Debuffs
                if rc.damage > 0:
                    dmg_per = max(1, rc.damage + str_amt)
                    hits_n = len(orbs) if rc.is_barrage else rc.hits
                    if rc.is_aoe:
                        for pos in range(len(enemies)):
                            if enemies[pos][0] > 0:
                                mult_v = 1.5 if enemies[pos][3] > 0 else 1.0
                                for _h in range(hits_n):
                                    _hit_enemy(enemies, pos, int(dmg_per * mult_v))
                                if rc.weak > 0:
                                    enemies[pos][2] += rc.weak
                                if rc.vuln > 0:
                                    enemies[pos][3] += rc.vuln
                    else:
                        tp = _pick_target(enemies, ctx)
                        if tp >= 0:
                            mult_v = 1.5 if enemies[tp][3] > 0 else 1.0
                            for _h in range(hits_n):
                                killed = _hit_enemy(enemies, tp, int(dmg_per * mult_v))
                                if killed and rc.is_sunder:
                                    energy += 3
                                # Thorns/Sharp Hide retaliation on attacks
                                em_t = ctx.enemies_meta[tp]
                                retal = em_t.has_thorns + em_t.sharp_hide
                                if retal > 0 and enemies[tp][0] > 0:
                                    r_loss, block, buffer = _apply_enemy_hits_to_player(
                                        [retal], block, buffer, ctx.tungsten_rod
                                    )
                                    hp -= r_loss
                                    total_hp_lost += r_loss
                            if enemies[tp][0] > 0:
                                if rc.weak > 0:
                                    enemies[tp][2] += rc.weak
                                if rc.vuln > 0:
                                    enemies[tp][3] += rc.vuln
                elif rc.weak > 0 or rc.vuln > 0:
                    tp = _pick_target(enemies, ctx)
                    if tp >= 0:
                        enemies[tp][2] += rc.weak
                        enemies[tp][3] += rc.vuln

                # Orbs channeled
                if rc.orbs:
                    for ot, cnt in rc.orbs:
                        if cnt == -1:
                            c_n = x_val
                        elif cnt == -2:
                            c_n = sum(1 for e in enemies if e[0] > 0)
                        else:
                            c_n = cnt
                        for _c in range(max(0, c_n)):
                            block, energy = _channel_orb_rollout(
                                ot, orbs, orb_slots, focus, enemies,
                                electrodynamics, thunder_stacks, block, energy, ctx
                            )

                # Darkness passive boost on existing Dark orbs
                if rc.is_darkness:
                    for o in orbs:
                        if o[0] == "Dark" and o[1] > 0:
                            o[2] += o[1]

                # Evokes
                if rc.evoke_front != 0 and orbs:
                    ev_t = x_val if rc.evoke_front < 0 else rc.evoke_front
                    if ev_t > 0:
                        front = orbs.pop(0)
                        for _e in range(ev_t):
                            block, energy = _evoke_orb_rollout(
                                front, enemies, electrodynamics, thunder_stacks, block, energy, ctx
                            )
                if rc.recursion and orbs:
                    front = orbs.pop(0)
                    block, energy = _evoke_orb_rollout(
                        front, enemies, electrodynamics, thunder_stacks, block, energy, ctx
                    )
                    # Re-channel same orb (preserving Dark charge)
                    if front[0] == "Dark":
                        orbs.append([front[0], front[1], front[2]])
                    else:
                        pv_r, ev_r = _orb_vals(front[0], focus)
                        orbs.append([front[0], pv_r, ev_r])
                if rc.evoke_all > 0 and orbs:
                    evoked_list = orbs
                    orbs = []
                    for o in evoked_list:
                        for _e in range(rc.evoke_all):
                            block, energy = _evoke_orb_rollout(
                                o, enemies, electrodynamics, thunder_stacks, block, energy, ctx
                            )
                if rc.fission and orbs:
                    n_o = len(orbs)
                    if rc.fission_upg:
                        for o in orbs:
                            block, energy = _evoke_orb_rollout(
                                o, enemies, electrodynamics, thunder_stacks, block, energy, ctx
                            )
                    orbs = []
                    energy += n_o
                    _draw_cards_from_piles(n_o, hand, draw_pile, discard_pile, rng)

                # Storm passive on Power played
                if storm_stacks > 0 and rc.card_type == "Power":
                    for _st in range(storm_stacks):
                        block, energy = _channel_orb_rollout(
                            "Lightning", orbs, orb_slots, focus, enemies,
                            electrodynamics, thunder_stacks, block, energy, ctx
                        )

                # Draw / Seek / Reboot
                if rc.seek > 0 and draw_pile:
                    for _sk in range(rc.seek):
                        if not draw_pile or len(hand) >= 10:
                            break
                        best_i = 0
                        best_v = -1e9
                        for idx_d, cand_rc in enumerate(draw_pile):
                            v = _card_play_score(
                                cand_rc, max(energy, 1), block, need_block,
                                focus, orb_slots, orbs, alive_cnt,
                                sandpit_rem, free_power, double_power, echo_left, horizon_left,
                            )
                            if v > best_v:
                                best_v = v
                                best_i = idx_d
                        hand.append(draw_pile.pop(best_i))
                elif rc.is_reboot:
                    for rem_c in hand:
                        if not rem_c.is_ethereal:
                            discard_pile.append(rem_c)
                    hand.clear()
                    draw_pile.extend(discard_pile)
                    discard_pile.clear()
                    rng.shuffle(draw_pile)
                    _draw_cards_from_piles(rc.draw, hand, draw_pile, discard_pile, rng)
                elif rc.is_compile_driver:
                    n_u = len({o[0] for o in orbs})
                    if n_u > 0:
                        _draw_cards_from_piles(n_u, hand, draw_pile, discard_pile, rng)
                elif rc.draw > 0:
                    _draw_cards_from_piles(rc.draw, hand, draw_pile, discard_pile, rng)

            # Card destination after play
            if rc.card_type != "Power" and not rc.is_exhaust:
                discard_pile.append(rc)

            if hp <= 0:
                return -50000.0
            if _all_combat_won(enemies, ctx):
                heal_bonus = min(max(0, ctx.player_max_hp - hp), self_repair_heal) * 20.0
                return 50000.0 - 200.0 * total_hp_lost + 300.0 * (horizon_left + 1) + heal_bonus

        # ---- End of Future Turn ----
        if ctx.has_ice_cream and energy > 0:
            rem_energy_carry = energy
        if ctx.has_art_of_war and attacks_this_turn == 0:
            next_turn_energy += 1

        # End-of-turn passive block (Orichalcum, Plating/Metallicize, Frost + Cables)
        if ctx.has_orichalcum and block == 0:
            block += 6
        block += _calc_passive_frost(orbs, ctx.has_cables, ctx.passive_block_extra)

        # End-of-turn passive orb damage (Glass, Lightning, Hailstorm, Consuming Shadow, Parrying Shield)
        for idx_o, o in enumerate(orbs):
            reps_o = 2 if (idx_o == 0 and ctx.has_cables) else 1
            ot, pv = o[0], o[1]
            if ot == "Glass" and pv > 0:
                for _ in range(reps_o):
                    for pos in range(len(enemies)):
                        if enemies[pos][0] > 0:
                            _hit_enemy(enemies, pos, pv)
            elif ot == "Lightning" and pv > 0:
                for _ in range(reps_o):
                    if electrodynamics:
                        for pos in range(len(enemies)):
                            if enemies[pos][0] > 0:
                                _hit_enemy(enemies, pos, pv)
                    else:
                        tp = _pick_target(enemies, ctx)
                        if tp >= 0:
                            _hit_enemy(enemies, tp, pv)
            elif ot == "Dark" and pv > 0:
                o[2] += pv * reps_o

        if hailstorm_dmg > 0 and any(o[0] == "Frost" for o in orbs):
            for pos in range(len(enemies)):
                if enemies[pos][0] > 0:
                    _hit_enemy(enemies, pos, hailstorm_dmg)

        if consuming_shadow and orbs:
            front = orbs.pop(0)
            block, _ = _evoke_orb_rollout(
                front, enemies, electrodynamics, thunder_stacks, block, energy, ctx
            )

        if ctx.parrying_shield_block > 0 and ctx.parrying_shield_dmg > 0 and block >= ctx.parrying_shield_block:
            tp = _pick_target(enemies, ctx)
            if tp >= 0:
                _hit_enemy(enemies, tp, ctx.parrying_shield_dmg)

        # Decay Glass orbs after EOT trigger
        for o in orbs:
            if o[0] == "Glass" and o[1] > 0:
                o[1] = max(0, o[1] - 1)

        # Check combat won before enemies attack!
        if _all_combat_won(enemies, ctx):
            heal_bonus = min(max(0, ctx.player_max_hp - hp), self_repair_heal) * 20.0
            return 50000.0 - 200.0 * total_hp_lost + 300.0 * (horizon_left + 1) + heal_bonus

        # EOT hand status damage (Burn / Wither / Decay) + discard/retain remaining hand
        eot_card_hits: list[int] = []
        for rem_c in hand:
            if rem_c.eot_dmg > 0:
                eot_card_hits.append(rem_c.eot_dmg)
            if retain_this_turn or rem_c.is_retain:
                retained_hand.append(rem_c)
            elif not rem_c.is_ethereal:
                discard_pile.append(rem_c)

        # Sandpit decrement (future turns: penalize critically low sandpit without
        # fabricating a -50000 death on Turn 3 when Frantic Escape will cycle back)
        if ctx.sandpit_amount > 0:
            sandpit_rem -= 1
            if sandpit_rem <= 0:
                total_hp_lost += 12
                sandpit_rem = 1

        # Enemy attacks!
        _, enemy_hits = _estimate_enemy_turn_attacks(enemies, ctx, turn_offset)
        if eot_card_hits:
            enemy_hits.extend(eot_card_hits)
        hp_lost_turn, rem_block_after, buffer = _apply_enemy_hits_to_player(
            enemy_hits, block, buffer, ctx.tungsten_rod
        )
        hp -= hp_lost_turn
        total_hp_lost += hp_lost_turn
        if hp <= 0:
            return -50000.0

        # Block retention into next turn
        if rem_block_after > 0:
            if ctx.retains_block:
                carry_block = rem_block_after
            elif ctx.sturdy_clamp_block > 0:
                carry_block = min(ctx.sturdy_clamp_block, rem_block_after)

    # ---- 3. End-of-Horizon Evaluation ----
    if _all_combat_won(enemies, ctx):
        heal_bonus = min(max(0, ctx.player_max_hp - hp), self_repair_heal) * 20.0
        return 50000.0 - 200.0 * total_hp_lost + heal_bonus
    if hp <= 0:
        return -50000.0

    # Remaining enemy HP weighted by combat context (exact Queen/Amalgam/Kin Follower logic)
    total_enemy_hp = 0.0
    boss_mech_bonus = 0.0
    hp_w = ctx.enemy_hp_weights
    has_weights = len(hp_w) == len(enemies)
    base_dmg_w = max(1.0, float(getattr(combat_mod, "_DMG_WEIGHT", 9.5)))
    for pos, e in enumerate(enemies):
        em = ctx.enemies_meta[pos]
        if em.hp <= 0:
            continue
        if e[0] <= 0:
            # Dead enemy permanently stops attacking/scaling past horizon
            if not em.is_minion or em.inc_dmg > 0 or em.is_buffing or "kin follower" in em.name.lower():
                boss_mech_bonus += 95.0 if "kin follower" in em.name.lower() else 65.0
            continue
        if has_weights:
            w_ratio = max(0.15, min(1.5, hp_w[pos] / base_dmg_w))
            total_enemy_hp += e[0] * w_ratio
        else:
            total_enemy_hp += float(e[0])
        if em.slippery > 0 and e[4] > 0:
            boss_mech_bonus -= 45.0 * e[4]
        # Ceremonial Beast: Plow threshold stun
        if em.plow_amount > 0 and em.hp > em.plow_amount:
            if e[0] <= em.plow_amount:
                boss_mech_bonus += 240.0

    # Kaiser Crab: CrabRage penalty for killing one arm while the other has > 60 HP
    if len(ctx.crab_init) >= 2:
        dead_crabs = sum(1 for p in ctx.crab_init if enemies[p][0] <= 0)
        alive_crabs = [p for p in ctx.crab_init if enemies[p][0] > 0]
        if dead_crabs > 0 and alive_crabs:
            max_surv = max(enemies[p][0] for p in alive_crabs)
            if max_surv > 60:
                boss_mech_bonus -= (550.0 + 4.0 * max_surv) * dead_crabs

    frost_orbs = sum(1 for o in orbs if o[0] == "Frost")
    delta_slots = max(0, orb_slots - ctx.init_orb_slots)
    delta_focus = max(0, focus - ctx.init_focus)
    score = (
        _ROLLOUT_HP_W * hp
        - _ROLLOUT_DMG_W * total_enemy_hp
        + 18.0 * focus * (1 + frost_orbs)
        + 12.0 * orb_slots
        + boss_mech_bonus
    )
    # Horizon continuation value for orb slots, orbs & persistent powers surviving into Turns 4+
    score += 85.0 * delta_slots
    score += 22.0 * delta_focus * max(1, orb_slots - 1)
    for o in orbs:
        ot, pv, ev = o[0], o[1], o[2]
        if ot == "Frost":
            score += 24.0 + 3.0 * pv
        elif ot == "Lightning":
            score += 20.0 + 2.5 * pv
        elif ot == "Glass":
            score += 10.0 + 5.5 * pv
        elif ot == "Plasma":
            score += 42.0
        elif ot == "Dark":
            score += 24.0 + 1.8 * ev
    score += 45.0 * min(buffer, 3)
    score += 140.0 * echo_stacks
    score += 55.0 * loop_stacks
    score += 55.0 * coolant_stacks
    if electrodynamics:
        score += 70.0
    if hailstorm_dmg > 0:
        score += 6.0 * hailstorm_dmg
    if thunder_stacks > 0:
        score += 5.0 * thunder_stacks
    if consuming_shadow:
        score += 45.0
    if spinner_active:
        score += 45.0
    score += 20.0 * (str_amt + dex_amt)
    score += min(max(0, ctx.player_max_hp - hp), self_repair_heal) * 28.0
    if ctx.sandpit_amount > 0 and sandpit_rem <= 1:
        score -= 180.0
    return score


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def evaluate_candidates_rollout(
    state: dict[str, Any],
    ctx: Any,
    candidates: list[Any],
    k_samples: int = 4,
    horizon: int = 2,
) -> int:
    """Select the best candidate index among top turn-1 `_SimState` plans via
    determinized Monte Carlo rollout over `k_samples` shuffles and `horizon` future turns.

    `candidates` may be a list of `(beam_score, first_priority, first_action, sim_state)`
    tuples (as produced by `_run_beam_search`) or bare `_SimState` objects.
    Evaluates up to the top 5 candidates and returns the winning index in `candidates`.
    """
    n_cands = min(len(candidates), 5)
    if n_cands <= 1:
        return 0

    from . import combat as combat_mod

    # Unpack candidates cleanly
    unpacked: list[tuple[float, float, Any]] = []
    for idx in range(n_cands):
        item = candidates[idx]
        if isinstance(item, tuple) and len(item) >= 4:
            unpacked.append((float(item[0]), float(item[1]), item[3]))
        else:
            unpacked.append((0.0, 0.0, item))

    # Precompile piles & hand ONCE per decision
    deck_lookup = _build_deck_lookup(state)
    card_cache: dict[tuple[str, int, str, bool], _RCard] = {}

    raw_draw = state.get("draw_pile") or []
    raw_discard = state.get("discard_pile") or []
    raw_hand = state.get("hand") or []

    base_draw_cards = [
        _compile_rcard(c, deck_lookup, card_cache)
        for c in raw_draw
        if isinstance(c, dict)
    ]
    base_discard_cards = [
        _compile_rcard(c, deck_lookup, card_cache)
        for c in raw_discard
        if isinstance(c, dict)
    ]
    hand_rcards = [
        _compile_rcard(c, deck_lookup, card_cache)
        for c in raw_hand
        if isinstance(c, dict)
    ]

    # Parse player persistent combat stats (Strength, Dexterity, Bias, Spinner, Extra Draw)
    p_powers = combat_mod._parse_powers(state.get("player_powers"))
    init_str = p_powers.get("STRENGTH", 0)
    init_dex = p_powers.get("DEXTERITY", 0)
    init_bias = combat_mod._has_power(p_powers, "BIAS", "BIASED_COGNITION")
    init_spinner = combat_mod._has_power(p_powers, "SPINNER") > 0
    init_extra_draw = combat_mod._has_power(p_powers, "MACHINE_LEARNING", "DRAW_CARD")

    max_energy = max(1, _safe_int(state.get("max_energy"), 3))

    # Turn-invariant Common Random Numbers (CRN) seed so consecutive card plays
    # within the same turn see the exact same determinized futures (no mid-turn oscillation).
    run_ctx = state.get("context") or {}
    floor_num = _safe_int(run_ctx.get("floor"), 0)
    base_seed = (
        (ctx.act * 1000003)
        ^ (floor_num * 97531)
        ^ (ctx.round_num * 9176)
        ^ (len(base_draw_cards) * 17)
        ^ (ctx.player_max_hp * 7)
    ) & 0x7FFFFFFF
    # Pre-generate the k_samples draw_pile shuffles using Common Random Numbers
    # + antithetic pairs (dp, reversed(dp)) to cut Monte Carlo variance at k_samples=4!
    samples_k = max(1, int(k_samples))
    horizon_n = max(1, int(horizon))
    shuffled_draws: list[tuple[list[_RCard], int]] = []
    prev_dp: Optional[list[_RCard]] = None
    for s_idx in range(samples_k):
        s_seed = (base_seed + (s_idx + 1) * 2654435761) & 0x7FFFFFFF
        if (s_idx & 1) == 1 and prev_dp is not None and len(prev_dp) >= 2:
            dp = list(reversed(prev_dp))
        else:
            s_rng = random.Random(s_seed)
            dp = list(base_draw_cards)
            s_rng.shuffle(dp)
            prev_dp = dp
        shuffled_draws.append((dp, (s_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF))

    t1_eval_cache: dict[int, tuple[Any, ...]] = {}
    rollout_evs: list[float] = []
    beam_scores: list[float] = [u[0] for u in unpacked]
    max_beam = max(beam_scores)

    for c_idx in range(n_cands):
        _b_sc, _f_prio, sim_st = unpacked[c_idx]
        ev_sum = 0.0
        for dp_sample, reshuffle_seed in shuffled_draws:
            ev_sum += _simulate_sample(
                s=sim_st,
                ctx=ctx,
                max_energy=max_energy,
                init_str=init_str,
                init_dex=init_dex,
                init_bias_stacks=init_bias,
                init_spinner=init_spinner,
                init_extra_draw=init_extra_draw,
                hand_rcards=hand_rcards,
                sample_draw_pile=dp_sample,
                base_discard_pile=base_discard_cards,
                reshuffle_seed=reshuffle_seed,
                horizon=horizon_n,
                t1_eval_cache=t1_eval_cache,
                combat_mod=combat_mod,
            )
        rollout_evs.append(ev_sum / float(samples_k))

    # If every candidate died in every rollout sample, fall back to Turn-1 beam best (index 0)
    if all(ev <= -49999.0 for ev in rollout_evs):
        return 0

    # Combine multi-turn rollout EV with Turn-1 beam score
    # (if candidates were passed as bare _SimState objects, beam_scores are all 0.0
    # so rollout EV acts as pure selector).
    best_idx = 0
    best_comb = -1e18
    best_prio = -1e18
    for c_idx in range(n_cands):
        beam_delta = beam_scores[c_idx] - max_beam  # <= 0.0
        comb = _ROLLOUT_WEIGHT * rollout_evs[c_idx] + beam_delta
        prio = unpacked[c_idx][1]
        if comb > best_comb + 1e-6 or (abs(comb - best_comb) <= 1e-6 and prio > best_prio):
            best_comb = comb
            best_prio = prio
            best_idx = c_idx

    return best_idx
