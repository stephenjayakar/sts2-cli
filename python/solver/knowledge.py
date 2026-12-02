"""STS2 Defect Blitz Ascension 5 domain knowledge base.

Pure stdlib module providing:
- CARD_INFO and get_card_info(card) for all 91 STS2 Defect cards + colorless/fallback inference
- evaluate_blitz_entry(entry, player, context) for all 20 BlitzMerchantEntryType entries
- score_event_option(event_name, option, player, context) for Neow, Act 2/3 Ancients, and events
"""

from __future__ import annotations

import json
import os
import re
from typing import Any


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


# Optional tunable shop/curse overrides (defaults = Candidate #10 validated optimal)
_CURSE_PEN_MULT = _env_float("STS2_CURSE_PEN_MULT", 0.8, "curse_pen_mult")
_SHOP_POTION_BONUS = _env_float("STS2_SHOP_POTION_BONUS", 1.2, "shop_potion_bonus")
_SHOP_RELIC_BONUS = _env_float("STS2_SHOP_RELIC_BONUS", 0.37, "shop_relic_bonus")
_SHOP_REMOVAL_BONUS = _env_float("STS2_SHOP_REMOVAL_BONUS", 0.0, "shop_removal_bonus")
_SHOP_UPGRADE_BONUS = _env_float("STS2_SHOP_UPGRADE_BONUS", 0.0, "shop_upgrade_bonus")
_SHOP_RARE_BONUS = _env_float("STS2_SHOP_RARE_BONUS", 0.0, "shop_rare_bonus")
_SHOP_TWO_RELICS_BONUS = _env_float("STS2_SHOP_TWO_RELICS_BONUS", 0.0, "shop_two_relics_bonus")
_SHOP_TWO_MORE_BONUS = _env_float("STS2_SHOP_TWO_MORE_BONUS", 0.0, "shop_two_more_bonus")
_SHOP_FULL_HEAL_THRESH = _env_float("STS2_SHOP_FULL_HEAL_THRESH", 0.42, "shop_full_heal_thresh")
_SHOP_ENCHANT_BONUS = _env_float("STS2_SHOP_ENCHANT_BONUS", 0.0, "shop_enchant_bonus")
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_=#]+\]")
_TEMPLATE_RE = re.compile(r"\{[^}]+\}")


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    s = _TAG_RE.sub("", text)
    s = _TEMPLATE_RE.sub("", s)
    return s.strip()


def _normalize_card_id(raw_id: str | None) -> str:
    if not raw_id:
        return ""
    s = str(raw_id).strip()
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    return s.upper()


def _normalize_card_name(raw_name: str | None) -> str:
    if not raw_name:
        return ""
    s = str(raw_name).strip()
    # Bilingual format: "Ball Lightning / 球状闪电"
    if " / " in s:
        s = s.split(" / ", 1)[0].strip()
    # Strip upgrade suffix "+" or "+1"
    s = re.sub(r"\+\d*$", "", s).strip()
    return s.lower()


def _extract_option_id(option: dict[str, Any]) -> str:
    text_key = option.get("text_key") or ""
    if text_key:
        parts = str(text_key).split(".")
        return parts[-1].upper()
    title = _normalize_card_name(option.get("title", "")).replace("'", "").replace("\u2019", "")
    return re.sub(r"[^a-z0-9]+", "_", title).strip("_").upper()


def _card_entry(
    tier: float,
    role: str,
    orb_channel: str | None = None,
    orb_count: int = 0,
    is_aoe: bool = False,
    is_scaling: bool = False,
    upgrade_priority: float = 4.0,
    max_copies: int = 2,
) -> dict[str, Any]:
    return {
        "tier": float(tier),
        "role": role,
        "orb_channel": orb_channel,
        "orb_count": int(orb_count),
        "is_aoe": bool(is_aoe),
        "is_scaling": bool(is_scaling),
        "upgrade_priority": float(upgrade_priority),
        "max_copies": int(max_copies),
    }


# ---------------------------------------------------------------------------
# Complete STS2 Defect Card Pool (all 91 cards from DefectCardPool)
# + common Colorless / Ancient / Status / Curse cards
# ---------------------------------------------------------------------------

CARD_INFO: dict[str, dict[str, Any]] = {
    # === Starters ===
    "STRIKE_DEFECT": _card_entry(1.0, "starter", upgrade_priority=0.5, max_copies=0),
    "DEFEND_DEFECT": _card_entry(1.5, "starter", upgrade_priority=1.0, max_copies=0),
    "ZAP": _card_entry(4.0, "lightning", orb_channel="Lightning", orb_count=1, upgrade_priority=8.5, max_copies=1),
    "DUALCAST": _card_entry(5.0, "evoke", upgrade_priority=8.6, max_copies=1),

    # === Focus & Orb Slot Scaling (S / A+ tier) ===
    "DEFRAGMENT": _card_entry(9.7, "focus", is_scaling=True, upgrade_priority=9.8, max_copies=3),
    "BIASED_COGNITION": _card_entry(9.8, "focus", is_scaling=True, upgrade_priority=9.5, max_copies=2),
    "CAPACITOR": _card_entry(8.4, "orb_slot", is_scaling=True, upgrade_priority=8.0, max_copies=1),
    "LOOP": _card_entry(9.0, "scaling", is_scaling=True, upgrade_priority=8.5, max_copies=1),
    "ECHO_FORM": _card_entry(9.4, "scaling", is_scaling=True, upgrade_priority=4.5, max_copies=1),
    "FOCUSED_STRIKE": _card_entry(6.4, "focus", upgrade_priority=6.0, max_copies=2),
    "HOTFIX": _card_entry(5.2, "focus", upgrade_priority=5.0, max_copies=1),
    "SYNCHRONIZE": _card_entry(6.2, "focus", upgrade_priority=6.0, max_copies=1),
    "MODDED": _card_entry(8.1, "orb_slot", is_scaling=True, upgrade_priority=6.5, max_copies=1),
    "SIGNAL_BOOST": _card_entry(6.2, "scaling", is_scaling=True, upgrade_priority=7.2, max_copies=1),
    "SUBROUTINE": _card_entry(6.3, "energy", is_scaling=True, upgrade_priority=7.0, max_copies=1),

    # === Frost Orbs & Defense ===
    "GLACIER": _card_entry(9.8, "frost", orb_channel="Frost", orb_count=2, upgrade_priority=8.4, max_copies=3),
    "COOLHEADED": _card_entry(8.9, "frost", orb_channel="Frost", orb_count=1, upgrade_priority=9.0, max_copies=3),
    "COLD_SNAP": _card_entry(8.5, "frost", orb_channel="Frost", orb_count=1, upgrade_priority=6.2, max_copies=2),
    "CHILL": _card_entry(8.6, "frost", orb_channel="Frost", orb_count=1, is_aoe=True, upgrade_priority=7.8, max_copies=2),
    "ICE_LANCE": _card_entry(6.2, "frost", orb_channel="Frost", orb_count=3, upgrade_priority=7.2, max_copies=1),
    "HIBERNATE": _card_entry(7.4, "frost", orb_channel="Frost", orb_count=2, upgrade_priority=6.5, max_copies=2),
    "COOLANT": _card_entry(9.2, "block", is_scaling=True, upgrade_priority=8.2, max_copies=1),
    "HAILSTORM": _card_entry(9.2, "aoe", is_aoe=True, is_scaling=True, upgrade_priority=8.2, max_copies=1),

    # === Lightning & AoE ===
    "ELECTRODYNAMICS": _card_entry(9.6, "lightning", orb_channel="Lightning", orb_count=2, is_aoe=True, is_scaling=True, upgrade_priority=9.0, max_copies=1),
    "BALL_LIGHTNING": _card_entry(8.7, "lightning", orb_channel="Lightning", orb_count=1, upgrade_priority=6.8, max_copies=2),
    "LIGHTNING_ROD": _card_entry(8.3, "lightning", orb_channel="Lightning", orb_count=1, upgrade_priority=7.4, max_copies=2),
    "STORM": _card_entry(4.8, "lightning", orb_channel="Lightning", orb_count=1, is_scaling=True, upgrade_priority=4.5, max_copies=1),
    "TEMPEST": _card_entry(6.0, "lightning", orb_channel="Lightning", orb_count=2, upgrade_priority=6.5, max_copies=1),
    "TESLA_COIL": _card_entry(7.6, "lightning", upgrade_priority=8.2, max_copies=2),
    "THUNDER": _card_entry(7.4, "lightning", is_scaling=True, upgrade_priority=7.2, max_copies=1),
    "VOLTAIC": _card_entry(8.2, "lightning", orb_channel="Lightning", orb_count=3, upgrade_priority=7.2, max_copies=1),
    "SWEEPING_BEAM": _card_entry(7.8, "aoe", is_aoe=True, upgrade_priority=6.5, max_copies=2),
    "HYPERBEAM": _card_entry(5.0, "aoe", is_aoe=True, upgrade_priority=5.0, max_copies=1),
    "SHATTER": _card_entry(9.4, "aoe", is_aoe=True, upgrade_priority=8.6, max_copies=2),

    # === Glass Orbs (STS2 AoE Orbs) ===
    "GLASSWORK": _card_entry(7.0, "glass", orb_channel="Glass", orb_count=1, is_aoe=True, upgrade_priority=6.2, max_copies=2),
    "REFRACT": _card_entry(8.1, "glass", orb_channel="Glass", orb_count=2, is_aoe=True, upgrade_priority=7.0, max_copies=2),
    "SPINNER": _card_entry(8.9, "glass", orb_channel="Glass", orb_count=1, is_aoe=True, is_scaling=True, upgrade_priority=9.2, max_copies=1),

    # === Dark Orbs ===
    "DOOM_AND_GLOOM": _card_entry(8.5, "dark", orb_channel="Dark", orb_count=1, is_aoe=True, upgrade_priority=7.2, max_copies=2),
    "DARKNESS": _card_entry(6.4, "dark", orb_channel="Dark", orb_count=1, is_scaling=True, upgrade_priority=7.0, max_copies=1),
    "NULL": _card_entry(7.4, "dark", orb_channel="Dark", orb_count=1, upgrade_priority=6.0, max_copies=2),
    "SHADOW_SHIELD": _card_entry(7.9, "dark", orb_channel="Dark", orb_count=1, upgrade_priority=6.5, max_copies=2),
    "CONSUMING_SHADOW": _card_entry(8.4, "dark", orb_channel="Dark", orb_count=2, is_scaling=True, upgrade_priority=8.0, max_copies=1),
    "RAINBOW": _card_entry(7.0, "frost", orb_channel="Frost", orb_count=3, upgrade_priority=7.4, max_copies=1),
    # === Plasma & Energy ===
    "FUSION": _card_entry(8.8, "plasma", orb_channel="Plasma", orb_count=1, is_scaling=True, upgrade_priority=9.0, max_copies=2),
    "METEOR_STRIKE": _card_entry(6.0, "plasma", orb_channel="Plasma", orb_count=3, is_scaling=True, upgrade_priority=6.5, max_copies=1),
    "TURBO": _card_entry(8.1, "energy", upgrade_priority=7.2, max_copies=2),
    "DOUBLE_ENERGY": _card_entry(6.8, "energy", upgrade_priority=8.0, max_copies=1),
    "CHARGE_BATTERY": _card_entry(8.2, "block", upgrade_priority=6.5, max_copies=2),
    "RECYCLE": _card_entry(4.0, "energy", upgrade_priority=4.5, max_copies=1),
    "SUPERCRITICAL": _card_entry(9.0, "energy", upgrade_priority=7.8, max_copies=1),
    "ENERGY_SURGE": _card_entry(6.6, "energy", upgrade_priority=6.0, max_copies=1),
    "SCAVENGE": _card_entry(6.8, "energy", upgrade_priority=6.0, max_copies=1),
    "IGNITION": _card_entry(1.0, "utility", upgrade_priority=0.5, max_copies=0),  # Multiplayer-only

    # === Evoke & Orb Payoffs ===
    "FISSION": _card_entry(8.7, "evoke", upgrade_priority=9.0, max_copies=1),
    "MULTI_CAST": _card_entry(7.3, "evoke", upgrade_priority=8.0, max_copies=1),
    "QUADCAST": _card_entry(8.8, "evoke", upgrade_priority=8.2, max_copies=1),
    "BARRAGE": _card_entry(7.4, "attack", upgrade_priority=6.5, max_copies=2),
    "CHAOS": _card_entry(6.6, "utility", orb_channel=None, orb_count=1, upgrade_priority=8.0, max_copies=1),

    # === Draw, Manipulation & Utility ===
    "SEEK": _card_entry(9.6, "draw", upgrade_priority=9.5, max_copies=2),
    "SELF_REPAIR": _card_entry(9.3, "utility", is_scaling=True, upgrade_priority=8.8, max_copies=2),
    "SKIM": _card_entry(8.4, "draw", upgrade_priority=7.8, max_copies=2),
    "HOLOGRAM": _card_entry(8.8, "block", upgrade_priority=9.2, max_copies=2),
    "COMPILE_DRIVER": _card_entry(6.8, "draw", upgrade_priority=6.0, max_copies=2),
    "REBOOT": _card_entry(7.9, "draw", upgrade_priority=7.0, max_copies=1),
    "MACHINE_LEARNING": _card_entry(4.8, "draw", is_scaling=True, upgrade_priority=4.5, max_copies=1),
    "OVERCLOCK": _card_entry(7.1, "draw", upgrade_priority=6.5, max_copies=2),
    "WHITE_NOISE": _card_entry(7.7, "utility", upgrade_priority=8.0, max_copies=2),
    "AMPLIFY": _card_entry(4.2, "utility", upgrade_priority=4.0, max_copies=1),
    "CREATIVE_AI": _card_entry(4.6, "scaling", is_scaling=True, upgrade_priority=4.5, max_copies=1),
    "HELLO_WORLD": _card_entry(3.2, "utility", is_scaling=True, upgrade_priority=2.5, max_copies=1),
    "IMITATION_LEARNING": _card_entry(1.0, "utility", upgrade_priority=0.5, max_copies=0),  # Multiplayer-only

    # === Block & Survival ===
    "BUFFER": _card_entry(9.8, "block", is_scaling=True, upgrade_priority=9.5, max_copies=2),
    "REINFORCED_BODY": _card_entry(8.6, "block", upgrade_priority=7.5, max_copies=2),
    "EQUILIBRIUM": _card_entry(8.4, "block", upgrade_priority=6.8, max_copies=2),
    "GENETIC_ALGORITHM": _card_entry(8.5, "block", is_scaling=True, upgrade_priority=7.5, max_copies=2),
    "AUTO_SHIELDS": _card_entry(7.8, "block", upgrade_priority=6.5, max_copies=2),
    "BOOT_SEQUENCE": _card_entry(6.6, "block", upgrade_priority=5.5, max_copies=2),
    "LEAP": _card_entry(5.0, "block", upgrade_priority=5.0, max_copies=2),
    "BOOST_AWAY": _card_entry(5.6, "block", upgrade_priority=4.5, max_copies=2),
    "FIGHT_THROUGH": _card_entry(6.4, "block", upgrade_priority=4.8, max_copies=1),
    "COMPACT": _card_entry(6.8, "status_synergy", upgrade_priority=6.5, max_copies=1),
    "STACK": _card_entry(5.2, "block", upgrade_priority=5.0, max_copies=1),

    # === Attacks, 0-Cost & Status Synergy ===
    "CORE_SURGE": _card_entry(8.6, "attack", upgrade_priority=7.2, max_copies=2),
    "SUNDER": _card_entry(8.6, "attack", upgrade_priority=8.0, max_copies=2),
    "FTL": _card_entry(7.7, "attack", upgrade_priority=5.5, max_copies=2),
    "GO_FOR_THE_EYES": _card_entry(8.8, "attack", upgrade_priority=7.5, max_copies=2),
    "BEAM_CELL": _card_entry(6.8, "attack", upgrade_priority=5.5, max_copies=2),
    "SYNTHESIS": _card_entry(8.1, "attack", upgrade_priority=7.0, max_copies=2),
    "ADAPTIVE_STRIKE": _card_entry(7.4, "attack", upgrade_priority=6.2, max_copies=2),
    "MOMENTUM_STRIKE": _card_entry(5.4, "attack", upgrade_priority=6.0, max_copies=2),
    "HELIX_DRILL": _card_entry(7.0, "attack", upgrade_priority=6.0, max_copies=1),
    "UPROAR": _card_entry(5.8, "attack", upgrade_priority=5.5, max_copies=1),
    "RIP_AND_TEAR": _card_entry(6.4, "attack", upgrade_priority=5.5, max_copies=1),
    "ROCKET_PUNCH": _card_entry(6.5, "status_synergy", upgrade_priority=5.5, max_copies=1),
    "GUNK_UP": _card_entry(4.5, "status_synergy", upgrade_priority=5.5, max_copies=2),
    "REBOUND": _card_entry(6.2, "attack", upgrade_priority=5.0, max_copies=1),
    "CLAW": _card_entry(3.5, "attack", is_scaling=True, upgrade_priority=3.0, max_copies=1),
    "ALL_FOR_ONE": _card_entry(6.5, "attack", upgrade_priority=6.0, max_copies=1),
    "FERAL": _card_entry(6.2, "scaling", is_scaling=True, upgrade_priority=6.5, max_copies=1),
    "ONE_FOR_ALL": _card_entry(5.6, "scaling", is_scaling=True, upgrade_priority=5.5, max_copies=1),
    "SCRAPE": _card_entry(3.6, "attack", upgrade_priority=3.0, max_copies=1),
    "BULK_UP": _card_entry(3.2, "scaling", is_scaling=True, upgrade_priority=3.5, max_copies=1),  # Loses orb slots!
    "SMOKESTACK": _card_entry(6.0, "status_synergy", is_aoe=True, is_scaling=True, upgrade_priority=5.5, max_copies=1),
    "FLAK_CANNON": _card_entry(5.8, "status_synergy", upgrade_priority=5.0, max_copies=1),
    "ITERATION": _card_entry(6.2, "status_synergy", is_scaling=True, upgrade_priority=5.5, max_copies=1),
    "TRASH_TO_TREASURE": _card_entry(7.0, "status_synergy", is_scaling=True, upgrade_priority=6.2, max_copies=1),

    # === Notable Colorless / Ancient Cards ===
    "APOTHEOSIS": _card_entry(9.8, "scaling", is_scaling=True, upgrade_priority=9.5, max_copies=1),
    "MASTER_OF_STRATEGY": _card_entry(9.0, "draw", upgrade_priority=7.0, max_copies=2),
    "PANACEA": _card_entry(8.4, "utility", upgrade_priority=7.0, max_copies=2),  # Blocks Biased Cognition focus loss!
    "THINKING_AHEAD": _card_entry(7.6, "draw", upgrade_priority=7.0, max_copies=1),
    "SECRET_TECHNIQUE": _card_entry(7.8, "draw", upgrade_priority=7.5, max_copies=1),
    "SECRET_WEAPON": _card_entry(7.2, "draw", upgrade_priority=7.0, max_copies=1),
    "DARK_SHACKLES": _card_entry(8.2, "block", upgrade_priority=6.5, max_copies=2),
    "FINESSE": _card_entry(8.0, "draw", upgrade_priority=5.0, max_copies=2),
    "FLASH_OF_STEEL": _card_entry(7.5, "draw", upgrade_priority=5.0, max_copies=2),
    "DISCOVERY": _card_entry(7.5, "utility", upgrade_priority=7.0, max_copies=1),
    "HAND_OF_GREED": _card_entry(6.2, "attack", upgrade_priority=6.0, max_copies=1),  # Gold less useful in Blitz
    "BLIND": _card_entry(6.8, "utility", upgrade_priority=6.5, max_copies=1),
    "TRIP": _card_entry(6.8, "utility", upgrade_priority=6.5, max_copies=1),
    "APPARITION": _card_entry(8.5, "block", upgrade_priority=8.5, max_copies=3),
    "LUMINESCE": _card_entry(7.5, "energy", upgrade_priority=5.0, max_copies=2),
    "FUEL": _card_entry(6.5, "energy", upgrade_priority=4.0, max_copies=2),
    "NEOWS_FURY": _card_entry(7.2, "attack", upgrade_priority=6.0, max_copies=1),
    "BRIGHTEST_FLAME": _card_entry(8.0, "energy", upgrade_priority=7.0, max_copies=1),
    "THE_MAGICIAN": _card_entry(8.6, "orb_slot", is_scaling=True, upgrade_priority=7.5, max_copies=1),

    # === Statuses & Curses ===
    "WOUND": _card_entry(0.0, "status", upgrade_priority=0.0, max_copies=0),
    "DAZED": _card_entry(0.0, "status", upgrade_priority=0.0, max_copies=0),
    "BURN": _card_entry(0.0, "status", upgrade_priority=0.0, max_copies=0),
    "SLIMED": _card_entry(0.0, "status", upgrade_priority=0.0, max_copies=0),
    "VOID": _card_entry(0.0, "status", upgrade_priority=0.0, max_copies=0),
    "SOOT": _card_entry(0.0, "status", upgrade_priority=0.0, max_copies=0),
    "INJURY": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "CURSE_OF_THE_BELL": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "CLUMSY": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "REGRET": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "SHAME": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "DOUBT": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "DECAY": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "NORMALITY": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "GREED": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "GUILTY": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "ENTHRALLED": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "FOLLY": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "ASCENDERS_BANE": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "NECRONOMICURSE": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "WRITHE": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "BAD_LUCK": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "DEBT": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "POOR_SLEEP": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "WITHER": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "INFECTION": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "TOXIC": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
    "FRANTIC_ESCAPE": _card_entry(0.0, "curse", upgrade_priority=0.0, max_copies=0),
}

def _load_evolved_card_tiers() -> dict[str, float]:
    path_override = os.environ.get("STS2_EVOLVED_TIERS_PATH", "").strip()
    raw_flag = os.environ.get("STS2_EVOLVED_TIERS")
    flag = (raw_flag if raw_flag is not None else "0").strip()
    if path_override and (raw_flag is None or flag.lower() not in ("0", "false", "no", "off")):
        path = path_override
    elif not flag or flag.lower() in ("0", "false", "no", "off"):
        return {}
    elif flag.lower() in ("1", "true", "yes", "on"):
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(repo_root, "results", "evolved_card_tiers.json")
    else:
        path = flag
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        raw_deltas = None
        if isinstance(payload, dict):
            if isinstance(payload.get("card_deltas"), dict):
                raw_deltas = payload["card_deltas"]
            elif isinstance(payload.get("deltas"), dict):
                raw_deltas = payload["deltas"]
            else:
                raw_deltas = payload
        if isinstance(raw_deltas, dict):
            out: dict[str, float] = {}
            for k, v in raw_deltas.items():
                if isinstance(v, (int, float)):
                    cid = _normalize_card_id(str(k))
                    if cid:
                        out[cid] = max(-3.0, min(3.0, float(v)))
            return out
    except Exception:
        pass
    return {}

def _phase5_macro_enabled() -> bool:
    return os.environ.get("STS2_PHASE5_MACRO", "1").strip().lower() not in ("0", "false", "no", "off")


_PHASE5_PROTECTED_WINNERS: frozenset[str] = frozenset({
    "ECHO_FORM",
    "DEFRAGMENT",
    "THUNDER",
    "FLAK_CANNON",
    "CREATIVE_AI",
    "TEMPEST",
    "DOUBLE_ENERGY",
    "GO_FOR_THE_EYES",
    "COOLANT",
    "CAPACITOR",
    "HOLOGRAM",
    "MULTI_CAST",
    "BOOT_SEQUENCE",
})

_PHASE5_WINNER_NUDGES: dict[str, float] = {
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

_PHASE5_TRAP_CAP_IDS: frozenset[str] = frozenset({
    "REBOOT",
    "SKIM",
    "BULK_UP",
    "CONSUMING_SHADOW",
    "FTL",
    "HOTFIX",
    "COMPILE_DRIVER",
    "ADAPTIVE_STRIKE",
})

_PHASE5_TRAP_NUDGES: dict[str, float] = {
    "REBOOT": -1.8,
    "SKIM": -1.6,
    "BULK_UP": -1.8,
    "CONSUMING_SHADOW": -1.5,
    "FTL": -1.4,
    "HOTFIX": -1.3,
    "COMPILE_DRIVER": -1.6,
    "ADAPTIVE_STRIKE": -1.8,
}


_PROTECTED_CORE_SCALING_TIERS: frozenset[str] = frozenset({
    "DEFRAGMENT",
    "ECHO_FORM",
    "BIASED_COGNITION",
    "COOLANT",
    "LOOP",
    "CAPACITOR",
})

_PROTECTED_COMBO_TIERS: frozenset[str] = frozenset({
    "HOLOGRAM",
    "SKIM",
    "TURBO",
    "THUNDER",
    "FLAK_CANNON",
    "COMPACT",
    "SIGNAL_BOOST",
    "VOLTAIC",
    "SUNDER",
    "CREATIVE_AI",
    "BOOST_AWAY",
    "MULTI_CAST",
    "REBOOT",
    "GENETIC_ALGORITHM",
    "BARRAGE",
})

_REAL_R2_TRAP_CAP_IDS: frozenset[str] = frozenset({
    "SPINNER",
    "REFRACT",
    "QUADCAST",
    "GLASSWORK",
    "FIGHT_THROUGH",
    "WHITE_NOISE",
})

_REAL_R2_TRAP_NUDGES: dict[str, float] = {
    "SHATTER": -1.4,
    "QUADCAST": -1.0,
    "SPINNER": -0.9,
    "FIGHT_THROUGH": -0.9,
    "WHITE_NOISE": -0.9,
    "REFRACT": -0.7,
}

_REAL_R2_SOFT_TRAP_CAP_IDS: frozenset[str] = frozenset({
    "SHATTER",
    "QUADCAST",
    "FIGHT_THROUGH",
    "WHITE_NOISE",
})

_REAL_R2_SOFT_TRAP_NUDGES: dict[str, float] = {
    "SHATTER": -1.4,
    "QUADCAST": -0.8,
    "FIGHT_THROUGH": -0.8,
    "WHITE_NOISE": -0.8,
}


def _apply_evolved_card_tiers() -> int:
    deltas = _load_evolved_card_tiers()
    real_r2_raw = os.environ.get("STS2_REAL_R2_TIERS", "1").strip().lower()
    real_r2_soft = real_r2_raw == "soft"
    real_r2_tiers = real_r2_raw in ("1", "true", "yes", "on")
    p5_macro = _phase5_macro_enabled()
    if not deltas and not real_r2_tiers and not real_r2_soft and not p5_macro:
        return 0
    scale = _env_float("STS2_EVOLVED_TIERS_SCALE", 1.0)
    protect_combo = real_r2_tiers or real_r2_soft or (
        os.environ.get("STS2_PROTECT_COMBO_TIERS", "0").strip().lower() in ("1", "true", "yes", "on")
    )
    protected = _PROTECTED_CORE_SCALING_TIERS | _PROTECTED_COMBO_TIERS if protect_combo else _PROTECTED_CORE_SCALING_TIERS
    if p5_macro:
        protected = (protected | _PHASE5_PROTECTED_WINNERS) - _PHASE5_TRAP_CAP_IDS
    trap_cap_ids = _REAL_R2_SOFT_TRAP_CAP_IDS if real_r2_soft else (_REAL_R2_TRAP_CAP_IDS if real_r2_tiers else frozenset())
    trap_nudges = dict(_REAL_R2_SOFT_TRAP_NUDGES if real_r2_soft else (_REAL_R2_TRAP_NUDGES if real_r2_tiers else {}))
    if p5_macro:
        for cid, nudge in _PHASE5_TRAP_NUDGES.items():
            trap_nudges[cid] = min(trap_nudges.get(cid, 0.0), nudge)
        for cid, nudge in _PHASE5_WINNER_NUDGES.items():
            trap_nudges[cid] = trap_nudges.get(cid, 0.0) + nudge
    applied = 0
    for cid, delta in deltas.items():
        entry = CARD_INFO.get(cid)
        if entry is None:
            continue
        if entry.get("role") in ("starter", "status", "curse"):
            continue
        base_tier = float(entry.get("tier", 0.0))
        if base_tier <= 0.0:
            continue
        eff_delta = max(0.0, delta) if cid in protected else delta
        if p5_macro and cid in _PHASE5_TRAP_CAP_IDS and eff_delta > 0.0:
            eff_delta = 0.0
        elif cid in trap_cap_ids and eff_delta > 0.4:
            eff_delta = 0.4
        entry["tier"] = round(max(0.5, min(12.0, base_tier + scale * eff_delta)), 4)
        applied += 1
    if trap_nudges:
        for cid, nudge in trap_nudges.items():
            entry = CARD_INFO.get(cid)
            if entry is None:
                continue
            base_tier = float(entry.get("tier", 0.0))
            if base_tier <= 0.0:
                continue
            entry["tier"] = round(max(0.5, min(12.0, base_tier + nudge)), 4)
            applied += 1
    return applied


_EVOLVED_TIERS_APPLIED = _apply_evolved_card_tiers()

# Build lowercase-name lookup index for fast name fallback
_NAME_TO_ID: dict[str, str] = {
    cid.replace("_", " ").lower(): cid for cid in CARD_INFO
}
_NAME_TO_ID.update({
    "strike": "STRIKE_DEFECT",
    "defend": "DEFEND_DEFECT",
    "all for one": "ALL_FOR_ONE",
    "go for the eyes": "GO_FOR_THE_EYES",
    "multi-cast": "MULTI_CAST",
    "rip and tear": "RIP_AND_TEAR",
    "trash to treasure": "TRASH_TO_TREASURE",
    "one for all": "ONE_FOR_ALL",
    "creative ai": "CREATIVE_AI",
    "turbo": "TURBO",
    "ftl": "FTL",
    "neow's fury": "NEOWS_FURY",
    "auto-shields": "AUTO_SHIELDS",
    "ascender's bane": "ASCENDERS_BANE",
})


def _infer_card_info(card: dict[str, Any]) -> dict[str, Any]:
    """Infer card metadata for any card not explicitly listed in CARD_INFO."""
    ctype = str(card.get("type") or "").lower()
    rarity = str(card.get("rarity") or "").lower()
    desc = _clean_text(card.get("description")).lower()
    stats = card.get("stats") or {}
    keywords = [str(k).lower() for k in (card.get("keywords") or [])]
    cost = card.get("cost")
    if not isinstance(cost, (int, float)):
        cost = 1

    if ctype in ("curse", "status") or "unplayable" in keywords:
        return _card_entry(
            0.0,
            "curse" if ctype == "curse" else "status",
            upgrade_priority=0.0,
            max_copies=0,
        )

    # Orb channeling detection
    orb_channel: str | None = None
    orb_count = 0
    if "channel" in desc:
        for orb_name in ("Frost", "Lightning", "Dark", "Plasma", "Glass"):
            if orb_name.lower() in desc:
                orb_channel = orb_name
                orb_count = int(stats.get("repeat", 1) or 1)
                break

    is_aoe = (
        "all enemies" in desc
        or "all enemy" in desc
        or orb_channel == "Glass"
    )
    is_scaling = (
        ctype == "power"
        or "focus" in desc
        or "orb slot" in desc
        or "permanently" in desc
        or "at the start of your turn" in desc
        or "at the end of your turn" in desc
        or "whenever" in desc
    )

    # Role classification
    if "focus" in desc:
        role = "focus"
    elif orb_channel == "Frost":
        role = "frost"
    elif orb_channel == "Lightning":
        role = "lightning"
    elif orb_channel == "Dark":
        role = "dark"
    elif orb_channel == "Plasma":
        role = "plasma"
    elif orb_channel == "Glass":
        role = "glass"
    elif "orb slot" in desc:
        role = "orb_slot"
    elif "evoke" in desc:
        role = "evoke"
    elif is_aoe:
        role = "aoe"
    elif "draw" in desc and ctype != "attack":
        role = "draw"
    elif "gain" in desc and "energy" in desc:
        role = "energy"
    elif is_scaling:
        role = "scaling"
    elif ctype == "attack":
        role = "attack"
    elif "block" in desc or stats.get("block", 0):
        role = "block"
    else:
        role = "utility"

    # Base tier by rarity
    rarity_base = {
        "rare": 7.0,
        "uncommon": 6.0,
        "common": 5.2,
        "ancient": 7.4,
        "event": 6.2,
        "basic": 2.0,
        "starter": 2.0,
    }.get(rarity, 5.5)

    tier = rarity_base
    if orb_channel == "Frost":
        tier += 1.4
    elif orb_channel in ("Plasma", "Glass", "Lightning", "Dark"):
        tier += 0.9
    if "focus" in desc:
        tier += 1.5
    if is_aoe:
        tier += 0.5
    if is_scaling:
        tier += 0.6
    if "draw" in desc:
        tier += 0.5
    if "weak" in desc or "vulnerable" in desc:
        tier += 0.4
    if cost == 0:
        tier += 0.5
    elif cost >= 3 and not is_scaling:
        tier -= 0.7
    if "another player" in desc:
        tier = 1.0  # Multiplayer-only card useless in solo

    tier = max(0.5, min(9.5, round(tier, 2)))
    upgrade_priority = max(1.0, min(9.0, round(tier - 0.5 + (1.0 if is_scaling else 0.0), 2)))
    max_copies = 1 if (rarity == "rare" or ctype == "power") else 2

    return _card_entry(
        tier=tier,
        role=role,
        orb_channel=orb_channel,
        orb_count=orb_count,
        is_aoe=is_aoe,
        is_scaling=is_scaling,
        upgrade_priority=upgrade_priority,
        max_copies=max_copies,
    )


def get_card_info(card: dict[str, Any]) -> dict[str, Any]:
    """Return card knowledge dict for a card dict from Sts2Headless.

    Returns a dict with keys:
        tier (float 0..10), role (str), orb_channel (str|None), orb_count (int),
        is_aoe (bool), is_scaling (bool), upgrade_priority (float 0..10), max_copies (int)
    """
    if not isinstance(card, dict):
        return _card_entry(5.0, "utility")

    cid = _normalize_card_id(card.get("id"))
    if cid and cid in CARD_INFO:
        return dict(CARD_INFO[cid])

    cname = _normalize_card_name(card.get("name"))
    if cname:
        mapped_id = _NAME_TO_ID.get(cname)
        if mapped_id and mapped_id in CARD_INFO:
            return dict(CARD_INFO[mapped_id])

    return _infer_card_info(card)


# ---------------------------------------------------------------------------
# Blitz Merchant Shop Entry Scoring (all 20 BlitzMerchantEntryType values)
# ---------------------------------------------------------------------------

_ENCHANTMENT_BONUSES: dict[str, float] = {
    "SPIRAL": 3.8,           # Replay 1 (always plays twice!)
    "TEZCATARAS_EMBER": 3.2, # Costs 0, +X damage, Eternal
    "GLAM": 3.2,             # Replay once per combat
    "IMBUED": 3.2,           # Auto-played start of combat
    "SOWN": 2.9,             # Gain energy first time played
    "ROYALLY_APPROVED": 2.7, # Innate + Retain
    "SWIFT": 2.7,            # Draw cards first time played
    "INSTINCT": 1.6,         # Double attack damage
    "NIMBLE": 1.4,           # Extra Block
    "ADROIT": 1.3,           # Gain Block
    "SHARP": 1.2,            # Extra damage (great on multi-hits)
    "STEADY": 1.1,           # Retain
    "INKY": 1.1,             # Apply Weak
    "SLUMBERING_ESSENCE": 1.0,
    "PERFECT_FIT": 0.9,
    "VIGOROUS": 0.9,
    "MOMENTUM": 0.8,
    "SOULS_POWER": 0.6,      # Loses Exhaust
    "GOOPY": 0.5,
    "CLONE": 0.3,
    "CORRUPTED": -1.5,       # Costs 2 HP per play
    "SLITHER": -2.0,         # Randomizes cost 0-3 (bad on 0-1E, ok on 2-3E)
}


def _normalize_enchantment_name(raw_name: Any) -> str:
    if not raw_name:
        return ""
    s = str(raw_name).strip().upper()
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    s = s.replace("'", "")
    return re.sub(r"[^A-Z0-9]+", "_", s).strip("_")

_BLITZ_ENTRY_BASE: dict[str, float] = {
    # Non-cursed entries
    "Relic": 10.4,
    "CardUpgrade": 9.5,
    "CardRemoval": 9.5,
    "RareCardReward": 9.1,
    "UpgradedRareCard": 8.6,
    "UpgradedCardReward": 8.4,
    "RandomUpgrades": 8.4,
    "Potions": 6.8,
    "EnchantedCardReward": 7.4,
    "CardEnchant": 7.2,
    "CardRewards": 8.8,
    "CardTransform": 6.8,
    "ColorlessCardReward": 6.2,
    "CardPacks": 5.8,
    "PrismaticCardReward": 5.0,
    # Cursed entries (base value BEFORE curse penalty)
    "TwoRelics": 12.8,
    "TwoMoreChoices": 12.4,
    "UpgradedRareCardReward": 9.4,
    "Glam": 9.4,
    "CardRewardOfEachRarity": 8.4,
    "FullHealAndMaxHp": 6.8,
}


_UNREMOVABLE_CURSES: frozenset[str] = frozenset({
    "ASCENDERS_BANE",
    "CURSE_OF_THE_BELL",
    "NECRONOMICURSE",
})


def _is_unremovable_curse(card: dict[str, Any]) -> bool:
    cid = _normalize_card_id(card.get("id"))
    if cid in _UNREMOVABLE_CURSES:
        return True
    cname = _normalize_card_name(card.get("name"))
    if cname:
        mapped_id = _NAME_TO_ID.get(cname)
        if mapped_id in _UNREMOVABLE_CURSES:
            return True
        norm_name = re.sub(r"[^a-z0-9]+", "_", cname.replace("'", "")).strip("_").upper()
        if norm_name in _UNREMOVABLE_CURSES:
            return True
    keywords = [str(k).lower() for k in (card.get("keywords") or [])]
    return "eternal" in keywords


def _canonical_boss_key(context: dict[str, Any] | None) -> str:
    """Return canonical lowercase boss key from context['boss'] (id or name)."""
    if not isinstance(context, dict):
        return ""
    boss = context.get("boss")
    if isinstance(boss, dict):
        raw = f"{boss.get('id') or ''} {boss.get('name') or ''}".lower()
    elif isinstance(boss, str):
        raw = boss.lower()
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


def evaluate_blitz_entry(
    entry: dict[str, Any],
    player: dict[str, Any],
    context: dict[str, Any],
) -> float:
    """Score a Blitz shop entry (higher is better; unavailable entries return -1e9)."""
    if not entry.get("available", entry.get("is_stocked", True)):
        return -1e9

    etype = str(entry.get("type") or "")
    is_cursed = bool(entry.get("is_cursed", False))

    hp = float(player.get("hp", 75) or 75)
    max_hp = max(1.0, float(player.get("max_hp", 75) or 75))
    hp_ratio = hp / max_hp

    deck = player.get("deck") or []
    deck_size = int(player.get("deck_size") or len(deck) or 10)
    act = int(context.get("act", 1) or 1)
    boss_key = _canonical_boss_key(context)

    potions = player.get("potions") or []
    num_potions = _count_real_potions(potions)
    max_potions = int(player.get("max_potions") or player.get("potion_slots") or 3)
    empty_potion_slots = max(0, max_potions - num_potions)

    # Analyze deck & relic composition
    starter_count = 0
    strike_count = 0
    defend_count = 0
    removable_curse_count = 0
    extra_curse_count = 0
    high_prio_unupgraded = 0
    core_scaling_count = 0
    true_focus_count = 0
    prime_scaling_count = 0
    orb_slot_count = 0
    scaling_power_count = 0
    aoe_count = 0
    best_card_tier = 0.0
    prime_scaling_ids = {
        "DEFRAGMENT",
        "BIASED_COGNITION",
        "ECHO_FORM",
        "COOLANT",
    }
    true_focus_or_slot_ids = prime_scaling_ids | {
        "CAPACITOR",
        "LOOP",
    }
    _core_scale_ids = true_focus_or_slot_ids | {
        "BUFFER",
        "CONSUMING_SHADOW",
        "ELECTRODYNAMICS",
        "FUSION",
    }
    has_sozu = False
    for r in (player.get("relics") or []):
        if isinstance(r, dict):
            rtext = f"{r.get('name') or ''} {r.get('id') or ''}".lower().replace("_", " ")
            rid_norm = re.sub(r"[^a-z0-9]+", "_", str(r.get("id") or "").lower().replace("relic.", "").replace("'", "").replace("\u2019", "")).strip("_").upper()
            rname_norm = re.sub(r"[^a-z0-9]+", "_", str(r.get("name") or "").lower().replace("'", "").replace("\u2019", "")).strip("_").upper()
        else:
            rtext = str(r or "").lower().replace("_", " ")
            rid_norm = re.sub(r"[^a-z0-9]+", "_", str(r or "").lower().replace("relic.", "").replace("'", "").replace("\u2019", "")).strip("_").upper()
            rname_norm = rid_norm
        if rid_norm == "SOZU" or rname_norm == "SOZU":
            has_sozu = True
        if "data disk" in rtext:
            prime_scaling_count += 1
        if "data disk" in rtext or "inserter" in rtext or "runic capacitor" in rtext:
            true_focus_count += 1
        if "inserter" in rtext or "runic capacitor" in rtext:
            orb_slot_count += 1
    if etype == "Potions" and has_sozu:
        return -100.0
    glam_target_ids = {
        "GLACIER",
        "DEFRAGMENT",
        "ECHO_FORM",
        "COOLANT",
        "LOOP",
        "THUNDER",
        "FLAK_CANNON",
        "CAPACITOR",
        "CREATIVE_AI",
        "ICE_LANCE",
        "VOLTAIC",
        "SHATTER",
        "HAILSTORM",
    }
    glam_target_count = 0
    for c in deck:
        info = get_card_info(c)
        cid = _normalize_card_id(c.get("id"))
        if not cid:
            cid = _NAME_TO_ID.get(_normalize_card_name(c.get("name")), "")
        if info["tier"] > best_card_tier:
            best_card_tier = info["tier"]
        if info["role"] == "starter":
            starter_count += 1
            cname = _normalize_card_name(c.get("name"))
            if cid == "STRIKE_DEFECT" or "strike" in cname:
                strike_count += 1
            elif cid == "DEFEND_DEFECT" or "defend" in cname:
                defend_count += 1
        elif info["role"] == "curse":
            if not _is_unremovable_curse(c):
                removable_curse_count += 1
                extra_curse_count += 1
        if not c.get("upgraded") and info["upgrade_priority"] >= 7.0:
            high_prio_unupgraded += 1
        if cid in prime_scaling_ids:
            prime_scaling_count += 1
        if cid in true_focus_or_slot_ids:
            true_focus_count += 1
        if cid in {"CAPACITOR", "MODDED"} or info.get("role") == "orb_slot":
            orb_slot_count += 1
        if cid in _core_scale_ids or (str(c.get("type") or "").lower() == "power" and info.get("is_scaling")):
            scaling_power_count += 1
        if cid in _core_scale_ids or (info["role"] == "focus" and cid not in {"HOTFIX", "FOCUSED_STRIKE", "SYNCHRONIZE"}):
            core_scaling_count += 1
        if info.get("is_aoe"):
            aoe_count += 1
        if cid in glam_target_ids:
            glam_target_count += 1
    needs_scaling_shop_cards = true_focus_count == 0
    needs_prime_scaling = prime_scaling_count == 0
    score = _BLITZ_ENTRY_BASE.get(etype, 5.0)

    # --- Entry-specific situational adjustments ---
    heal_hp_thresh = min(0.88, _SHOP_FULL_HEAL_THRESH + 0.13) if act >= 3 else _SHOP_FULL_HEAL_THRESH
    if etype == "FullHealAndMaxHp":
        # Floor 4 Shop is ALWAYS immediately before Floor 5 Elite (Mecha Knight in Act 3).
        if hp_ratio < heal_hp_thresh and extra_curse_count == 0:
            if hp_ratio < 0.28:
                score += 12.0
            elif act >= 3 and hp_ratio < 0.45:
                score += 10.2
            else:
                score += 9.2
        elif hp_ratio < (0.50 if act >= 3 else 0.28) and extra_curse_count == 1:
            score += 10.0
        else:
            score -= 8.5  # Never add permanent curses unless low HP before Elite/Boss

    elif etype == "CardRemoval":
        score += _SHOP_REMOVAL_BONUS
        if removable_curse_count > 0:
            score += 4.6
        elif starter_count >= 6:
            score += 2.0
        elif starter_count >= 4:
            score += 1.4
        elif strike_count >= 2:
            score += 1.0
        else:
            score -= 1.2
        if deck_size <= 8:
            score -= 1.2
    elif etype == "CardTransform":
        if starter_count >= 5:
            score += 2.1
        elif starter_count >= 3:
            score += 0.9
        elif starter_count <= 2:
            score -= 1.4

    elif etype == "CardUpgrade":
        score += _SHOP_UPGRADE_BONUS
        if high_prio_unupgraded >= 2:
            score += 2.0
        elif high_prio_unupgraded == 1:
            score += 1.2
        else:
            score -= 1.6
        if act <= 2 and high_prio_unupgraded < 2 and (deck_size < 18 or prime_scaling_count < 1):
            score -= 1.0

    elif etype == "RandomUpgrades":
        unupgraded_good = sum(
            1 for c in deck
            if not c.get("upgraded")
            and (get_card_info(c)["tier"] >= 5.5 or get_card_info(c)["upgrade_priority"] >= 7.0)
        )
        if unupgraded_good >= 4:
            score += 1.5
        elif unupgraded_good >= 2:
            score += 0.7
        else:
            score -= 2.2
        if starter_count >= 8:
            score -= 0.5

    elif etype == "CardEnchant":
        ench = _normalize_enchantment_name(entry.get("enchantment"))
        ench_bonus = _ENCHANTMENT_BONUSES.get(ench, 0.5)
        if ench == "SLITHER":
            has_expensive = any(int(c.get("cost", 1) or 0) >= 2 for c in deck)
            ench_bonus = 0.4 if has_expensive else -2.5
        elif ench in ("SPIRAL", "GLAM", "IMBUED", "SOWN", "ROYALLY_APPROVED", "SWIFT", "TEZCATARAS_EMBER"):
            if best_card_tier >= 8.2:
                ench_bonus += 1.4
            elif best_card_tier >= 7.2:
                ench_bonus += 0.8
        elif act == 1:
            ench_bonus -= 0.8  # Mediocre enchantments in Act 1 lose to Relic/Upgrade/Removal/Rare
        score += ench_bonus
        score += _SHOP_ENCHANT_BONUS

    elif etype == "Glam":
        # Glam adds Replay once per combat; huge (+11-13pp) in Act 2-3 whenever we have >=2 high-impact targets
        score += _ENCHANTMENT_BONUSES["GLAM"]
        if act == 1:
            score -= 2.2
        elif glam_target_count >= 2:
            score += 1.8 if best_card_tier >= 9.0 else 1.2
            if extra_curse_count >= 2:
                score -= 1.8
        elif best_card_tier >= 8.4 and extra_curse_count == 0:
            score += 0.6
        else:
            score -= 2.0
    elif etype == "Potions":
        # Blitz Potions entry grants +1 potion slot AND 2 random potions (always gains a slot!)
        if act == 1:
            if num_potions == 0:
                score += 2.0
            elif num_potions == 1:
                score += 1.0
            else:
                score -= 0.6  # Already holding 2+ potions in Act 1
            if hp_ratio < 0.45 and num_potions <= 1:
                score += 1.6  # Low HP right before Floor 5 Act 1 Elite: potions are life-saving
        else:
            if num_potions == 0:
                score += 3.3
            elif num_potions == 1:
                score += 2.5
            elif num_potions == 2:
                score += 1.6  # Expanding 2 -> 3 slots + fresh boss potions is huge in Act 2/3!
            else:
                score += 0.3
            if act >= 3 and num_potions == 1:
                score += 1.8
            elif act >= 3 and num_potions <= 2:
                score += 0.6  # Extra potion slot + potions right before final boss is huge
        if _phase5_macro_enabled():
            if num_potions == 0:
                score += 1.2 if act == 1 else (1.6 if act == 2 else 1.8)
            elif num_potions == 1 and act == 2 and boss_key in ("kaiser_crab", "the_insatiable"):
                score += 1.0
            elif num_potions == 1 and act >= 3 and boss_key in ("aeonglass", "queen"):
                score += 1.1
        score += _SHOP_POTION_BONUS

    elif etype == "RareCardReward":
        score += _SHOP_RARE_BONUS
        # Choose 1 of 3 Defect Rares (~31% shot at Echo Form / Defragment, ~44% incl. Coolant)
        if needs_prime_scaling and act <= 3:
            score += 1.6 if act == 1 else 2.8
        elif prime_scaling_count == 1:
            score += 1.0
        if deck_size < 20:
            score += 1.0
        elif deck_size > 26:
            score -= 1.2
    elif etype == "UpgradedRareCardReward":
        # Cursed Upgraded Rare reward: Act 2+ scaling-starvation hunt (never eat an Act 1 permanent curse for a gamble)
        if needs_prime_scaling and extra_curse_count == 0 and act >= 2:
            score += 2.8
        elif needs_scaling_shop_cards and act >= 2:
            score += 1.0
        if deck_size < 20:
            score += 0.6
        elif deck_size > 26:
            score -= 1.6
    elif etype == "CardRewardOfEachRarity":
        # Cursed Common + Uncommon + Rare: Act 2+ scaling-starvation hunt (keep Act 1 uncursed & tight)
        if needs_prime_scaling and extra_curse_count == 0 and act >= 2:
            score += 3.0
        elif needs_scaling_shop_cards and act >= 2:
            score += 1.0
        if deck_size > 26:
            score -= 1.4

    elif etype in ("UpgradedRareCard", "UpgradedCardReward"):
        if etype == "UpgradedRareCard":
            score += _SHOP_RARE_BONUS
            if needs_prime_scaling and act <= 3:
                score += 0.6 if act == 1 else 2.0
            elif prime_scaling_count == 1:
                score += 0.4 if act == 1 else 0.8
        elif etype == "UpgradedCardReward":
            if needs_scaling_shop_cards and act <= 3:
                score += 0.6 if act == 1 else 1.5
            elif needs_prime_scaling and act <= 3:
                score += 0.3 if act == 1 else 0.8
        if deck_size < 20:
            score += 1.3
        elif deck_size > 26:
            score -= 1.4

    elif etype in ("CardRewards", "EnchantedCardReward"):
        if etype == "CardRewards" and act <= 3:
            if needs_scaling_shop_cards:
                score += 0.8 if act == 1 else 2.6  # 2 full rewards = 6 cards: Act 2+ Focus/scaling hunt
            elif needs_prime_scaling:
                score += 0.4 if act == 1 else 1.6
        if deck_size < 18:
            score += 0.8
        elif deck_size > 26:
            score -= 1.6
        if etype == "EnchantedCardReward":
            ench = _normalize_enchantment_name(entry.get("enchantment"))
            if ench:
                score += _ENCHANTMENT_BONUSES.get(ench, 0.5) * 0.8
    elif etype == "CardPacks":
        if deck_size < 16:
            score += 0.6
        elif deck_size >= 22:
            score -= 1.4
    elif etype == "TwoMoreChoices":
        if act <= 2:
            score += 0.8
        else:
            score += 0.2
        score += _SHOP_TWO_MORE_BONUS

    elif etype == "Relic":
        if act <= 2:
            score += 0.8
        score += _SHOP_RELIC_BONUS

    elif etype == "TwoRelics":
        score += _SHOP_TWO_RELICS_BONUS
        score += _SHOP_RELIC_BONUS * 1.5
        if true_focus_count == 0 or extra_curse_count >= 1:
            score -= 2.0
        if act == 1 and hp_ratio < 0.45:
            score -= 2.0  # Don't eat a permanent curse at low HP right before Act 1 Elite
        if act >= 3:
            score -= 1.5
    # --- Boss-aware Blitz shop adjustments ---
    if boss_key == "vantom":
        if etype == "CardUpgrade":
            score += 0.5
        elif etype == "Potions":
            score += 0.4
    elif boss_key == "ceremonial_beast":
        if etype == "Potions":
            score += 0.5
        elif etype in ("CardUpgrade", "RareCardReward", "UpgradedRareCard") and true_focus_count <= 1:
            score += 0.4
    elif boss_key in ("kin_priest", "kaiser_crab"):
        if aoe_count == 0 and etype in ("RareCardReward", "UpgradedCardReward", "CardRewards", "UpgradedRareCard"):
            score += 0.5
        elif etype == "Potions":
            score += 0.4
            if _phase5_macro_enabled() and boss_key == "kaiser_crab" and num_potions <= 1:
                score += 1.0 if num_potions == 0 else 0.7
    elif boss_key == "lagavulin_matriarch":
        if etype in ("CardUpgrade", "RareCardReward", "UpgradedRareCard") and true_focus_count <= 1:
            score += 0.5
        elif etype == "Potions":
            score += 0.4
    elif boss_key == "soul_fysh":
        if etype == "CardRemoval":
            score += 0.5
        elif etype == "Potions":
            score += 0.4
        elif etype in ("CardUpgrade", "RareCardReward", "UpgradedRareCard") and true_focus_count <= 1:
            score += 0.4
    elif boss_key == "waterfall_giant":
        if etype == "Potions":
            score += 0.6
            if _phase5_macro_enabled() and num_potions == 0:
                score += 0.8
        elif etype in ("CardUpgrade", "RareCardReward", "UpgradedRareCard"):
            score += 0.4
    elif boss_key == "the_insatiable":
        if etype == "CardRemoval":
            score += 0.6
        elif etype == "Potions":
            score += 0.5
            if _phase5_macro_enabled() and num_potions <= 1:
                score += 1.2 if num_potions == 0 else 0.8
    elif boss_key == "queen":
        if etype == "Potions" and _phase5_macro_enabled() and num_potions <= 1:
            score += 1.2 if num_potions == 0 else 0.9
    elif boss_key == "aeonglass":
        if etype == "CardUpgrade":
            score += 0.6
        elif etype == "CardRemoval":
            score += 0.5
        elif etype == "Glam":
            score += 0.5
        elif etype == "CardEnchant":
            ench = _normalize_enchantment_name(entry.get("enchantment"))
            if ench in ("SPIRAL", "GLAM", "IMBUED", "SOWN", "ROYALLY_APPROVED", "SWIFT"):
                score += 0.5
        elif etype in ("CardPacks", "CardRewards") and deck_size >= 18 and true_focus_count >= 1:
            score -= 0.5
        elif etype == "Potions" and (
            os.environ.get("STS2_PHASE4_MACRO", "1").strip().lower() not in ("0", "false", "no", "off")
            or _phase5_macro_enabled()
        ):
            score += 0.9
            if _phase5_macro_enabled() and num_potions <= 1:
                score += 1.0 if num_potions == 0 else 0.7
    elif boss_key == "test_subject":
        if etype in ("RareCardReward", "UpgradedRareCard"):
            score += 0.5
        elif etype in ("Relic", "TwoRelics"):
            score += 0.4
        elif etype == "Potions":
            score += 0.5

    # --- Curse penalty ---
    if is_cursed:
        if etype == "FullHealAndMaxHp" and hp_ratio < heal_hp_thresh and extra_curse_count == 0:
            curse_penalty = 1.8
        elif etype == "FullHealAndMaxHp" and act >= 3 and hp_ratio < 0.38 and extra_curse_count == 1:
            curse_penalty = 2.4
        elif etype == "TwoRelics" and true_focus_count >= 1 and extra_curse_count == 0 and (act >= 2 or hp_ratio >= 0.45):
            # Two relics is top-tier in Blitz once we already have Focus/Orb-Slot scaling and no curse
            curse_penalty = 2.0
            if deck_size <= 15:
                curse_penalty += 0.6
        elif etype == "TwoMoreChoices" and extra_curse_count == 0 and hp_ratio >= 0.48:
            # Extra Blitz choices (contextual marginal quality checked in macro.py)
            curse_penalty = 2.2
            if deck_size <= 15:
                curse_penalty += 0.6
        elif etype == "Glam" and act >= 2 and glam_target_count >= 2 and extra_curse_count <= 1 and hp_ratio >= 0.42:
            curse_penalty = 2.0 if extra_curse_count == 0 else 2.8
        elif etype == "UpgradedRareCardReward" and act >= 2 and needs_prime_scaling and extra_curse_count == 0:
            curse_penalty = 2.6
        elif etype == "CardRewardOfEachRarity" and act >= 2 and needs_prime_scaling and extra_curse_count == 0:
            curse_penalty = 2.8
        else:
            # Heavily penalize cursed entries when already cursed, thin deck, or low-value Act 1 curse traps
            curse_penalty = 4.6 + 2.6 * extra_curse_count
            if deck_size <= 16:
                curse_penalty += 2.0
            if act >= 3:
                curse_penalty += 0.8
        if boss_key == "the_insatiable" and etype != "FullHealAndMaxHp":
            curse_penalty += 0.5
        score -= curse_penalty * _CURSE_PEN_MULT
    return round(score, 3)


# ---------------------------------------------------------------------------
# Ancient & Event Option Scoring
# ---------------------------------------------------------------------------

# Base scores for Neow and Act 2/3 Ancient relics tailored for Defect Blitz A5.
# Note: In Blitz mode, Gold has almost no value (shops use Blitz choices).
ANCIENT_RELIC_SCORES: dict[str, float] = {
    # === Blitz Neow ===
    "BLITZ": 100.0,

    # === Tier S (Game-winning on Defect) ===
    "SAI": 10.2,                # Block at start of every turn (66.4% WR carry)
    "CROSSBOW": 9.8,            # Free Attack every turn (60.2% WR carry)
    "PANDORAS_BOX": 9.8,        # Transform all Strikes & Defends (49.3% WR carry)
    "ECTOPLASM": 9.6,           # +1 Energy, no Gold — FREE in Blitz!
    "JEWELED_MASK": 9.0,        # Free Power from draw pile every combat!
    "BLESSED_ANTLER": 9.0,      # +1 Energy (3 Dazed manageable)
    "ASTROLABE": 9.0,           # Transform + Upgrade 3 cards
    "PAELS_FLESH": 9.0,         # +1 Energy turn 3+
    "RADIANT_PEARL": 9.0,       # Luminesce (+energy) every combat
    "PAELS_LEGION": 8.8,        # Doubles Block from a card
    "DIAMOND_DIADEM": 8.8,      # Start with Block + keep Block turn 2
    "VERY_HOT_COCOA": 8.8,      # Extra Energy turn 1 (setup powers immediately)
    "PAELS_BLOOD": 8.7,         # +1 card draw every turn
    "TOUCH_OF_OROBAS": 8.7,     # Upgrades starter relic (Cracked Core)
    "PHILOSOPHERS_STONE": 6.8,  # +1 Energy (enemies +1 Str; brutal vs multi-hit bosses/elites)
    "WAR_HAMMER": 8.5,          # Kill Elite -> upgrade random cards
    "PUMPKIN_CANDLE": 8.4,      # +1 Energy for several combats (great in Blitz!)
    "EMPTY_CAGE": 8.3,          # Remove 2 cards
    "ELECTRIC_SHRYMP": 8.2,     # Enchant a Skill with Imbued (auto-play!)
    "SAND_CASTLE": 8.2,         # Upgrade random cards
    "YUMMY_COOKIE": 8.2,        # Upgrade cards
    "DELICATE_FROND": 8.1,      # Fill empty potion slots every combat!
    "ALCHEMICAL_COFFER": 8.0,   # Potion slots + random potions
    "PAELS_TEARS": 7.8,         # Unspent energy -> +Energy next turn
    "BLACK_STAR": 7.8,          # Elites drop extra relic
    "BEAUTIFUL_BRACELET": 7.8,  # Enchant cards with Swift 2 (draw)
    "FUR_COAT": 7.7,            # 1 HP combats
    "STORYBOOK": 7.6,           # Adds Brightest Flame
    "DRIFTWOOD": 7.5,           # Reroll card rewards
    "BRILLIANT_SCARF": 7.3,     # 6th card each turn free
    "PAELS_CLAW": 7.2,          # Enchant Defends
    "PAELS_GROWTH": 7.2,        # Enchant a card
    "DUSTY_TOME": 7.2,          # Obtain an Ancient Card
    "TOY_BOX": 7.2,             # Wax relics (Blitz is short so they last!)
    "CALLING_BELL": 7.0,        # 3 Relics + 1 Curse
    "PAELS_WING": 6.6,          # Sacrifice card rewards -> relics
    "GLASS_EYE": 6.6,           # 2 common + 2 uncommon + 1 rare (bloats deck)
    "DISTINGUISHED_CAPE": 6.4,  # Apparitions + Curses (high variance)
    "SNECKO_EYE": 6.2,          # +2 draw, Confused (mixed on Defect)
    "LORDS_PARASOL": 6.0,       # Merchant items (uncertain in Blitz)
    "BIIIG_HUG": 5.8,           # Remove cards, adds Soot on shuffle
    "LOOMING_FRUIT": 5.5,       # Max HP
    "MEAT_CLEAVER": 5.5,        # Cook at Rest Sites
    "SERE_TALON": 5.2,          # Lose 9 Max HP, add Wishes
    "JEWELRY_BOX": 5.0,         # Adds Apotheosis
    "IRON_CLUB": 4.8,           # Draw 1 every N cards played
    "GOLDEN_COMPASS": 4.8,      # Replaces Act 2 map
    "RUNIC_PYRAMID": 4.5,       # Retain hand — risky with curses/statuses
    "NUTRITIOUS_SOUP": 4.5,     # Enchant all Strikes with Tezcatara's Ember
    "FIDDLE": 4.5,              # +draw start of turn, no mid-turn draw (hurts Skim/Coolheaded)
    "TRI_BOOMERANG": 4.0,       # Enchant Attacks with Instinct
    "TANXS_WHISTLE": 4.0,       # Adds Whistle
    "ARCHAIC_TOOTH": 3.5,       # Transform starter card into ancient version
    "CHOICES_PARADOX": 3.5,     # Choose 1 of 3 cards with Retain start of combat
    "SPIKED_GAUNTLETS": 3.5,    # +1 Energy, Powers cost +1 (BAD on Defect!)
    "PAELS_HORN": 3.0,          # Adds 2 Relax
    "PRESERVED_FOG": 3.0,       # Remove cards + Folly curse
    "THROWING_AXE": 3.0,        # First card each combat played twice
    "PAELS_TOOTH": 2.5,         # Removes cards, returns upgraded
    "MUSIC_BOX": 2.5,           # Copy first Attack each turn
    "VELVET_CHOKER": 2.5,       # +1 Energy, max 6 cards/turn
    "WHISPERING_EARRING": 2.5,  # Vakuu plays turn 1 for you (dangerous!)
    "PAELS_EYE": 2.0,           # Skip turn for extra turn
    "SOZU": 2.0,                # +1 Energy, no potions
    "SIGNET_RING": 2.0,         # Gold (nearly useless in Blitz)
    "SEAL_OF_GOLD": 2.0,        # Spend gold for energy (little gold in Blitz)
    "GLITTER": 1.5,             # Enchant all card rewards with Glam
    "CLAWS": 1.5,               # Transform into Maul
    "SEA_GLASS": 1.0,           # Optional cards from another character
    "PRISMATIC_GEM": 1.0,       # +1 Energy, prismatic rewards
    "TOASTY_MITTENS": 0.5,      # Exhaust 1/turn + Strength (trap on Defect)
    "BLOOD_SOAKED_ROSE": 0.5,   # +1 Energy, adds Enthralled curse (trap)

    # === Standard Neow Relics ===
    "LAVA_ROCK": 8.6,
    "BOOMING_CONCH": 8.4,
    "SMALL_CAPSULE": 8.2,
    "POMANDER": 8.0,
    "PRECISE_SCISSORS": 8.0,
    "PHIAL_HOLSTER": 7.9,
    "LOST_COFFER": 7.8,
    "ARCANE_SCROLL": 7.8,
    "FISHING_ROD": 7.7,
    "NUTRITIOUS_OYSTER": 7.6,
    "NEW_LEAF": 7.6,
    "NEOWS_TALISMAN": 7.5,
    "STONE_HUMIDIFIER": 7.4,
    "LEAD_PAPERWEIGHT": 7.2,
    "SCROLL_BOXES": 7.1,
    "SILVER_CRUCIBLE": 7.0,
    "NEOWS_TORMENT": 7.0,
    "WINGED_BOOTS": 6.8,
    "KALEIDOSCOPE": 6.5,
    "HEFTY_TABLET": 6.4,
    "LARGE_CAPSULE": 6.2,
    "PRECARIOUS_SHEARS": 6.0,
    "LEAFY_POULTICE": 5.8,
    "SILKEN_TRESS": 5.8,
    "NEOWS_BONES": 5.5,
    "DOWSING_ROD": 5.5,
    "NEOWS_SACRIFICE": 4.8,
    "GOLDEN_PEARL": 4.0,
    "CURSED_PEARL": 2.0,
    "MASSIVE_SCROLL": 1.0,      # Multiplayer cards
}


def score_event_option(
    event_name: str,
    option: dict[str, Any],
    player: dict[str, Any],
    context: dict[str, Any],
) -> float:
    """Score an event or Ancient option (higher is better; locked options return -1e9)."""
    if option.get("is_locked"):
        return -1e9

    opt_id = _extract_option_id(option)
    title = _clean_text(option.get("title")).lower()
    desc = _clean_text(option.get("description")).lower()
    vars_dict = option.get("vars") or {}

    hp = float(player.get("hp", 75) or 75)
    max_hp = max(1.0, float(player.get("max_hp", 75) or 75))
    hp_ratio = hp / max_hp
    act = int(context.get("act", 1) or 1)
    deck = player.get("deck") or []

    # 1. Exact Ancient / Neow relic match
    if opt_id in ANCIENT_RELIC_SCORES:
        score = ANCIENT_RELIC_SCORES[opt_id]

        # Context-sensitive adjustments for Defect
        power_count = sum(1 for c in deck if str(c.get("type", "")).lower() == "power")
        starter_count = sum(1 for c in deck if get_card_info(c)["role"] == "starter")
        high_cost_count = sum(
            1 for c in deck
            if isinstance(c.get("cost"), (int, float)) and c["cost"] >= 2
        )

        if opt_id == "JEWELED_MASK":
            score += min(2.0, 0.5 * power_count)
        elif opt_id == "SPIKED_GAUNTLETS":
            score -= min(3.0, 0.6 * power_count)
        elif opt_id in ("PANDORAS_BOX", "NUTRITIOUS_SOUP", "ASTROLABE"):
            score += min(1.8, 0.25 * starter_count)
        elif opt_id == "SNECKO_EYE":
            score += min(2.5, 0.5 * high_cost_count) - 1.0
        elif opt_id == "LOOMING_FRUIT" and hp_ratio < 0.6:
            score += 1.5
        elif opt_id == "SERE_TALON" and hp_ratio < 0.45:
            score -= 3.0
        elif opt_id == "BLACK_STAR" and act >= 3:
            score -= 2.5  # Fewer elites left in Act 3
        elif opt_id == "WAR_HAMMER" and act >= 3:
            score -= 2.0
        elif opt_id == "RUNIC_PYRAMID":
            extra_curses = sum(
                1 for c in deck
                if get_card_info(c)["role"] == "curse" and not _is_unremovable_curse(c)
            )
            status_creator_ids = {
                "OVERCLOCK", "TURBO", "FIGHT_THROUGH", "GUNK_UP",
                "SCAVENGE", "COMPACT", "SMOKESTACK", "FLAK_CANNON",
            }
            has_status_creator = any(
                (_normalize_card_id(c.get("id")) or _NAME_TO_ID.get(_normalize_card_name(c.get("name")), "")) in status_creator_ids
                for c in deck
            )
            if extra_curses >= 1 or has_status_creator:
                score -= 2.5
        elif opt_id == "VELVET_CHOKER":
            zero_or_draw = sum(
                1 for c in deck
                if (isinstance(c.get("cost"), (int, float)) and c["cost"] == 0)
                or get_card_info(c)["role"] == "draw"
                or (_normalize_card_id(c.get("id")) or _NAME_TO_ID.get(_normalize_card_name(c.get("name")), "")) in {
                    "COOLHEADED", "SKIM", "OVERCLOCK", "COMPILE_DRIVER", "FTL",
                    "GO_FOR_THE_EYES", "BEAM_CELL", "TURBO", "ZAP", "DUALCAST",
                }
            )
            if zero_or_draw >= 3:
                score -= 2.5
        elif opt_id == "SOZU":
            if _count_real_potions(player.get("potions") or []) < 2:
                score -= 3.0

        return round(score, 3)

    # 2. Generic event heuristic scoring from description, title, and vars
    score = 5.0

    # Continue / Proceed / Leave safely
    if opt_id in ("PROCEED", "CONTINUE", "LEAVE", "SKIP", "IGNORE"):
        return 4.5

    # Positive keywords
    if "relic" in desc:
        score += 3.5
    if "upgrade" in desc:
        score += 2.5
    if "remove" in desc and "card" in desc:
        score += 2.2
    if "transform" in desc:
        score += 1.8
    if "enchant" in desc:
        score += 2.0
    if "rare" in desc and "card" in desc:
        score += 2.0
    if "potion" in desc:
        score += 1.4
    if "max hp" in desc and ("gain" in desc or "raise" in desc or "increase" in desc):
        score += 2.0
    if "heal" in desc:
        if hp_ratio < 0.5:
            score += 4.5
        elif hp_ratio < 0.75:
            score += 2.5
        else:
            score += 0.5

    # Negative keywords & costs
    if "curse" in desc:
        score -= 3.5 * _CURSE_PEN_MULT
    if "lose" in desc and "max hp" in desc:
        loss = float(vars_dict.get("MaxHp", vars_dict.get("MaxHpLoss", 6)) or 6)
        score -= min(4.0, loss * 0.35)
    if "lose" in desc and "hp" in desc and "max hp" not in desc:
        hp_loss = float(vars_dict.get("HpLoss", vars_dict.get("Damage", 10)) or 10)
        if hp_loss >= hp - 5:
            score -= 12.0  # Never kill ourselves in an event!
        else:
            score -= (hp_loss / max_hp) * (10.0 if hp_ratio < 0.5 else 6.0)
    if "take" in desc and "damage" in desc:
        dmg = float(vars_dict.get("Damage", 10) or 10)
        if dmg >= hp - 5:
            score -= 12.0
        else:
            score -= (dmg / max_hp) * (10.0 if hp_ratio < 0.5 else 6.0)
    if "fight" in desc or "combat" in desc or "battle" in desc:
        if hp_ratio < 0.45:
            score -= 4.0
        else:
            score -= 0.5

    # Slightly prefer non-empty meaningful options over blind skip when healthy
    if "leave" in title or "ignore" in title or "walk away" in title:
        score = min(score, 4.5)

    return round(score, 3)
