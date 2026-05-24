#!/usr/bin/env python3
"""Render combat solver action/outcome records as a standalone HTML report."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


Record = Dict[str, Any]


def _as_records(data: Any) -> List[Record]:
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("results"), list):
            return [r for r in data["results"] if isinstance(r, dict)]
        return [data]
    raise ValueError("input must be a JSON object, an array, or an object with a results array")


def _rank_key(record: Record) -> tuple:
    return (
        not bool(record.get("victory")),
        int(record.get("damage_taken", 1_000_000) or 0),
        int(record.get("turns", 1_000_000) or 0),
        len(record.get("actions") or []),
        -int(record.get("score", -1_000_000_000) or 0),
        str(record.get("label") or record.get("scenario") or ""),
    )


def _action_text(action: Record) -> str:
    if action.get("action") == "end_turn":
        return "End turn"
    if action.get("action") == "play_card":
        card = action.get("card") or action.get("card_id") or f"card {action.get('card_index')}"
        target = action.get("target") or (
            f"enemy {action.get('target_index')}" if "target_index" in action else "self"
        )
        return f"Play {card} -> {target}"
    return str(action.get("action") or action)


def _turn_groups(actions: Iterable[Record]) -> List[tuple[int, List[Record]]]:
    groups: List[tuple[int, List[Record]]] = []
    current_turn = None
    for action in actions:
        turn = int(action.get("turn") or current_turn or 1)
        if current_turn != turn:
            groups.append((turn, []))
            current_turn = turn
        groups[-1][1].append(action)
        if action.get("action") == "end_turn":
            current_turn = turn + 1
    return groups


def _summary(records: List[Record]) -> Dict[str, Any]:
    winners = [r for r in records if r.get("victory")]
    best = records[0] if records else {}
    max_damage = max([int(r.get("damage_taken", 0) or 0) for r in records] or [0])
    return {
        "count": len(records),
        "winners": len(winners),
        "best_label": best.get("label") or best.get("scenario") or "n/a",
        "best_damage": best.get("damage_taken", "n/a"),
        "max_damage": max_damage,
    }


def _render_html(records: List[Record], title: str) -> str:
    ranked = sorted(records, key=_rank_key)
    summary = _summary(ranked)
    payload = json.dumps(ranked, ensure_ascii=False)
    max_damage = max(1, int(summary["max_damage"] or 1))

    rows = []
    details = []
    for index, record in enumerate(ranked, start=1):
        label = html.escape(str(record.get("label") or record.get("scenario") or f"Strategy {index}"))
        damage = int(record.get("damage_taken", 0) or 0)
        turns = record.get("turns", "n/a")
        ending_hp = record.get("ending_hp", "n/a")
        victory = bool(record.get("victory"))
        status = html.escape(str(record.get("status") or ("victory" if victory else "incomplete")))
        bar_width = max(2, round((damage / max_damage) * 100))
        badge = "Win" if victory else "Open"
        rows.append(
            f"""
            <button class="rank-row" data-index="{index - 1}" aria-label="Show {label}">
              <span class="rank">#{index}</span>
              <span class="row-main">
                <strong>{label}</strong>
                <small>{status} · {turns} turns · ending HP {ending_hp}</small>
              </span>
              <span class="damage-cell">
                <span class="damage-number">{damage}</span>
                <span class="bar" aria-hidden="true"><span style="width:{bar_width}%"></span></span>
              </span>
              <span class="badge {'win' if victory else 'open'}">{badge}</span>
            </button>
            """
        )

        trace_rows = []
        for event in record.get("enemy_trace") or []:
            intents = ", ".join(
                intent.get("type", "?") + (f" {intent.get('damage')}" if "damage" in intent else "")
                for enemy in event.get("enemy_intents_before", [])
                for intent in enemy.get("intents", [])
            ) or "none"
            before = event.get("player_before") or {}
            after = event.get("player_after") or {}
            trace_rows.append(
                f"<li><b>Turn {event.get('turn')}</b>: enemy intent {html.escape(intents)}; "
                f"player {before.get('hp')} HP / {before.get('block')} block -> "
                f"{after.get('hp')} HP / {after.get('block')} block, "
                f"{event.get('damage_taken', 0)} damage</li>"
            )

        turn_blocks = []
        for turn, actions in _turn_groups(record.get("actions") or []):
            items = "".join(f"<li>{html.escape(_action_text(a))}</li>" for a in actions)
            turn_blocks.append(f"<section class=\"turn\"><h4>Turn {turn}</h4><ol>{items}</ol></section>")

        details.append(
            f"""
            <article class="detail {'active' if index == 1 else ''}" data-detail="{index - 1}">
              <div class="detail-head">
                <p class="eyebrow">Rank #{index}</p>
                <h2>{label}</h2>
                <div class="metrics">
                  <span><b>{damage}</b> actual damage</span>
                  <span><b>{ending_hp}</b> ending HP</span>
                  <span><b>{turns}</b> turns</span>
                  <span><b>{len(record.get('actions') or [])}</b> actions</span>
                </div>
              </div>
              <div class="timeline">{''.join(turn_blocks)}</div>
              <div class="trace">
                <h3>Enemy Trace</h3>
                <ul>{''.join(trace_rows) or '<li>No trace available.</li>'}</ul>
              </div>
            </article>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17140f;
      --muted: #6f675c;
      --line: #d9d1c3;
      --paper: #fbf7ef;
      --panel: #fffdf8;
      --accent: #b33b25;
      --accent-2: #1f6b5b;
      --wash: #ece3d2;
      --shadow: 0 18px 50px rgba(48, 36, 20, .12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        linear-gradient(135deg, rgba(179,59,37,.10), transparent 34%),
        linear-gradient(0deg, rgba(31,107,91,.08), transparent 45%),
        var(--paper);
      font: 15px/1.45 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    body::before {{
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      opacity: .22;
      background-image: radial-gradient(var(--line) .7px, transparent .7px);
      background-size: 8px 8px;
    }}
    main {{ width: min(1180px, calc(100vw - 32px)); margin: 0 auto; padding: 42px 0; position: relative; }}
    header {{ border-bottom: 2px solid var(--ink); padding-bottom: 24px; margin-bottom: 24px; }}
    h1 {{ font-size: clamp(34px, 6vw, 76px); line-height: .92; margin: 0; max-width: 980px; letter-spacing: 0; }}
    .sub {{ color: var(--muted); font-size: 17px; max-width: 780px; margin: 16px 0 0; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 22px 0 26px; }}
    .metric {{ background: var(--panel); border: 1px solid var(--line); padding: 16px; box-shadow: var(--shadow); }}
    .metric b {{ display: block; font-size: 28px; }}
    .metric span {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }}
    .layout {{ display: grid; grid-template-columns: 430px minmax(0, 1fr); gap: 18px; align-items: start; }}
    .rank-list {{ display: grid; gap: 10px; position: sticky; top: 18px; }}
    .rank-row {{
      width: 100%;
      display: grid;
      grid-template-columns: 44px minmax(0,1fr) 96px 58px;
      gap: 10px;
      align-items: center;
      text-align: left;
      background: var(--panel);
      color: var(--ink);
      border: 1px solid var(--line);
      padding: 12px;
      cursor: pointer;
      box-shadow: 0 8px 18px rgba(48,36,20,.06);
    }}
    .rank-row:hover, .rank-row.active {{ border-color: var(--ink); transform: translateY(-1px); }}
    .rank {{ font: 700 14px/1 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--accent); }}
    .row-main strong, .row-main small {{ display: block; min-width: 0; overflow-wrap: anywhere; }}
    .row-main small {{ color: var(--muted); margin-top: 4px; }}
    .damage-cell {{ display: grid; gap: 5px; }}
    .damage-number {{ font-weight: 800; }}
    .bar {{ height: 8px; border: 1px solid var(--line); background: var(--wash); overflow: hidden; }}
    .bar span {{ display: block; height: 100%; background: var(--accent); }}
    .badge {{ font-size: 12px; font-weight: 800; border: 1px solid var(--line); padding: 5px 7px; text-align: center; }}
    .badge.win {{ color: var(--accent-2); border-color: var(--accent-2); }}
    .badge.open {{ color: var(--muted); }}
    .detail {{ display: none; background: var(--panel); border: 1px solid var(--line); box-shadow: var(--shadow); padding: 22px; }}
    .detail.active {{ display: block; }}
    .eyebrow {{ margin: 0 0 8px; color: var(--accent); font: 800 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace; text-transform: uppercase; letter-spacing: .12em; }}
    h2 {{ font-size: 32px; line-height: 1.05; margin: 0 0 16px; letter-spacing: 0; }}
    .metrics {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
    .metrics span {{ background: var(--wash); padding: 10px; color: var(--muted); }}
    .metrics b {{ color: var(--ink); font-size: 20px; display: block; }}
    .timeline {{ display: grid; gap: 12px; margin-top: 22px; }}
    .turn {{ border-top: 1px solid var(--line); padding-top: 14px; }}
    .turn h4 {{ margin: 0 0 8px; font-size: 15px; }}
    ol, ul {{ margin: 0; padding-left: 22px; }}
    li {{ margin: 6px 0; }}
    .trace {{ margin-top: 22px; padding-top: 18px; border-top: 2px solid var(--ink); }}
    .trace h3 {{ margin: 0 0 10px; }}
    @media (max-width: 880px) {{
      main {{ width: min(100vw - 22px, 680px); padding-top: 24px; }}
      .summary, .layout, .metrics {{ grid-template-columns: 1fr; }}
      .rank-list {{ position: static; }}
      .rank-row {{ grid-template-columns: 34px minmax(0,1fr); }}
      .damage-cell, .badge {{ grid-column: 2; }}
    }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>{html.escape(title)}</h1>
    <p class="sub">Ranked combat action lines by victory, actual HP loss, turn count, action count, and solver score. Select a row to inspect actions and enemy turn traces.</p>
  </header>
  <section class="summary" aria-label="Summary metrics">
    <div class="metric"><b>{summary['count']}</b><span>Strategies</span></div>
    <div class="metric"><b>{summary['winners']}</b><span>Victories</span></div>
    <div class="metric"><b>{html.escape(str(summary['best_damage']))}</b><span>Best Damage</span></div>
    <div class="metric"><b>{html.escape(str(summary['best_label']))}</b><span>Top Line</span></div>
  </section>
  <section class="layout">
    <nav class="rank-list" aria-label="Strategy ranking">
      {''.join(rows)}
    </nav>
    <section aria-live="polite">
      {''.join(details)}
    </section>
  </section>
</main>
<script type="application/json" id="combat-data">{html.escape(payload)}</script>
<script>
  const rows = Array.from(document.querySelectorAll('.rank-row'));
  const details = Array.from(document.querySelectorAll('.detail'));
  function show(index) {{
    rows.forEach((row, i) => row.classList.toggle('active', i === index));
    details.forEach((detail, i) => detail.classList.toggle('active', i === index));
  }}
  rows.forEach((row, i) => row.addEventListener('click', () => show(i)));
  show(0);
</script>
</body>
</html>
"""


def write_html_report(
    records: List[Record],
    output: Path | str,
    *,
    title: str = "Combat Strategy Visualizer",
) -> Path:
    """Write a standalone HTML strategy report for one or more solver result records."""

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    ranked = sorted(_as_records(records), key=_rank_key)
    out.write_text(_render_html(ranked, title), encoding="utf-8")
    return out


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON result file or ranked result array")
    parser.add_argument("-o", "--output", required=True, help="HTML file to write")
    parser.add_argument("--title", default="Combat Strategy Visualizer", help="Report title")
    args = parser.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as f:
        records = _as_records(json.load(f))

    path = write_html_report(records, args.output, title=args.title)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
