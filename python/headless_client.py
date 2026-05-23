"""Small JSON protocol client for the Sts2Headless process."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from scenario import Scenario


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "src" / "Sts2Headless" / "Sts2Headless.csproj"
BUILT_DLL = ROOT / "src" / "Sts2Headless" / "bin" / "Debug" / "net9.0" / "Sts2Headless.dll"
DEFAULT_DOTNET = os.path.expanduser("~/.dotnet-arm64/dotnet")


class HeadlessError(RuntimeError):
    """Raised when the headless engine reports an error or exits unexpectedly."""


class HeadlessClient:
    def __init__(
        self,
        dotnet: Optional[str] = None,
        project: Path = PROJECT,
        no_build: bool = True,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        dotnet_bin = dotnet or (DEFAULT_DOTNET if os.path.isfile(DEFAULT_DOTNET) else None)
        self.dotnet = dotnet_bin or shutil.which("dotnet") or "dotnet"
        self.project = project
        self.no_build = no_build
        self.env = os.environ.copy()
        if env:
            self.env.update(env)
        self.env.setdefault(
            "STS2_GAME_DIR",
            os.path.expanduser(
                "~/Library/Application Support/Steam/steamapps/common/"
                "Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/"
                "data_sts2_macos_arm64"
            ),
        )
        if self.no_build and BUILT_DLL.exists():
            args = [self.dotnet, str(BUILT_DLL)]
        else:
            args = [self.dotnet, "run"]
            if self.no_build:
                args.append("--no-build")
            args += ["--project", str(self.project)]
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self.env,
        )
        ready = self._read()
        if ready.get("type") != "ready":
            raise HeadlessError(f"expected ready response, got {ready}")

    def _read(self) -> Dict[str, Any]:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr = ""
                if self.proc.stderr is not None:
                    try:
                        stderr = self.proc.stderr.read()
                    except Exception:
                        stderr = ""
                raise HeadlessError(f"EOF from headless process. stderr={stderr.strip()}")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def send(self, command: Dict[str, Any], *, allow_error: bool = False) -> Dict[str, Any]:
        if self.proc.stdin is None:
            raise HeadlessError("headless process stdin is closed")
        self.proc.stdin.write(json.dumps(command) + "\n")
        self.proc.stdin.flush()
        response = self._read()
        if not allow_error and response.get("type") == "error":
            raise HeadlessError(str(response.get("message", response)))
        return response

    def start_run(self, scenario: Scenario, lang: str = "en") -> Dict[str, Any]:
        return self.send(
            {
                "cmd": "start_run",
                "character": scenario.character,
                "seed": scenario.seed,
                "ascension": scenario.ascension,
                "lang": lang,
            }
        )

    def action(self, action: str, **args: Any) -> Dict[str, Any]:
        command: Dict[str, Any] = {"cmd": "action", "action": action}
        if args:
            command["args"] = args
        return self.send(command)

    def set_player(self, **args: Any) -> Dict[str, Any]:
        return self.send({"cmd": "set_player", **args})

    def enter_combat(self, encounter: str) -> Dict[str, Any]:
        return self.send({"cmd": "enter_room", "type": "combat", "encounter": encounter})

    def set_draw_order(self, cards: list[str]) -> Dict[str, Any]:
        return self.send({"cmd": "set_draw_order", "cards": cards})

    def set_enemy_hp(self, hp: list[int]) -> Dict[str, Any]:
        return self.send({"cmd": "set_enemy_hp", "hp": hp})

    def reset(self) -> Dict[str, Any]:
        return self.send({"cmd": "reset"})

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass

    def __enter__(self) -> "HeadlessClient":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def skip_neow(client: HeadlessClient, state: Dict[str, Any]) -> Dict[str, Any]:
    """Advance through the initial Neow flow until map selection."""

    for _ in range(20):
        decision = state.get("decision")
        if decision == "map_select":
            return state
        if decision == "event_choice":
            options = [o for o in state.get("options", []) if not o.get("is_locked")]
            if not options:
                raise HeadlessError("Neow event has no unlocked options")
            state = client.action("choose_option", option_index=options[0]["index"])
        elif decision == "card_reward":
            state = client.action("skip_card_reward")
        elif decision == "bundle_select":
            state = client.action("select_bundle", bundle_index=0)
        elif decision == "card_select":
            if state.get("min_select", 0) == 0:
                state = client.action("skip_select")
            else:
                state = client.action("select_cards", indices="0")
        else:
            state = client.action("proceed")
    raise HeadlessError("could not finish Neow setup within 20 actions")


def setup_scenario(
    scenario: Scenario,
    *,
    client: Optional[HeadlessClient] = None,
    lang: str = "en",
) -> Dict[str, Any]:
    """Start a run, apply player fields, enter combat, and apply draw order."""

    own_client = client is None
    c = client or HeadlessClient()
    try:
        state = c.start_run(scenario, lang=lang)
        state = skip_neow(c, state)
        player_args = scenario.player.to_set_player_args()
        if player_args:
            c.set_player(**player_args)
        state = c.enter_combat(scenario.combat.encounter)
        if state.get("decision") != "combat_play":
            raise HeadlessError(f"scenario did not enter combat_play: {state}")
        if scenario.combat.enemy_hp:
            state = c.set_enemy_hp(scenario.combat.enemy_hp)
        if scenario.combat.draw_order:
            c.set_draw_order(scenario.combat.draw_order)
        return state
    except Exception:
        raise
    finally:
        if own_client:
            c.close()
