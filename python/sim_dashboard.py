#!/usr/bin/env python3
"""Web dashboard to solve combat scenarios and watch search progress live.

Usage:
  python3 python/sim_dashboard.py
  python3 python/sim_dashboard.py --port 8765

Open http://127.0.0.1:8765/ in a browser.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
SCENARIOS_DIR = ROOT / "scenarios"
sys.path.insert(0, str(ROOT / "python"))

from combat_solver import CombatSolver  # noqa: E402
from scenario import ScenarioError, load_scenario  # noqa: E402
from visualize_combat_results import write_html_report  # noqa: E402

ARTIFACTS_DIR = ROOT / "artifacts"


def _list_scenarios() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not SCENARIOS_DIR.is_dir():
        return out
    for path in sorted(SCENARIOS_DIR.glob("*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            combat = data.get("combat") or {}
            out.append({
                "id": path.stem,
                "path": str(path.relative_to(ROOT)),
                "name": data.get("name", path.stem),
                "character": data.get("character", "?"),
                "encounter": combat.get("encounter", "?"),
                "algorithm": (data.get("solver") or {}).get("algorithm", "beam"),
            })
        except (OSError, json.JSONDecodeError):
            out.append({"id": path.stem, "path": str(path.relative_to(ROOT)), "name": path.stem, "broken": True})
    return out


def _resolve_scenario_path(scenario_id: str) -> Path:
    candidate = SCENARIOS_DIR / f"{scenario_id}.json"
    if candidate.is_file():
        return candidate
    direct = ROOT / scenario_id
    if direct.is_file():
        return direct
    raise ValueError(f"unknown scenario: {scenario_id}")


class Job:
    """One combat scenario solve."""

    def __init__(self, *, scenario_id: str, scenario_path: Path, exact: bool) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.job_type = "solve"
        self.scenario_id = scenario_id
        self.scenario_path = scenario_path
        self.exact = exact
        self.status = "queued"
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.last_progress: Dict[str, Any] = {}
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.report_path: Optional[Path] = None
        self.report_url: Optional[str] = None
        self.result_json_path: Optional[Path] = None
        self._events: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self._cancel_flag = threading.Event()

    def publish(self, event: Dict[str, Any]) -> None:
        event = {**event, "ts": time.time(), "job_id": self.id}
        with self._lock:
            self._events.append(event)
            if len(self._events) > 500:
                self._events = self._events[-400:]
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(event)
            except Exception:
                pass

    def subscribe(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            self._subscribers.append(cb)

    def unsubscribe(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            if cb in self._subscribers:
                self._subscribers.remove(cb)

    def snapshot_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def should_cancel(self) -> bool:
        return self._cancel_flag.is_set() or self.status == "cancelled"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "job_type": self.job_type,
            "scenario_id": self.scenario_id,
            "scenario_path": str(self.scenario_path.relative_to(ROOT)),
            "exact": self.exact,
            "status": self.status,
            "last_progress": self.last_progress,
            "result": self.result,
            "error": self.error,
            "report_path": str(self.report_path.relative_to(ROOT)) if self.report_path else None,
            "report_url": self.report_url,
            "result_json_path": (
                str(self.result_json_path.relative_to(ROOT)) if self.result_json_path else None
            ),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [j.to_dict() for j in jobs]

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def create(self, *, scenario_id: str, exact: bool = False) -> Job:
        path = _resolve_scenario_path(scenario_id)
        job = Job(scenario_id=scenario_id, scenario_path=path, exact=exact)
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._run_job, args=(job,), daemon=True).start()
        return job

    def _run_job(self, job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()
        job.publish({"event": "job_started", **job.to_dict()})

        def on_progress(payload: Dict[str, Any]) -> None:
            job.last_progress = payload
            job.publish(payload)

        try:
            scenario = load_scenario(str(job.scenario_path))
            job.publish({
                "event": "scenario_loaded",
                "name": scenario.name,
                "character": scenario.character,
                "encounter": scenario.combat.encounter,
            })
            solver = CombatSolver(
                scenario,
                no_build=True,
                exact=job.exact,
                on_progress=on_progress,
                should_cancel=job.should_cancel,
            )
            result = solver.solve()
            job.result = result
            job.publish({"event": "solve_finished", "result": result})
            if result.get("status") == "error":
                job.error = str(result.get("error", "solve failed"))
            else:
                _build_visualizer_report(job, result)
                if job.report_url:
                    job.publish({
                        "event": "report_ready",
                        "report_url": job.report_url,
                        "report_path": str(job.report_path.relative_to(ROOT)),
                        "result_json_path": str(job.result_json_path.relative_to(ROOT)),
                    })
        except (ScenarioError, OSError, RuntimeError) as exc:
            job.error = str(exc)
            job.result = {"status": "error", "error": str(exc), "scenario": job.scenario_id}
            job.publish({"event": "solve_error", "message": str(exc)})

        if job.should_cancel():
            job.status = "cancelled"
        else:
            job.status = "finished"
        job.finished_at = time.time()
        job.publish({"event": "job_finished", **job.to_dict()})

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status not in ("queued", "running"):
            return False
        job.status = "cancelled"
        job._cancel_flag.set()
        job.publish({"event": "job_cancelled"})
        return True


MANAGER = JobManager()


def _build_visualizer_report(job: Job, result: Dict[str, Any]) -> None:
    """Write solver JSON + HTML visualizer under artifacts/."""

    if result.get("status") == "error":
        return
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mode = "Exact" if job.exact else "Beam"
    base = f"{job.scenario_id}_{job.id}"
    json_path = ARTIFACTS_DIR / f"{base}.json"
    html_path = ARTIFACTS_DIR / f"{base}_strategy_visualizer.html"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    title = f"{job.scenario_id} {mode} Strategy"
    write_html_report([result], html_path, title=title)
    job.result_json_path = json_path
    job.report_path = html_path
    job.report_url = f"/artifacts/{html_path.name}"


def _safe_artifact_path(name: str) -> Optional[Path]:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    path = (ARTIFACTS_DIR / name).resolve()
    root = ARTIFACTS_DIR.resolve()
    if not str(path).startswith(str(root)):
        return None
    return path if path.is_file() else None


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def _read_json_body(handler: BaseHTTPRequestHandler) -> Dict[str, Any]:
    length = int(handler.headers.get("Content-Length", 0))
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8") or "{}")


def _sse_format(event: Dict[str, Any]) -> bytes:
    data = json.dumps(event, ensure_ascii=False)
    return f"data: {data}\n\n".encode("utf-8")


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "Sts2SolveDashboard/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/":
            return self._serve_file(WEB_DIR / "sim_dashboard.html", "text/html; charset=utf-8")
        if path.startswith("/web/"):
            rel = path[len("/web/"):]
            return self._serve_file(WEB_DIR / rel, _mime(rel))
        if path.startswith("/artifacts/"):
            name = path[len("/artifacts/"):]
            artifact = _safe_artifact_path(name)
            if artifact:
                return self._serve_file(artifact, _mime(name))
            return _json_response(self, 404, {"error": "artifact not found"})
        if path == "/api/meta":
            return _json_response(self, 200, {"scenarios": _list_scenarios()})
        if path == "/api/jobs":
            return _json_response(self, 200, {"jobs": MANAGER.list_jobs()})
        if path.startswith("/api/jobs/") and path.endswith("/stream"):
            job_id = path.split("/")[3]
            return self._sse_stream(job_id)
        if path.startswith("/api/jobs/"):
            job_id = path.split("/")[3]
            job = MANAGER.get(job_id)
            if not job:
                return _json_response(self, 404, {"error": "job not found"})
            return _json_response(self, 200, job.to_dict())
        return _json_response(self, 404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/api/jobs":
            try:
                body = _read_json_body(self)
                scenario_id = body.get("scenario_id") or body.get("scenario")
                if not scenario_id:
                    raise ValueError("scenario_id is required")
                exact = bool(body.get("exact", False))
                job = MANAGER.create(scenario_id=str(scenario_id), exact=exact)
                return _json_response(self, 201, job.to_dict())
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return _json_response(self, 400, {"error": str(exc)})

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path.split("/")[3]
            ok = MANAGER.cancel(job_id)
            if not ok:
                return _json_response(self, 400, {"error": "cannot cancel job"})
            job = MANAGER.get(job_id)
            return _json_response(self, 200, job.to_dict() if job else {"ok": True})

        return _json_response(self, 404, {"error": "not found"})

    def _serve_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            return _json_response(self, 404, {"error": f"missing {path.name}"})
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse_stream(self, job_id: str) -> None:
        job = MANAGER.get(job_id)
        if not job:
            return _json_response(self, 404, {"error": "job not found"})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        done = threading.Event()

        def push(event: Dict[str, Any]) -> None:
            try:
                self.wfile.write(_sse_format(event))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                done.set()
            if event.get("event") in ("job_finished", "job_cancelled"):
                done.set()

        for past in job.snapshot_events():
            try:
                self.wfile.write(_sse_format(past))
            except (BrokenPipeError, ConnectionResetError):
                return

        job.subscribe(push)
        try:
            while not done.wait(timeout=15):
                try:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
        finally:
            job.unsubscribe(push)


def _mime(name: str) -> str:
    if name.endswith(".css"):
        return "text/css; charset=utf-8"
    if name.endswith(".js"):
        return "application/javascript; charset=utf-8"
    if name.endswith(".html"):
        return "text/html; charset=utf-8"
    if name.endswith(".json"):
        return "application/json; charset=utf-8"
    return "application/octet-stream"


def main() -> None:
    parser = argparse.ArgumentParser(description="STS2 combat scenario solve dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    os.environ.setdefault(
        "STS2_GAME_DIR",
        os.path.expanduser(
            "~/Library/Application Support/Steam/steamapps/common/"
            "Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/"
            "data_sts2_macos_arm64"
        ),
    )

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Scenario solve dashboard: {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
