"""Forcibly stop all active Loxi-Edit Modal apps and terminate local modal serve processes.

Called by the Tauri desktop UI "Force Stop Modal GPU" button (and optionally on app close)
so B200/H100 billing cuts off immediately without waiting for `scaledown_window`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

APP_NAME = "loxi-edit-h100"
STATE_DIR = Path.home() / ".loxi-edit"
SESSION_FILE = STATE_DIR / "session.json"
SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _utf8_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    env["COLUMNS"] = "320"
    return env


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _run_modal(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "modal", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=_utf8_env(),
        creationflags=SUBPROC_FLAGS,
    )


def _kill_pid(pid: int | None) -> bool:
    if not pid or pid <= 0 or pid == os.getpid():
        return False
    try:
        if os.name == "nt":
            res = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=SUBPROC_FLAGS,
            )
            return res.returncode == 0
        os.kill(pid, signal.SIGTERM)
        return True
    except Exception:
        return False


def _extract_json_array(raw: str) -> list[dict]:
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        data = json.loads(raw[start : end + 1])
        return data if isinstance(data, list) else []
    except Exception:
        return []


def force_stop_all(app_name: str = APP_NAME) -> dict:
    stopped_ids: list[str] = []
    errors: list[str] = []
    killed_pids: list[int] = []

    session_app_id = None
    if SESSION_FILE.is_file():
        try:
            sess = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
            session_app_id = sess.get("app_id")
            for key in ("child_pid", "launcher_pid"):
                pid = sess.get(key)
                if _kill_pid(pid):
                    killed_pids.append(int(pid))
        except Exception as exc:
            errors.append(f"session read warning: {exc}")

    # Query Modal for all active apps matching app_name
    target_ids: list[str] = []
    list_res = _run_modal(["app", "list", "--json"])
    if list_res.returncode == 0:
        apps = _extract_json_array(list_res.stdout)
        for item in apps:
            aid = item.get("App ID") or item.get("app_id")
            desc = (item.get("Description") or item.get("description") or "").strip()
            state = (item.get("State") or item.get("state") or "").lower()
            if not aid:
                continue
            if desc == app_name and state not in {"stopped", "disabled"}:
                target_ids.append(aid)
    else:
        errors.append(f"modal app list failed: {list_res.stderr.strip()}")

    if session_app_id and session_app_id not in target_ids:
        target_ids.append(session_app_id)

    # Always attempt stopping by deployed app name as a safety net
    targets_to_stop = list(target_ids)
    if app_name not in targets_to_stop:
        targets_to_stop.append(app_name)

    for ident in targets_to_stop:
        res = _run_modal(["app", "stop", "--yes", ident])
        if res.returncode == 0:
            stopped_ids.append(ident)
        else:
            stderr_msg = (res.stderr or res.stdout or "").strip()
            # Ignore benign "already stopped / not found" on the fallback name
            if ident != app_name or ("not found" not in stderr_msg.lower() and "stopped" not in stderr_msg.lower()):
                if stderr_msg:
                    errors.append(f"{ident}: {stderr_msg.splitlines()[-1]}")

    # Mark local session stopped
    if SESSION_FILE.is_file():
        try:
            sess = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        except Exception:
            sess = {}
        sess["status"] = "stopped"
        sess["child_pid"] = None
        sess["launcher_pid"] = None
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        SESSION_FILE.write_text(json.dumps(sess, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "stopped": stopped_ids,
        "killed_pids": killed_pids,
        "errors": errors,
    }


def main() -> int:
    _configure_utf8_stdio()
    app_name = sys.argv[1] if len(sys.argv) > 1 else APP_NAME
    result = force_stop_all(app_name)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
