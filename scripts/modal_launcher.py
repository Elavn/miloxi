"""Headless-friendly Modal launcher for Loxi-Edit.

Runs `python -u -m modal deploy modal_app.py` (default) or `serve`, streams all
live logs to stdout (consumed by Tauri's hidden background worker & in-app Logs
drawer), captures the Modal App ID (`ap-...`) and live HTTPS URL, and writes
them to `~/.loxi-edit/session.json` so the Tauri desktop app connects cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

APP_NAME = "loxi-edit-h100"
STATE_DIR = Path.home() / ".loxi-edit"
SESSION_FILE = STATE_DIR / "session.json"

URL_RE = re.compile(r"https://[a-zA-Z0-9._-]+\.modal\.run")
APP_ID_RE = re.compile(r"\b(ap-[a-zA-Z0-9]{22})\b")
SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _utf8_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Prevent Rich CLI output from truncating/wrapping long *.modal.run URLs
    env["COLUMNS"] = "320"
    env["NO_COLOR"] = "1"
    return env


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def write_session(data: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SESSION_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(SESSION_FILE)


def resolve_deployed_url() -> str | None:
    """Query Modal SDK directly for the exact deployed ASGI URL (immune to Rich line wraps)."""
    try:
        import modal

        try:
            cls = modal.Cls.from_name(APP_NAME, "LoxiEditService")
            url = cls().web.get_web_url()
            if url:
                return str(url).rstrip("/")
        except Exception:
            pass
        try:
            fn = modal.Function.from_name(APP_NAME, "LoxiEditService.web")
            url = fn.get_web_url()
            if url:
                return str(url).rstrip("/")
        except Exception:
            pass
    except Exception as exc:
        print(f"[launcher] Could not query web URL via Modal SDK: {exc}", flush=True)
    return None


def resolve_deployed_app_id() -> str | None:
    """Query `modal app list --json` for the active deployed app ID."""
    try:
        res = subprocess.run(
            [sys.executable, "-m", "modal", "app", "list", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=_utf8_env(),
            creationflags=SUBPROC_FLAGS,
        )
        raw = res.stdout
        s, e = raw.find("["), raw.rfind("]")
        if s != -1 and e > s:
            for item in json.loads(raw[s : e + 1]):
                desc = (item.get("Description") or item.get("description") or "").strip()
                state = (item.get("State") or item.get("state") or "").lower()
                aid = item.get("App ID") or item.get("app_id")
                if desc == APP_NAME and state not in {"stopped", "disabled"} and aid:
                    return str(aid)
    except Exception:
        pass
    return None


def main() -> int:
    _configure_utf8_stdio()

    parser = argparse.ArgumentParser(description="Launch Loxi-Edit on Modal")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--mode", choices=["deploy", "serve"], default="deploy")
    parser.add_argument("--no-logs", action="store_true", help="Exit after deploy instead of tailing logs")
    args = parser.parse_args()

    raw_dir = str(args.project_dir)
    if os.name == "nt" and raw_dir.startswith("\\\\?\\"):
        raw_dir = raw_dir[4:]
    project_dir = Path(raw_dir).expanduser().resolve()
    if os.name == "nt" and str(project_dir).startswith("\\\\?\\"):
        project_dir = Path(str(project_dir)[4:])
    modal_app = project_dir / "modal_app.py"
    if not modal_app.is_file():
        print(f"ERROR: Could not find modal_app.py at {modal_app}", flush=True)
        return 1

    os.chdir(project_dir)

    session = {
        "status": "deploying" if args.mode == "deploy" else "starting",
        "mode": args.mode,
        "app_name": APP_NAME,
        "app_id": None,
        "url": None,
        "launcher_pid": os.getpid(),
        "child_pid": None,
        "project_dir": str(project_dir),
        "started_at": time.time(),
    }
    write_session(session)

    env = _utf8_env()

    # Pass relative "modal_app.py" (we already chdir'd to project_dir) so Modal CLI
    # does not misparse the Windows drive-letter colon ("C:\...") as an object ref.
    cmd = [sys.executable, "-u", "-m", "modal", args.mode, "modal_app.py"]
    print(f"[launcher] Running: {' '.join(cmd)} (cwd={project_dir})", flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        creationflags=SUBPROC_FLAGS,
    )
    session["child_pid"] = proc.pid
    write_session(session)

    stop_requested = False

    def _handle_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        if proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()

            updated = False
            m_id = APP_ID_RE.search(line)
            if m_id and session["app_id"] != m_id.group(1):
                session["app_id"] = m_id.group(1)
                updated = True

            m_url = URL_RE.search(line)
            if m_url:
                url = m_url.group(0).rstrip("/")
                if session["url"] != url:
                    session["url"] = url
                    updated = True

            if updated:
                write_session(session)

        rc = proc.wait()
        if rc != 0 or stop_requested:
            session["status"] = "error" if rc != 0 else "stopped"
            write_session(session)
            return rc

        if args.mode == "deploy":
            if not session["url"]:
                session["url"] = resolve_deployed_url()
            if not session["app_id"]:
                session["app_id"] = resolve_deployed_app_id()
            session["status"] = "running"
            write_session(session)

            # Emit machine-parseable marker lines for Tauri Rust backend
            if session["url"]:
                print(f"LOXI_READY_URL={session['url']}", flush=True)
            if session["app_id"]:
                print(f"LOXI_APP_ID={session['app_id']}", flush=True)

            if args.no_logs:
                return 0

            print("[launcher] Deployment live. Streaming Modal GPU logs...", flush=True)
            log_proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "modal", "app", "logs", APP_NAME],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=SUBPROC_FLAGS,
            )
            session["child_pid"] = log_proc.pid
            write_session(session)
            try:
                assert log_proc.stdout is not None
                for log_line in log_proc.stdout:
                    sys.stdout.write(log_line)
                    sys.stdout.flush()
                    if stop_requested:
                        break
            finally:
                if log_proc.poll() is None:
                    log_proc.terminate()
                    try:
                        log_proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        log_proc.kill()
            return 0
        return rc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if args.mode == "serve" or stop_requested:
            session["status"] = "stopped"
        session["child_pid"] = None
        write_session(session)


if __name__ == "__main__":
    raise SystemExit(main())
