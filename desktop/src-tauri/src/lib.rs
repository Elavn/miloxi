use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder, WindowEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct AppState {
    child: Mutex<Option<Child>>,
    auto_stop: AtomicBool,
    python_override: Mutex<Option<String>>,
    stopping: AtomicBool,
    run_seq: AtomicU64,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            child: Mutex::new(None),
            auto_stop: AtomicBool::new(true),
            python_override: Mutex::new(None),
            stopping: AtomicBool::new(false),
            run_seq: AtomicU64::new(0),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MiloxiConfig {
    #[serde(default)]
    xmax_api_key: String,
    #[serde(default = "default_xmax_env")]
    xmax_environment: String,
    #[serde(default = "default_xmax_model")]
    xmax_model: String,
    #[serde(default = "default_engine")]
    active_engine: String,
    #[serde(default)]
    xmax_prompt: String,
    #[serde(default)]
    python_override: String,
    #[serde(default)]
    manual_modal_url: String,
    #[serde(default = "default_true")]
    auto_stop_modal: bool,
}

fn default_xmax_env() -> String { "global".to_string() }
fn default_xmax_model() -> String { "x2.2".to_string() }
fn default_engine() -> String { "xmax".to_string() }
fn default_true() -> bool { true }

impl Default for MiloxiConfig {
    fn default() -> Self {
        Self {
            xmax_api_key: String::new(),
            xmax_environment: default_xmax_env(),
            xmax_model: default_xmax_model(),
            active_engine: default_engine(),
            xmax_prompt: String::new(),
            python_override: String::new(),
            manual_modal_url: String::new(),
            auto_stop_modal: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct EnvInfo {
    backend_dir: String,
    python_path: String,
    modal_toml_exists: bool,
    platform: String,
    session: Option<serde_json::Value>,
    auto_stop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StopResult {
    ok: bool,
    stopped: Vec<String>,
    killed_pids: Vec<i64>,
    errors: Vec<String>,
}

fn hide_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
}

fn home_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(h) = std::env::var("USERPROFILE") {
            if !h.is_empty() {
                return PathBuf::from(h);
            }
        }
        if let Ok(h) = std::env::var("HOME") {
            if !h.is_empty() {
                return PathBuf::from(h);
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(h) = std::env::var("HOME") {
            if !h.is_empty() {
                return PathBuf::from(h);
            }
        }
        if let Ok(h) = std::env::var("USERPROFILE") {
            if !h.is_empty() {
                return PathBuf::from(h);
            }
        }
    }
    PathBuf::from(".")
}

fn strip_windows_verbatim_prefix(p: PathBuf) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let s = p.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    p
}

fn resolve_backend_dir(app: &AppHandle) -> PathBuf {
    // 1. Self-contained packaged bundle resource dir (macOS .app/Contents/Resources/backend or Windows)
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = strip_windows_verbatim_prefix(res_dir.join("backend"));
        if bundled.join("modal_app.py").is_file() {
            return bundled;
        }
    }
    // 2. Development mode: repo root relative to desktop/src-tauri
    let dev_candidates = [
        PathBuf::from("..").join(".."),
        PathBuf::from(".."),
        PathBuf::from("."),
    ];
    for c in dev_candidates {
        if let Ok(abs) = std::fs::canonicalize(&c) {
            let clean = strip_windows_verbatim_prefix(abs);
            if clean.join("modal_app.py").is_file() {
                return clean;
            }
        }
    }
    strip_windows_verbatim_prefix(std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn resolve_python(backend_dir: &Path, override_path: Option<&str>) -> String {
    if let Some(custom) = override_path {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }

    let home = home_dir();
    let mut candidates: Vec<PathBuf> = Vec::new();

    #[cfg(target_os = "windows")]
    {
        candidates.push(home.join(".loxi-edit").join("venv").join("Scripts").join("python.exe"));
        candidates.push(backend_dir.join(".venv").join("Scripts").join("python.exe"));
        if let Some(parent) = backend_dir.parent() {
            candidates.push(parent.join(".venv").join("Scripts").join("python.exe"));
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        candidates.push(home.join(".loxi-edit").join("venv").join("bin").join("python"));
        candidates.push(backend_dir.join(".venv").join("bin").join("python"));
        if let Some(parent) = backend_dir.parent() {
            candidates.push(parent.join(".venv").join("bin").join("python"));
        }
        // Standard macOS python.org .pkg & Homebrew locations
        candidates.push(PathBuf::from("/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"));
        candidates.push(PathBuf::from("/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"));
        candidates.push(PathBuf::from("/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"));
        candidates.push(PathBuf::from("/opt/homebrew/bin/python3.12"));
        candidates.push(PathBuf::from("/opt/homebrew/bin/python3.13"));
        candidates.push(PathBuf::from("/opt/homebrew/bin/python3"));
        candidates.push(PathBuf::from("/usr/local/bin/python3"));
    }

    for path in candidates {
        if path.is_file() {
            return path.to_string_lossy().to_string();
        }
    }

    #[cfg(target_os = "windows")]
    {
        "python".to_string()
    }
    #[cfg(not(target_os = "windows"))]
    {
        "python3".to_string()
    }
}

fn read_session_json() -> Option<serde_json::Value> {
    let path = home_dir().join(".loxi-edit").join("session.json");
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn miloxi_config_path() -> PathBuf {
    home_dir().join(".miloxi").join("config.json")
}

fn load_config_from_disk() -> MiloxiConfig {
    let path = miloxi_config_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return MiloxiConfig::default();
    };
    serde_json::from_str::<MiloxiConfig>(&raw).unwrap_or_default()
}

fn save_config_to_disk(cfg: &MiloxiConfig) -> Result<(), String> {
    let path = miloxi_config_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create config directory: {e}"))?;
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed to serialize config: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &json).map_err(|e| format!("Failed to write config: {e}"))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }

    if let Err(rename_err) = std::fs::rename(&tmp, &path) {
        // On Windows, rename can fail if target exists or is briefly scanned; fall back cleanly.
        std::fs::copy(&tmp, &path)
            .map_err(|e| format!("Failed to save config ({rename_err}; copy fallback: {e})"))?;
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(())
}

fn kill_tracked_child(state: &AppState) {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn run_force_stop_sync(app: &AppHandle, python_override: Option<String>) -> StopResult {
    let backend_dir = resolve_backend_dir(app);
    let python = resolve_python(&backend_dir, python_override.as_deref());
    let stop_script = backend_dir.join("scripts").join("modal_stop.py");

    let mut cmd = Command::new(&python);
    cmd.arg("-u")
        .arg(&stop_script)
        .current_dir(&backend_dir)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("NO_COLOR", "1")
        .env("COLUMNS", "320")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_window(&mut cmd);

    match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout).to_string();
            let stderr = String::from_utf8_lossy(&out.stderr).to_string();
            if let Some(line) = stdout.lines().rev().find(|l| l.trim_start().starts_with('{')) {
                if let Ok(parsed) = serde_json::from_str::<StopResult>(line) {
                    return parsed;
                }
            }
            StopResult {
                ok: out.status.success(),
                stopped: vec![],
                killed_pids: vec![],
                errors: if stderr.trim().is_empty() {
                    vec![]
                } else {
                    vec![stderr.trim().to_string()]
                },
            }
        }
        Err(e) => StopResult {
            ok: false,
            stopped: vec![],
            killed_pids: vec![],
            errors: vec![format!("Failed to execute {python}: {e}")],
        },
    }
}

#[tauri::command]
fn load_app_config(state: State<'_, AppState>) -> MiloxiConfig {
    let cfg = load_config_from_disk();
    if !cfg.python_override.trim().is_empty() {
        if let Ok(mut guard) = state.python_override.lock() {
            *guard = Some(cfg.python_override.trim().to_string());
        }
    }
    state.auto_stop.store(cfg.auto_stop_modal, Ordering::SeqCst);
    cfg
}

#[tauri::command]
fn save_app_config(
    config: MiloxiConfig,
    state: State<'_, AppState>,
) -> Result<MiloxiConfig, String> {
    save_config_to_disk(&config)?;
    if let Ok(mut guard) = state.python_override.lock() {
        let trimmed = config.python_override.trim().to_string();
        *guard = if trimmed.is_empty() { None } else { Some(trimmed) };
    }
    state.auto_stop.store(config.auto_stop_modal, Ordering::SeqCst);
    Ok(config)
}

#[tauri::command]
fn clear_xmax_api_key() -> Result<MiloxiConfig, String> {
    let mut cfg = load_config_from_disk();
    cfg.xmax_api_key.clear();
    save_config_to_disk(&cfg)?;
    Ok(cfg)
}

#[tauri::command]
fn get_environment_info(app: AppHandle, state: State<'_, AppState>) -> EnvInfo {
    let backend_dir = resolve_backend_dir(&app);
    let override_str = state.python_override.lock().ok().and_then(|g| g.clone());
    let python_path = resolve_python(&backend_dir, override_str.as_deref());
    let modal_toml_exists = home_dir().join(".modal.toml").is_file();

    EnvInfo {
        backend_dir: backend_dir.to_string_lossy().to_string(),
        python_path,
        modal_toml_exists,
        platform: std::env::consts::OS.to_string(),
        session: read_session_json(),
        auto_stop: state.auto_stop.load(Ordering::SeqCst),
    }
}

#[tauri::command]
fn set_settings(
    state: State<'_, AppState>,
    python_override: Option<String>,
    auto_stop: Option<bool>,
) {
    if let Some(py) = python_override {
        if let Ok(mut guard) = state.python_override.lock() {
            let trimmed = py.trim().to_string();
            *guard = if trimmed.is_empty() { None } else { Some(trimmed) };
        }
    }
    if let Some(enabled) = auto_stop {
        state.auto_stop.store(enabled, Ordering::SeqCst);
    }
}

#[tauri::command]
fn spin_up_modal(
    app: AppHandle,
    state: State<'_, AppState>,
    python_override: Option<String>,
) -> Result<String, String> {
    if let Some(ref py) = python_override {
        if let Ok(mut guard) = state.python_override.lock() {
            let trimmed = py.trim().to_string();
            *guard = if trimmed.is_empty() { None } else { Some(trimmed) };
        }
    }

    // Stop any previous local log-tailer child cleanly before starting a new deploy
    let current_seq = state.run_seq.fetch_add(1, Ordering::SeqCst) + 1;
    kill_tracked_child(&state);

    let backend_dir = resolve_backend_dir(&app);
    let effective_override = state.python_override.lock().ok().and_then(|g| g.clone());
    let python = resolve_python(&backend_dir, effective_override.as_deref());
    let launcher = backend_dir.join("scripts").join("modal_launcher.py");

    if !launcher.is_file() {
        return Err(format!("Missing launcher script at {}", launcher.display()));
    }

    let mut cmd = Command::new(&python);
    cmd.arg("-u")
        .arg(&launcher)
        .arg("--project-dir")
        .arg(&backend_dir)
        .arg("--mode")
        .arg("deploy")
        .current_dir(&backend_dir)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("COLUMNS", "320")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_window(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start {python}: {e}. Check Python path in Settings."))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    if let Ok(mut guard) = state.child.lock() {
        *guard = Some(child);
    }

    let _ = app.emit("modal-status", "deploying");

    if let Some(out) = stdout {
        let app_clone = app.clone();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(out);
            let mut emitted_ready = false;
            let mut buf = Vec::new();
            while reader.read_until(b'\n', &mut buf).unwrap_or(0) > 0 {
                let line = String::from_utf8_lossy(&buf)
                    .trim_end_matches(&['\r', '\n'][..])
                    .to_string();
                buf.clear();
                if let Some(url) = line.strip_prefix("LOXI_READY_URL=") {
                    emitted_ready = true;
                    let _ = app_clone.emit("modal-ready", url.trim().to_string());
                } else if let Some(app_id) = line.strip_prefix("LOXI_APP_ID=") {
                    let _ = app_clone.emit("modal-app-id", app_id.trim().to_string());
                }
                let _ = app_clone.emit("modal-log", line);
            }
            let st = app_clone.state::<AppState>();
            if !emitted_ready
                && st.run_seq.load(Ordering::SeqCst) == current_seq
                && !st.stopping.load(Ordering::SeqCst)
            {
                let _ = app_clone.emit("modal-status", "error");
            }
        });
    }

    if let Some(err) = stderr {
        let app_clone = app.clone();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(err);
            let mut buf = Vec::new();
            while reader.read_until(b'\n', &mut buf).unwrap_or(0) > 0 {
                let line = String::from_utf8_lossy(&buf)
                    .trim_end_matches(&['\r', '\n'][..])
                    .to_string();
                buf.clear();
                let _ = app_clone.emit("modal-log", format!("[stderr] {line}"));
            }
        });
    }

    Ok(format!("Deploying Modal B200 via {python} (hidden background process)"))
}

#[tauri::command]
async fn force_stop_modal(
    app: AppHandle,
    state: State<'_, AppState>,
    python_override: Option<String>,
) -> Result<StopResult, String> {
    let _ = app.emit("modal-status", "stopping");
    let _ = app.emit("modal-log", "[desktop] Force-stopping Modal GPU app...");

    state.run_seq.fetch_add(1, Ordering::SeqCst);
    kill_tracked_child(&state);

    let effective_override = python_override
        .and_then(|s| {
            let t = s.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        })
        .or_else(|| state.python_override.lock().ok().and_then(|g| g.clone()));

    let app_clone = app.clone();
    let res = tauri::async_runtime::spawn_blocking(move || {
        run_force_stop_sync(&app_clone, effective_override)
    })
    .await
    .map_err(|e| format!("Stop task failed: {e}"))?;

    let _ = app.emit("modal-stopped", &res);
    let _ = app.emit("modal-status", "stopped");
    Ok(res)
}

#[tauri::command]
fn open_obs_preview(
    app: AppHandle,
    width: Option<f64>,
    height: Option<f64>,
    background: Option<bool>,
) -> Result<(), String> {
    let keep_in_background = background.unwrap_or(false);
    let w = width.unwrap_or(832.0).clamp(320.0, 1920.0);
    let h = height.unwrap_or(480.0).clamp(180.0, 1080.0);

    if let Some(existing) = app.get_webview_window("obs-preview") {
        let _ = existing.set_size(tauri::LogicalSize::new(w, h));
        let _ = existing.unminimize();
        let _ = existing.show();
        if !keep_in_background {
            let _ = existing.set_focus();
        }
        return Ok(());
    }

    WebviewWindowBuilder::new(&app, "obs-preview", WebviewUrl::App("preview.html".into()))
        .title("Miloxi OBS Preview")
        .inner_size(w, h)
        .decorations(false)
        .resizable(true)
        .focused(!keep_in_background)
        .build()
        .map_err(|e| format!("Could not open OBS Preview window: {e}"))?;

    Ok(())
}

#[tauri::command]
fn close_obs_preview(app: AppHandle) {
    if let Some(win) = app.get_webview_window("obs-preview") {
        let _ = win.close();
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            load_app_config,
            save_app_config,
            clear_xmax_api_key,
            get_environment_info,
            set_settings,
            spin_up_modal,
            force_stop_modal,
            open_obs_preview,
            close_obs_preview,
        ])
        .on_window_event(|window, event| {
            if window.label() != "main" {
                return;
            }
            if let WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle().clone();
                // Always close secondary OBS preview window when main window closes
                if let Some(preview) = app.get_webview_window("obs-preview") {
                    let _ = preview.close();
                }

                let (should_prevent, py_override) = {
                    let state = app.state::<AppState>();
                    let should_stop = state.auto_stop.load(Ordering::SeqCst);
                    let has_active_session = state
                        .child
                        .lock()
                        .ok()
                        .map(|g| g.is_some())
                        .unwrap_or(false)
                        || read_session_json()
                            .and_then(|v| {
                                v.get("status")
                                    .and_then(|s| s.as_str())
                                    .map(|s| s != "stopped")
                            })
                            .unwrap_or(false);

                    if should_stop
                        && has_active_session
                        && !state.stopping.swap(true, Ordering::SeqCst)
                    {
                        kill_tracked_child(&state);
                        let py = state.python_override.lock().ok().and_then(|g| g.clone());
                        (true, py)
                    } else {
                        kill_tracked_child(&state);
                        (false, None)
                    }
                };

                if should_prevent {
                    api.prevent_close();
                    let _ = app.emit("modal-status", "stopping");
                    let _ = app.emit("modal-log", "[desktop] Auto-stopping Modal GPU before exit...");

                    std::thread::spawn(move || {
                        let _ = run_force_stop_sync(&app, py_override);
                        app.exit(0);
                    });
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running Loxi-Edit desktop application");
}
