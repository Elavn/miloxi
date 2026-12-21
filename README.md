# Miloxi — Realtime Character Swap Studio (Modal B200 + Tauri + OBS)

**Miloxi** is a real-time reference-guided character replacement desktop studio powered by [Soul-AILab/Loxi-Edit](https://github.com/Soul-AILab/Loxi-Edit), hosted on **Modal NVIDIA B200 GPUs** with a self-contained **Tauri v2 desktop app** (macOS Apple `.pkg` / `.app` & Windows `.exe`/`.msi`) and a frameless **OBS Window Capture** preview window.

---

## Verified B200 Performance (Full Lossless BF16 + FlashAttention SDPA + Steady-Compiled DiT)

| Resolution Preset | Modal B200 Steady-State | DiT / VAE Split |
| --- | --- | --- |
| **`640×480`** *(Balanced 4:3, pre-warmed)* | **~18.6–20.7 FPS** (`193–215 ms/chunk`) | `111 ms DiT` / `104 ms VAE` |
| **`768×576`** *(High Quality 4:3, pre-warmed)* | **~12.8–12.9 FPS** (`311 ms/chunk`) | `199 ms DiT` / `112 ms VAE` |
| **`512×384`** *(Max FPS 4:3)* | Available live | — |
| **`832×480`** *(Widescreen 16:9)* | Available live | — |

---

## Key Features

- **Zero-Terminal Desktop App (`desktop/`):**
  - Click **Spin Up Modal B200** to run `modal deploy modal_app.py` silently in the background (no terminal pop-ups; collapsible **Logs** drawer inside the app if you want to inspect output).
  - Click **Force Stop Modal GPU** anytime (or close the app with **Auto-stop** enabled) to immediately run `modal app stop --yes` against every active `loxi-edit-h100` app and terminate B200 billing on the exact second.
- **Frameless OBS Window Capture Preview:**
  - Clicking **Start Live Character Swap** automatically opens a frameless, zero-chrome native window titled **`Miloxi OBS Preview`** unfocused in the background.
  - Pure edge-to-edge video pixels (zero titlebar, zero borders, zero overlays), fed locally over zero-bandwidth `BroadcastChannel` IPC (no extra upload/download or GPU cost).
  - Bonus: `/preview` (`https://<your-app>.modal.run/preview`) also works as a zero-window **OBS Browser Source**.
- **Self-Contained macOS `.pkg` & Windows Installers:**
  - Bundles `modal_app.py`, `loxi_engine.py`, `ui.py`, `static/`, and `scripts/` inside Tauri app resources.
  - Includes macOS `Info.plist` (`NSCameraUsageDescription` + `NSMicrophoneUsageDescription`) for `WKWebView` webcam access.

---

## First-Time Manual Setup (Once in Terminal)

### macOS
1. Install **Python 3.12** (`macOS 64-bit universal2 installer` `.pkg` from [python.org/downloads/macos](https://www.python.org/downloads/macos/)) and run `Install Certificates.command`, **or** `brew install python@3.12`.
2. Set up the shared Modal virtualenv & sign in:
   ```bash
   python3.12 -m venv ~/.loxi-edit/venv
   source ~/.loxi-edit/venv/bin/activate
   pip install --upgrade pip modal
   modal token new
   ```
   *(Or run `./scripts/setup-macos.sh` from the repo to also pre-download weights.)*

### Windows (PowerShell)
```powershell
python -m venv $HOME\.loxi-edit\venv
& $HOME\.loxi-edit\venv\Scripts\python.exe -m pip install --upgrade pip modal
& $HOME\.loxi-edit\venv\Scripts\python.exe -u -m modal token new
```
*(Or run `.\scripts\setup-windows.ps1` from the repo.)*

---

## Building the Apple `.pkg` Installer & Windows Installer

### Option 1: Automated Build via GitHub Actions (Recommended from Windows)
Trigger **Actions → Build Miloxi Desktop (macOS .pkg & Windows) → Run workflow** (or push a tag like `v0.1.0`). Download:
- **`Miloxi-Universal.pkg`** (Universal Apple Silicon + Intel macOS installer)
- **`Miloxi-Windows-x64`** (`.exe` / `.msi`)

### Option 2: Build Locally on a Mac
```bash
chmod +x desktop/scripts/build-macos-pkg.sh
./desktop/scripts/build-macos-pkg.sh
# Output: desktop/dist-pkg/Miloxi-Universal.pkg
```
To sign the `.pkg` for Gatekeeper distribution, export `APPLE_INSTALLER_SIGN_IDENTITY="Developer ID Installer: Your Name (TEAMID)"` before running the script.

---

## Using OBS Window Capture
1. Open **Miloxi**, click **Spin Up B200**, upload a half-body white-background reference character, and hold **both hands visible in frame** when clicking **Start Live Character Swap**.
2. **`Miloxi OBS Preview`** launches automatically in the background (frameless, pure video).
3. In **OBS Studio**: **Sources → `+` → Window Capture → select `Miloxi OBS Preview`**.
4. When done streaming, click **Force Stop GPU** (or close Miloxi with **Auto-stop** checked) to immediately halt Modal B200 billing.
