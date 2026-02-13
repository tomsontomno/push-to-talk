# PushToTalk

A Linux system tray application that records your voice, sends it to Google Cloud's Chirp 3 speech-to-text model, and pastes the transcription into your clipboard. Press to talk, release to transcribe.

## How It Works

1. Press the global hotkey (default: `Ctrl+Shift+Z`)
2. An on-screen overlay appears, showing recording duration
3. Press the hotkey again to stop
4. Audio is sped up (configurable, default 2x), chunked, and sent to the Chirp 3 API
5. The transcription is copied to your clipboard

Recording is continuous-to-disk, so audio is never lost even if the process crashes mid-recording.

## Features

- **System tray** with color-coded state indicator (green/red/yellow)
- **On-screen overlay** showing recording timer, processing status, and result
- **Click-through overlay** that does not interfere with your other windows
- **Configurable overlay position** (top-left, top-center, top-right, bottom-left, etc.)
- **Audio speed-up** (1x to 3x) to reduce API costs and latency
- **Silence-aware chunking** so words are never cut mid-sentence
- **Parallel transcription** of multiple chunks for speed
- **Automatic retries** with exponential backoff on API failures
- **Failed job persistence** so you can retry transcriptions that failed due to transient errors
- **Global hotkey** via evdev, works on both X11 and Wayland
- **Wayland clipboard support** via `wl-copy` with `xclip`/`xsel` fallbacks
- **Settings window** with speed slider, overlay position picker, and status display

## Requirements

- Python 3.10+
- Linux with GTK 3 and a system tray (e.g., GNOME with AppIndicator extension, KDE, XFCE)
- A Google Cloud project with the Speech-to-Text V2 API enabled
- A service account key with Speech-to-Text permissions

### System Dependencies

```bash
# GTK 3 and AppIndicator
sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-ayatanaappindicator3-0.1

# Clipboard (at least one)
sudo apt install wl-clipboard   # Wayland
sudo apt install xclip          # X11

# Audio input
sudo apt install libportaudio2

# evdev hotkey (add yourself to the input group)
sudo usermod -aG input $USER
# Log out and back in for group changes to take effect
```

## Setup

```bash
# Clone
git clone https://github.com/tomsontomno/push-to-talk.git
cd push-to-talk

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your Google Cloud project ID and service account key path
```

### .env Configuration

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GOOGLE_CLOUD_PROJECT` | Yes | | Your GCP project ID |
| `GOOGLE_APPLICATION_CREDENTIALS` | Yes | | Path to your service account JSON key |
| `PTT_REGION` | No | `eu` | API region (`eu`, `us`, etc.) |
| `PTT_SPEED` | No | `2.0` | Audio speed multiplier (1.0 to 3.0) |
| `PTT_HOTKEY` | No | `<ctrl>+<shift>+z` | Global hotkey combination |
| `PTT_LANGUAGE_CODES` | No | `auto` | Comma-separated language codes, or `auto` |
| `PTT_RECORDINGS_DIR` | No | `~/.pushtotalk/recordings` | Where recordings are saved |

## Usage

### Run directly

```bash
source .venv/bin/activate
python run.py
```

### Run as a systemd user service

```bash
# Edit pushtotalk.service to match your install path, then:
cp pushtotalk.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now pushtotalk

# Check status
systemctl --user status pushtotalk

# View logs
journalctl --user -u pushtotalk -f
```

## Architecture

```
pushtotalk/
  __init__.py          # Package metadata
  main.py              # Entry point, logging setup, GTK main loop
  config.py            # .env loader and typed config container
  app.py               # Application controller and state machine
  recorder.py          # Audio capture with continuous disk-save
  audio_processor.py   # Speed-up and silence-aware chunking
  transcriber.py       # Chirp 3 API calls with parallel processing
  clipboard.py         # Wayland/X11 clipboard abstraction
  overlay.py           # Transparent on-screen status overlay (GTK)
  settings_window.py   # Settings UI with speed slider and position picker
  tray.py              # System tray icon with AppIndicator
  hotkey.py            # Global hotkey via evdev
  prefs.py             # JSON-backed user preferences
  retry_manager.py     # Failed transcription persistence and retry
```

The application uses a dual-flag state machine (`is_recording` / `transcription_active`) instead of a single enum, which allows recording to start while a previous transcription is still in-flight.

All UI updates from timer callbacks use direct method calls instead of `GLib.idle_add` to avoid priority starvation in the GTK main loop. Thread-safe wrappers (via `GLib.idle_add`) are available for calls originating from background threads.

## License

MIT
