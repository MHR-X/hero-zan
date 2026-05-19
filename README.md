# ⬡ HERO ZAN — Offline AI Assistant
> **fully offline AI assistant** — speaks, listens, and sees. No cloud. No API keys. Just your machine.

---

## 🎬 Demo



<!-- Add your demo video/gif here -->

---

## ✨ What it does

| Feature | Tech |
|---|---|
| 🎤 Speech Recognition | `faster-whisper` (runs locally) |
| 🧠 AI Brain | `Ollama` (local LLM) |
| 🔊 Arabic TTS | `Piper TTS` — natural Arabic voice |
| 👁️ Vision | `Moondream` — describe what the camera sees |
| 🔍 Web Search | DuckDuckGo (optional) |
| 🕐 Time & Date | built-in |
| 💾 Memory | saves conversation history locally |
| 🎨 Animated Face | cartoon face with 11 moods |

**100% offline. Your data never leaves your machine.**

---

## 🚀 Quick Start

### 1. Clone
```bash
git clone https://github.com/MHR-X/hero-zan.git
cd hero-zan
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Ollama
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b        # or any Arabic model
ollama pull moondream          # for vision
```

### 4. Install Piper TTS (Arabic voice)
```bash
# Download piper binary + Arabic voice model
# https://github.com/rhasspy/piper/releases
```

### 5. Run
```bash
python hero_zan_app.py
```

---

## 📦 Requirements

- Python 3.10+
- `faster-whisper`
- `ollama`
- `opencv-python`
- `customtkinter`
- `sounddevice`
- `scipy`
- `numpy`
- Piper TTS binary
- mpv (audio player)

---

## 🗣️ How to use

- **Hold** the 🎤 button → speak in Arabic → release
- Say **"شايف إيه؟"** → it describes what the camera sees
- Say **"ابحث عن..."** → it searches the web
- Say **"كام الساعة؟"** → it tells the time

---

## 🧠 Architecture

```
Your Voice
    ↓
faster-whisper  →  Arabic text
    ↓
Ollama (local LLM)  →  thinks + responds
    ↓
Piper TTS  →  speaks back in Arabic
    ↓
(optional) Moondream  →  sees through camera
```

---

## ⚙️ Config

Edit `Config` class in `hero_zan_app.py`:

```python
CHAT_MODEL   = "your-ollama-model"
WHISPER_SIZE = "Systran/faster-whisper-medium"
CAMERA_INDEX = 0
PIPER_EXE    = "/path/to/piper"
PIPER_MODEL  = "/path/to/ar_JO-kareem-medium.onnx"
```

---

## 📋 Moods

The animated face reacts in real time:

`idle` · `happy` · `thinking` · `talking` · `listening` · `surprised` · `laugh` · `love` · `sleep` · `angry` · `camera`

---

## 🔒 Privacy

- No internet required (except optional web search)
- No API keys
- All models run locally
- Conversation history saved only on your device

---

## 🛠️ Built with

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Ollama](https://ollama.com)
- [Piper TTS](https://github.com/rhasspy/piper)
- [Moondream](https://moondream.ai)
- Python · tkinter · customtkinter

---

## 👤 Author

**MHR-X** — built this from scratch on a laptop, just curiosity and code.

🎬 **See HERO ZAN in action:**

https://github.com/MHR-X/hero-zan/raw/main/lv_0_%D9%A2%D9%A0%D9%A2%D9%A6%D9%A0%D9%A5%D9%A1%D9%A8%D9%A1%D9%A5%D9%A1%D9%A2%D9%A5%D9%A3.mp4

⭐ Star it if you found it useful!
