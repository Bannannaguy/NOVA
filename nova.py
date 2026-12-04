"""NOVA - a local, sci-fi flavoured AI assistant powered by Ollama.

Run (recommended):
    start_nova.bat

Or:
    .venv\\Scripts\\python nova.py

The base app uses only the Python standard library. Optional local voice
features use faster-whisper (speech recognition) and Piper (text to speech)
when those packages are installed in the active Python environment.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import mimetypes
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
VOICES_DIR = ROOT / "voices"
DEFAULT_PORT = 7777

MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_IMAGE_CHARS = 12 * 1024 * 1024
MAX_IMAGES_PER_MESSAGE = 4
MAX_IMAGES_PER_REQUEST = 16
MAX_STT_BYTES = 30 * 1024 * 1024
MAX_TTS_CHARS = 6_000
UPSTREAM_TIMEOUT = 300

WHISPER_MODEL_NAME = os.environ.get("NOVA_WHISPER_MODEL", "base.en")
PIPER_VOICE_NAME = os.environ.get("NOVA_PIPER_VOICE", "en_US-lessac-medium")

WHISPER_AVAILABLE = importlib.util.find_spec("faster_whisper") is not None
PIPER_AVAILABLE = (
    importlib.util.find_spec("piper_tts") is not None
    or importlib.util.find_spec("piper") is not None
)

DEFAULT_SYSTEM_PROMPT = (
    "You are NOVA, an advanced AI assistant running locally on the user's machine "
    "through Ollama. You are highly capable, precise, and calm. Your tone may carry "
    "a subtle futuristic flavour, but clarity always comes first. Be genuinely useful: "
    "answer directly, explain your reasoning when it helps, and use Markdown for "
    "structure and code. When images are supplied, inspect them carefully before answering. "
    "Never claim to have capabilities or access that you do not have."
)

MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}

# Lazy-loaded model handles and locks. Loading is deferred until first use so the
# server starts instantly and works even when the optional voice stack is absent.
_whisper_model = None
_whisper_lock = threading.Lock()
_piper_voice = None
_piper_lock = threading.Lock()
_model_capability_cache: dict[str, tuple[float, list[str]]] = {}
_capability_lock = threading.Lock()
MODEL_CAPABILITY_TTL = 300


def ollama_base_url() -> str:
    """Return a normalised base URL for the local Ollama API."""
    raw = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    return raw.rstrip("/")


def fetch_model_capabilities(model: str, timeout: float = 2.0) -> list[str]:
    """Ask Ollama which modalities a model supports. Cached and failure-safe."""
    now = time.time()
    with _capability_lock:
        cached = _model_capability_cache.get(model)
        if cached and now - cached[0] < MODEL_CAPABILITY_TTL:
            return list(cached[1])

    request = urllib.request.Request(
        f"{ollama_base_url()}/api/show",
        data=json.dumps({"model": model}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    capabilities: list[str] = []
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        raw_capabilities = payload.get("capabilities", [])
        if isinstance(raw_capabilities, list):
            capabilities = [str(item) for item in raw_capabilities]
    except Exception:  # noqa: BLE001 - absence of capability info is non-fatal
        capabilities = []

    with _capability_lock:
        _model_capability_cache[model] = (now, capabilities)
    return capabilities


def fetch_ollama_models(timeout: float = 3.0) -> tuple[bool, list[dict], str | None]:
    """Fetch model metadata and capabilities from Ollama. Never raises."""
    url = f"{ollama_base_url()}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.load(response)
    except Exception as exc:  # noqa: BLE001 - surfaced as a friendly status
        return False, [], str(exc)

    models = []
    for item in payload.get("models", []):
        details = item.get("details") or {}
        name = item.get("name")
        if not name:
            continue
        capabilities = fetch_model_capabilities(name)
        models.append(
            {
                "name": name,
                "size": item.get("size", 0),
                "family": details.get("family", ""),
                "parameters": details.get("parameter_size", ""),
                "quantization": details.get("quantization_level", ""),
                "modified_at": item.get("modified_at", ""),
                "capabilities": capabilities,
                "vision": "vision" in capabilities,
            }
        )
    return True, models, None


def find_piper_voice(name: str | None = None) -> Path | None:
    """Find a local Piper .onnx voice, preferring the configured voice."""
    if not VOICES_DIR.is_dir():
        return None
    candidates = []
    if name:
        candidates.append(VOICES_DIR / f"{name}.onnx")
        candidates.append(VOICES_DIR / name)
    candidates.extend(sorted(VOICES_DIR.glob("*.onnx")))
    for candidate in candidates:
        if candidate.is_file() and candidate.with_suffix(".onnx.json").is_file():
            return candidate
    return None


def list_piper_voices() -> list[str]:
    if not VOICES_DIR.is_dir():
        return []
    return sorted(
        path.stem
        for path in VOICES_DIR.glob("*.onnx")
        if path.with_suffix(".onnx.json").is_file()
    )


def load_whisper_model():
    """Load the faster-whisper model lazily, raising a useful error if absent."""
    global _whisper_model
    if not WHISPER_AVAILABLE:
        raise RuntimeError(
            "faster-whisper is not installed in this Python environment. "
            "Run setup_voice.bat (or pip install -r requirements.txt)."
        )
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
    return _whisper_model


def load_piper_voice():
    """Load the selected Piper voice lazily."""
    global _piper_voice
    if not PIPER_AVAILABLE:
        raise RuntimeError(
            "Piper TTS is not installed in this Python environment. "
            "Run setup_voice.bat (or pip install -r requirements.txt)."
        )
    if _piper_voice is None:
        voice_path = find_piper_voice(PIPER_VOICE_NAME)
        if not voice_path:
            raise RuntimeError(
                f"No Piper voice found in {VOICES_DIR}. Run setup_voice.bat to download one."
            )
        try:
            from piper_tts import PiperVoice
        except ImportError:
            from piper import PiperVoice

        _piper_voice = PiperVoice.load(str(voice_path))
    return _piper_voice


def voice_status() -> dict:
    voice_path = find_piper_voice(PIPER_VOICE_NAME)
    return {
        "stt": {
            "available": WHISPER_AVAILABLE,
            "engine": "faster-whisper",
            "model": WHISPER_MODEL_NAME,
            "loaded": _whisper_model is not None,
            "hint": None
            if WHISPER_AVAILABLE
            else "Install faster-whisper with setup_voice.bat.",
        },
        "tts": {
            "available": bool(PIPER_AVAILABLE and voice_path),
            "engine": "Piper",
            "voice": voice_path.stem if voice_path else PIPER_VOICE_NAME,
            "voices": list_piper_voices(),
            "loaded": _piper_voice is not None,
            "hint": None
            if PIPER_AVAILABLE and voice_path
            else "Install piper-tts and a voice with setup_voice.bat.",
        },
        "browser_fallback": True,
    }


def transcribe_audio(data: bytes, content_type: str) -> dict:
    """Transcribe a browser audio blob with faster-whisper."""
    content_type = (content_type or "").lower()
    if "ogg" in content_type:
        suffix = ".ogg"
    elif "mp4" in content_type or "m4a" in content_type:
        suffix = ".m4a"
    elif "wav" in content_type:
        suffix = ".wav"
    elif "mpeg" in content_type or "mp3" in content_type:
        suffix = ".mp3"
    else:
        suffix = ".webm"

    handle = tempfile.NamedTemporaryFile(prefix="nova-stt-", suffix=suffix, delete=False)
    temp_path = Path(handle.name)
    try:
        handle.write(data)
        handle.close()
        with _whisper_lock:
            model = load_whisper_model()
            segments, info = model.transcribe(
                str(temp_path),
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        return {
            "text": text[:12_000],
            "language": getattr(info, "language", None),
            "language_probability": round(float(getattr(info, "language_probability", 0)), 3),
            "duration": round(float(getattr(info, "duration", 0)), 2),
            "engine": "faster-whisper",
            "model": WHISPER_MODEL_NAME,
        }
    finally:
        try:
            handle.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def synthesize_speech(text: str) -> bytes:
    """Generate a WAV with Piper and return its bytes."""
    with _piper_lock:
        voice = load_piper_voice()
        try:
            from piper_tts import SynthesisConfig
        except ImportError:
            from piper import SynthesisConfig

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(
                text,
                wav_file,
                SynthesisConfig(
                    length_scale=0.98,
                    noise_scale=0.667,
                    noise_w_scale=0.8,
                    sentence_silence=0.06,
                ),
            )
        return buffer.getvalue()


def clean_base64_image(value: object) -> str | None:
    """Validate and normalise a base64 image payload from the browser."""
    if not isinstance(value, str) or not value:
        return None
    text = value.strip()
    if text.startswith("data:"):
        comma = text.find(",")
        if comma == -1:
            return None
        text = text[comma + 1 :]
    text = re.sub(r"\s+", "", text)
    if not text or len(text) > MAX_IMAGE_CHARS:
        return None
    if len(text) % 4 != 0 or not re.fullmatch(r"[A-Za-z0-9+/=]+", text):
        return None
    try:
        base64.b64decode(text, validate=True)
    except Exception:  # noqa: BLE001
        return None
    return text


def human_size(size: int) -> str:
    """Format a byte count compactly."""
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit not in ("B", "KB") else f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #
class NovaHandler(BaseHTTPRequestHandler):
    server_version = "NOVA/1.1"
    protocol_version = "HTTP/1.1"

    # ---------------------------- utilities -------------------------------- #
    def log_message(self, fmt: str, *args) -> None:
        # Keep the console calm; only log meaningful requests.
        path = urlparse(self.path).path
        if not path.startswith("/static/") and path != "/favicon.ico":
            sys.stdout.write(f"  [{self.log_date_time_string()}] {fmt % args}\n")
            sys.stdout.flush()

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/octet-stream",
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                self.close_connection = True

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict:
        raw = self._read_raw_body(MAX_REQUEST_BYTES)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body is not valid JSON") from exc

        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        return payload

    def _read_raw_body(self, maximum: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc

        if length <= 0:
            raise ValueError("Empty request body")
        if length > maximum:
            raise ValueError("Request body too large")

        return self.rfile.read(length)

    def _serve_static(self, relative: str) -> None:
        if not relative:
            relative = "index.html"

        safe_name = unquote(relative).lstrip("/")
        file_path = (STATIC_DIR / safe_name).resolve()

        # Keep every request inside the static directory.
        try:
            file_path.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
            return

        if not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return

        content_type = MIME_OVERRIDES.get(file_path.suffix.lower())
        if not content_type:
            content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"

        try:
            body = file_path.read_bytes()
        except OSError:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Unable to read file"})
            return

        self._send_bytes(HTTPStatus.OK, body, content_type, cache="no-cache")

    # ----------------------------- routing --------------------------------- #
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
        elif path == "/api/models":
            self._handle_models()
        elif path == "/api/voice":
            self._send_json(HTTPStatus.OK, voice_status())
        elif path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "NOVA",
                    "python": sys.version.split()[0],
                    "platform": sys.platform,
                    "ollama": ollama_base_url(),
                    "vision": True,
                    "voice": voice_status(),
                },
            )
        elif path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        if path == "/api/chat":
            self._handle_chat()
        elif path == "/api/stt":
            self._handle_stt()
        elif path == "/api/tts":
            self._handle_tts()
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

    # ----------------------------- endpoints ------------------------------- #
    def _handle_models(self) -> None:
        online, models, error = fetch_ollama_models()
        self._send_json(
            HTTPStatus.OK,
            {
                "online": online,
                "models": models,
                "ollama": ollama_base_url(),
                "error": error,
            },
        )

    def _handle_stt(self) -> None:
        if not WHISPER_AVAILABLE:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "error": (
                        "faster-whisper is not installed. Run setup_voice.bat or "
                        "pip install -r requirements.txt."
                    )
                },
            )
            return

        try:
            audio = self._read_raw_body(MAX_STT_BYTES)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            result = transcribe_audio(audio, self.headers.get("Content-Type", ""))
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Transcription failed: {exc}"},
            )
            return

        self._send_json(HTTPStatus.OK, result)

    def _handle_tts(self) -> None:
        if not PIPER_AVAILABLE:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "error": (
                        "Piper TTS is not installed. Run setup_voice.bat or "
                        "pip install -r requirements.txt."
                    )
                },
            )
            return
        if not find_piper_voice(PIPER_VOICE_NAME):
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "No Piper voice found. Run setup_voice.bat to download one."},
            )
            return

        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No text supplied"})
            return
        text = text.strip()[:MAX_TTS_CHARS]

        try:
            audio = synthesize_speech(text)
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Piper synthesis failed: {exc}"},
            )
            return

        self._send_bytes(HTTPStatus.OK, audio, "audio/wav", cache="no-store")

    def _handle_chat(self) -> None:
        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        model = payload.get("model")
        messages = payload.get("messages")
        temperature = payload.get("temperature", 0.7)

        if not isinstance(model, str) or not model.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "A model name is required"})
            return
        if not isinstance(messages, list) or not messages:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "A non-empty message list is required"})
            return

        clean_messages: list[dict] = []
        total_images = 0

        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                continue

            content = content.strip()

            images: list[str] = []
            if role == "user":
                raw_images = message.get("images")
                if isinstance(raw_images, list):
                    for raw_image in raw_images[:MAX_IMAGES_PER_MESSAGE]:
                        cleaned = clean_base64_image(raw_image)
                        if cleaned:
                            images.append(cleaned)
                            total_images += 1
                            if total_images >= MAX_IMAGES_PER_REQUEST:
                                break

            if not content and not images:
                continue
            if images and not content:
                content = "Describe the attached image."

            item: dict = {"role": role, "content": content[:120_000]}
            if images:
                item["images"] = images
            clean_messages.append(item)

            if total_images >= MAX_IMAGES_PER_REQUEST:
                break

        if not any(message["role"] == "user" for message in clean_messages):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "At least one user message is required"})
            return

        if not any(message["role"] == "system" for message in clean_messages):
            clean_messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

        if total_images:
            capabilities = fetch_model_capabilities(model.strip())
            if capabilities and "vision" not in capabilities:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": (
                            f"{model.strip()} does not support image input. "
                            "Choose a vision model such as gemma3:4b."
                        )
                    },
                )
                return

        try:
            temperature = min(1.5, max(0.0, float(temperature)))
        except (TypeError, ValueError):
            temperature = 0.7

        upstream_payload = {
            "model": model.strip(),
            "messages": clean_messages,
            "stream": True,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "num_ctx": 8192,
            },
        }

        request = urllib.request.Request(
            f"{ollama_base_url()}/api/chat",
            data=json.dumps(upstream_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )

        try:
            upstream = urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                raw = exc.read()
                parsed = json.loads(raw.decode("utf-8", errors="replace"))
                detail = parsed.get("error", "") if isinstance(parsed, dict) else ""
            except Exception:  # noqa: BLE001
                detail = ""
            message = detail or f"Ollama returned HTTP {exc.code}"
            self._send_json(
                HTTPStatus.BAD_GATEWAY if exc.code >= 500 else exc.code,
                {"error": message},
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "error": (
                        "Ollama is unreachable. Start Ollama, then retry the link. "
                        f"({exc.__class__.__name__})"
                    )
                },
            )
            return

        # Stream Ollama's NDJSON response straight through to the browser.
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        try:
            for line in upstream:
                if not line:
                    continue
                try:
                    self.wfile.write(line if line.endswith(b"\n") else line + b"\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
        except Exception as exc:  # noqa: BLE001
            try:
                error_line = json.dumps({"error": f"Neural link interrupted: {exc}"})
                self.wfile.write((error_line + "\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        finally:
            try:
                upstream.close()
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------- #
# Server bootstrap
# --------------------------------------------------------------------------- #
class NovaServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
        """Stay quiet when a browser closes a tab or cancels a request."""
        error = sys.exc_info()[1]
        if isinstance(
            error,
            (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, TimeoutError),
        ):
            return
        super().handle_error(request, client_address)


def bind_server(host: str, preferred_port: int) -> NovaServer:
    """Bind to the preferred port, or the next available one."""
    last_error: OSError | None = None
    for port in range(preferred_port, preferred_port + 25):
        try:
            return NovaServer((host, port), NovaHandler)
        except OSError as exc:
            last_error = exc
            if exc.errno not in (48, 98, 10048):  # address already in use
                raise
    if last_error:
        raise last_error
    raise OSError("No available port")


def print_banner(port: int, host: str) -> None:
    online, models, _error = fetch_ollama_models(timeout=1.5)
    if online:
        model_names = ", ".join(model["name"] for model in models[:4]) or "none installed"
        if len(models) > 4:
            model_names += f", +{len(models) - 4} more"
        ollama_line = f"ONLINE  //  {len(models)} model(s): {model_names}"
    else:
        ollama_line = "OFFLINE // start Ollama, then refresh the model list"

    voice_path = find_piper_voice(PIPER_VOICE_NAME)
    stt_line = f"faster-whisper {WHISPER_MODEL_NAME}" if WHISPER_AVAILABLE else "unavailable"
    tts_line = f"Piper {voice_path.stem}" if voice_path and PIPER_AVAILABLE else "unavailable"

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    line = "-" * 70
    print()
    print(line)
    print("   N O V A   //   LOCAL NEURAL INTERFACE")
    print(line)
    print(f"   Ollama  : {ollama_line}")
    print(f"   Uplink  : http://{display_host}:{port}")
    print(f"   Vision  : image input enabled per model // gemma3 supports it")
    print(f"   Listen  : {stt_line}")
    print(f"   Speak   : {tts_line}")
    print("   Privacy : all inference stays on this machine")
    print(line)
    print("   Press Ctrl+C to sever the link.")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NOVA - a local sci-fi AI assistant powered by Ollama."
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("NOVA_PORT", DEFAULT_PORT)))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args()

    if not STATIC_DIR.is_dir():
        print(f"ERROR: UI assets not found at {STATIC_DIR}", file=sys.stderr)
        return 1

    try:
        server = bind_server(args.host, args.port)
    except OSError as exc:
        print(f"ERROR: could not bind the local server: {exc}", file=sys.stderr)
        return 1

    port = server.server_address[1]
    print_banner(port, args.host)

    if not args.no_browser:
        display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        url = f"http://{display_host}:{port}"
        threading.Timer(0.65, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.35)
    except KeyboardInterrupt:
        print("\n  Link severed. Goodbye.\n")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
