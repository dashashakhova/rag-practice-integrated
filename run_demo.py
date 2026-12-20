"""Local Windows demo on C. The expert runs app.py with their own environment."""
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8000"
OLLAMA = "http://127.0.0.1:11434"


def wait_ready(client, url, seconds, process=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process and process.poll() is not None:
            raise RuntimeError("Процесс завершился. Проверьте сообщения выше.")
        try:
            return client.get(url, timeout=2).raise_for_status().json()
        except httpx.ConnectError:
            time.sleep(.5)
    raise RuntimeError("Истекло время ожидания " + url)


def verify(data):
    if (data.get("corpus") != "Dataset_C" or data.get("documents_indexed") != 8
            or not data.get("index_ready") or data.get("model") != "qwen3:8b"):
        raise RuntimeError("Проверьте порт 8000. Для показа нужны Dataset C, 8 файлов и qwen3:8b.")


def main():
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env")
    if not (ROOT / "Dataset_C/documents").is_dir():
        raise RuntimeError("Распакуйте Dataset_C рядом с run_demo.py.")
    with httpx.Client(trust_env=False, timeout=5) as client:
        try:
            client.get(OLLAMA + "/api/tags").raise_for_status()
        except httpx.ConnectError:
            executable = shutil.which("ollama")
            if not executable:
                raise RuntimeError("Установите Ollama.")
            subprocess.Popen([executable, "serve"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        tags = wait_ready(client, OLLAMA + "/api/tags", 30)
        if not any(m["name"] == "qwen3:8b" for m in tags["models"]):
            raise RuntimeError("Загрузите модель командой ollama pull qwen3:8b")
        try:
            response = client.get(URL + "/health")
        except httpx.ConnectError:
            response = None
        if response is not None:
            verify(response.raise_for_status().json())
            webbrowser.open(URL)
            return
        env = dict(os.environ, HOST="127.0.0.1", PORT="8000",
                   DATA_DIR="./Dataset_C/documents", INDEX_DIR="./index/C",
                   LLM_BASE_URL=OLLAMA + "/v1", LLM_MODEL="qwen3:8b",
                   LLM_API_KEY="", LLM_REASONING_EFFORT="none")
        proc = subprocess.Popen([sys.executable, "app.py"], env=env)
        try:
            wait_ready(client, URL + "/health", 60, proc)
            client.post(URL + "/index", json={}, timeout=60).raise_for_status()
            verify(client.get(URL + "/health").raise_for_status().json())
            print("Сервис готов. Для остановки нажмите Ctrl+C.", URL, flush=True)
            webbrowser.open(URL)
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, httpx.HTTPError, ValueError, KeyError, OSError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        pass
