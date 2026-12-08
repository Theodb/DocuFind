"""Native macOS media helper client (docufind-ocr): concurrent Vision OCR, ImageIO decode, and PDFKit extraction.

Runs as one long-lived process with multiplexed request IDs, so multiple Lookahead threads can decode
HEIC/JPEG images, extract PDF text via PDFKit, and run Vision OCR in parallel across CPU cores while
MLX saturates the Apple Silicon GPU.
"""
from __future__ import annotations

import base64
import itertools
import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any


class TextRecognizer:
    def __init__(self, helper: str | None = None):
        self.helper = helper if helper is not None else os.environ.get("DOCUFIND_OCR_HELPER", "")
        self._process: subprocess.Popen | None = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, list[dict | None]]] = {}
        self._counter = itertools.count(1)
        self._reader: threading.Thread | None = None
        self._caps: set[str] | None = None

    @property
    def available(self) -> bool:
        return bool(self.helper) and os.access(self.helper, os.X_OK)

    def _capabilities(self) -> set[str]:
        if self._caps is not None:
            return self._caps
        if not self.available:
            self._caps = set()
            return self._caps
        try:
            res = subprocess.run(
                [self.helper, "--capabilities"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            data = json.loads(res.stdout.strip()) if res.returncode == 0 and res.stdout.strip() else {}
            caps = data.get("caps") if isinstance(data, dict) else None
            self._caps = set(caps) if isinstance(caps, list) else set()
        except Exception:
            self._caps = set()
        return self._caps

    def _ensure_started(self) -> subprocess.Popen:
        with self._state_lock:
            if self._process is None or self._process.poll() is not None:
                proc = subprocess.Popen(
                    [self.helper],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self._process = proc
                reader = threading.Thread(target=self._read_loop, args=(proc,), name="DocuFind OCR reader", daemon=True)
                self._reader = reader
                reader.start()
            return self._process

    def _read_loop(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if not line:
                    break
                try:
                    reply = json.loads(line)
                except ValueError:
                    continue
                req_id = reply.get("id")
                with self._state_lock:
                    if req_id is not None:
                        waiter = self._pending.pop(str(req_id), None)
                    elif self._pending:
                        # Backward compatibility with helpers that don't echo "id"
                        first_key = next(iter(self._pending))
                        waiter = self._pending.pop(first_key)
                    else:
                        waiter = None
                if waiter is not None:
                    event, box = waiter
                    box[0] = reply
                    event.set()
        finally:
            with self._state_lock:
                if self._process is proc:
                    self._process = None
                waiters = list(self._pending.values())
                self._pending.clear()
            for stream in (proc.stdin, proc.stdout):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                proc.wait(timeout=1)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except Exception:
                    pass
            for event, _ in waiters:
                event.set()

    def _ask_raw(self, request: dict) -> dict | None:
        if not self.available:
            return None
        for _ in range(2):
            proc = self._ensure_started()
            req_id = str(next(self._counter))
            payload = {**request, "id": req_id}
            event = threading.Event()
            box: list[dict | None] = [None]
            with self._state_lock:
                self._pending[req_id] = (event, box)
            try:
                with self._write_lock:
                    assert proc.stdin is not None
                    proc.stdin.write(json.dumps(payload) + "\n")
                    proc.stdin.flush()
            except (BrokenPipeError, OSError):
                with self._state_lock:
                    self._pending.pop(req_id, None)
                self._close_process()
                continue
            event.wait(timeout=120.0)
            if box[0] is not None:
                return box[0]
            with self._state_lock:
                self._pending.pop(req_id, None)
            self._close_process()
        return None

    def image_text(self, path: Path) -> str:
        reply = self._ask_raw({"kind": "image", "path": str(path)})
        return (reply.get("text") or "") if reply else ""

    def image_prepare(self, path: Path, width: int | None = None, height: int | None = None,
                      max_side: int = 768, ocr: bool = True) -> dict[str, Any] | None:
        """Hardware ImageIO decode + resize + smart Vision OCR in one call. Returns None if helper lacks capability."""
        if "image_prepare" not in self._capabilities():
            return None
        req: dict[str, Any] = {"kind": "image_prepare", "path": str(path), "maxSide": max_side, "ocr": ocr}
        if width and height:
            req["width"] = int(width)
            req["height"] = int(height)
        reply = self._ask_raw(req)
        if not reply or reply.get("error") or not reply.get("rgb"):
            return None
        try:
            rgb_bytes = base64.b64decode(reply["rgb"])
            w, h = int(reply["width"]), int(reply["height"])
            if len(rgb_bytes) != w * h * 3:
                return None
            return {
                "orig_width": int(reply.get("origWidth") or w),
                "orig_height": int(reply.get("origHeight") or h),
                "width": w,
                "height": h,
                "rgb": rgb_bytes,
                "text": reply.get("text") or "",
            }
        except Exception:
            return None

    def pdf_page_text(self, path: Path, page: int) -> str:
        """Text of a 1-based PDF page, read from its rendered image."""
        reply = self._ask_raw({"kind": "pdf", "path": str(path), "page": page})
        return (reply.get("text") or "") if reply else ""

    def pdf_extract(self, path: Path) -> tuple[list[str] | None, str | None]:
        """Native PDFKit full-PDF text + concurrent scanned-page OCR. Returns (pages, error)."""
        if "pdf_extract" not in self._capabilities():
            return None, None
        reply = self._ask_raw({"kind": "pdf_extract", "path": str(path)})
        if reply is None:
            return None, None
        if reply.get("error"):
            return None, str(reply["error"])
        pages = reply.get("pages")
        if isinstance(pages, list):
            return pages, None
        return None, None

    def _close_process(self) -> None:
        with self._state_lock:
            process, self._process = self._process, None
        if process is not None:
            try:
                if process.stdin:
                    process.stdin.close()
                process.wait(timeout=2)
                if process.stdout:
                    process.stdout.close()
            except Exception:
                process.kill()

    def close(self) -> None:
        self._close_process()


recognizer = TextRecognizer()
