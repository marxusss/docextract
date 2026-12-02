"""Local browser interface for the existing extraction CLI."""

import argparse
import json
import secrets
import subprocess
import sys
from dataclasses import fields, is_dataclass
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import get_args

from metric_toolkit.config import config_dict, load_config
from metric_toolkit.errors import error_info
from metric_toolkit.endpoints import resolve_endpoint

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "playground"
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def profiles():
    return {
        "defaults": config_dict(load_config()),
        **{
            name: config_dict(load_config(ROOT / "configs" / f"{name}.json"))
            for name in ("generic", "example", "accuracy-first", "agent", "complex-schema")
        },
    }


def field_types(config):
    result = {}
    for item in fields(config):
        value = getattr(config, item.name)
        if is_dataclass(value):
            result[item.name] = field_types(value)
        else:
            args = get_args(item.type)
            kind = next((arg for arg in args if arg is not type(None)), item.type)
            result[item.name] = {
                "kind": getattr(kind, "__name__", "json"),
                "nullable": type(None) in args,
            }
    return result


def read_form(content_type, body, folder):
    if not content_type.startswith("multipart/form-data;"):
        raise ValueError("expected multipart form data")
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart():
        raise ValueError("invalid multipart form")
    metadata = None
    uploads = 0
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        data = part.get_payload(decode=True)
        if name == "metadata" and metadata is None:
            metadata = json.loads(data.decode("utf-8"))
        elif name == "pdf":
            filename = part.get_filename() or ""
            path = PurePosixPath(filename)
            if (
                not filename
                or path.is_absolute()
                or any(p in {".", ".."} or ":" in p or "\\" in p for p in path.parts)
                or path.suffix.lower() != ".pdf"
            ):
                raise ValueError("invalid PDF upload path")
            target = folder.joinpath(*path.parts)
            if not target.resolve().is_relative_to(folder.resolve()):
                raise ValueError("invalid PDF upload path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            uploads += 1
        else:
            raise ValueError("unexpected form field")
    if not isinstance(metadata, dict):
        raise ValueError("missing request metadata")
    return metadata, uploads


def run_extraction(metadata, folder, uploads, workspace):
    local_path = metadata.get("path", "").strip()
    if bool(local_path) == bool(uploads):
        raise ValueError("choose a local PDF path or uploaded PDFs, not both")
    document = Path(local_path).expanduser() if local_path else folder
    config = load_config(overrides=metadata["config"])
    config_path = workspace / "config.json"
    config_path.write_text(json.dumps(config_dict(config)), encoding="utf-8")
    output = workspace / "results.json"
    command = [
        sys.executable,
        str(ROOT / "extract.py"),
        str(document.resolve()),
        "--config",
        str(config_path),
        "--output",
        str(output),
    ]
    mode = metadata.get("mode")
    if mode == "parse":
        command.append("--parse-only")
    elif mode in {"prompt", "schema", "metrics"}:
        resolve_endpoint(config.extraction)
        if config.retrieval.strategy == "text_sweep" or config.evaluation.require_semantic_review:
            resolve_endpoint(config.reviewer)
        if mode != "metrics" and metadata.get("prompt", "").strip():
            command.append("--prompt=" + metadata["prompt"])
        if mode in {"schema", "metrics"}:
            definition = workspace / "definition.json"
            definition.write_text(json.dumps(metadata["definition"]), encoding="utf-8")
            command.extend(["--" + mode, str(definition)])
        if mode == "prompt" and not metadata.get("prompt", "").strip():
            raise ValueError("enter extraction instructions")
        if metadata.get("trace") is True:
            command.append("--trace")
    else:
        raise ValueError("unknown extraction mode")
    started = perf_counter()
    completed = subprocess.run(
        command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
    )
    if not output.is_file():
        raise ValueError(
            f"Extraction exited with code {completed.returncode} before producing results. "
            "Check input paths, configuration and installed dependencies."
        )
    return {
        "exit_code": completed.returncode,
        "elapsed_seconds": perf_counter() - started,
        "config": config_dict(config),
        "result": json.loads(output.read_text(encoding="utf-8")),
    }


class PlaygroundServer(ThreadingHTTPServer):
    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.token = secrets.token_urlsafe(32)
        self.run_lock = Lock()


class Handler(BaseHTTPRequestHandler):
    def send_content(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, value):
        self.send_content(status, json.dumps(value).encode("utf-8"), "application/json")

    def valid_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.valid_host():
            self.send_json(403, {"error": "invalid host"})
        elif self.path == "/api/config":
            self.send_json(
                200,
                {
                    "profiles": profiles(),
                    "fields": field_types(load_config()),
                    "token": self.server.token,
                },
            )
        elif self.path in FILES:
            name, content_type = FILES[self.path]
            self.send_content(200, (ASSETS / name).read_bytes(), content_type)
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if (
            not self.valid_host()
            or self.headers.get("Origin") != self.server.origin
            or not secrets.compare_digest(
                self.headers.get("X-Playground-Token", ""), self.server.token
            )
        ):
            self.send_json(403, {"error": "invalid request origin"})
            return
        if self.path != "/api/run":
            self.send_json(404, {"error": "not found"})
            return
        if not self.server.run_lock.acquire(blocking=False):
            self.send_json(409, {"error": "another playground extraction is running"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("missing request body")
            with TemporaryDirectory(prefix="metric-playground-") as directory:
                workspace = Path(directory)
                folder = workspace / "documents"
                folder.mkdir()
                metadata, uploads = read_form(
                    self.headers.get("Content-Type", ""), self.rfile.read(size), folder
                )
                result = run_extraction(metadata, folder, uploads, workspace)
            self.send_json(200, result)
        except Exception as exc:
            self.send_json(400, {"error": error_info("playground", exc)})
        finally:
            self.server.run_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with PlaygroundServer(args.port) as server:
        print(f"Extraction playground: {server.origin}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
