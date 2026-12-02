import http.client
from contextlib import closing
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playground import PlaygroundServer, field_types, read_form
from metric_toolkit.config import load_config


def form_data(metadata, files=()):
    boundary = "playground-test-boundary"
    chunks = [
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n'
            + json.dumps(metadata)
            + "\r\n"
        ).encode()
    ]
    for name, data in files:
        chunks.extend(
            [
                (
                    f"--{boundary}\r\nContent-Disposition: form-data; "
                    f'name="pdf"; filename="{name}"\r\n'
                    "Content-Type: application/pdf\r\n\r\n"
                ).encode(),
                data,
                b"\r\n",
            ]
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


class PlaygroundTests(unittest.TestCase):
    def test_config_field_types(self):
        types = field_types(load_config())
        self.assertEqual(types["retrieval"]["max_pages"], {"kind": "int", "nullable": True})
        self.assertEqual(types["parsing"]["ocr"], {"kind": "bool", "nullable": False})

    def test_upload_paths_and_duplicates(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            content_type, body = form_data({"mode": "parse"}, [("a/report.pdf", b"PDF")])
            metadata, uploads = read_form(content_type, body, folder)
            self.assertEqual(metadata, {"mode": "parse"})
            self.assertEqual(uploads, 1)
            self.assertEqual((folder / "a/report.pdf").read_bytes(), b"PDF")
            with self.assertRaises(FileExistsError):
                read_form(content_type, body, folder)
            for path in ("../outside.pdf", "/outside.pdf", "C:/outside.pdf"):
                content_type, body = form_data({}, [(path, b"PDF")])
                with self.assertRaises(ValueError):
                    read_form(content_type, body, folder)

    def test_server_rejects_cross_origin_and_wrong_host(self):
        with PlaygroundServer(0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with closing(
                    http.client.HTTPConnection("127.0.0.1", server.server_port)
                ) as connection:
                    connection.request("GET", "/api/config", headers={"Host": "invalid.example"})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 403)
                    response.read()
                    connection.request(
                        "POST",
                        "/api/run",
                        body=b"",
                        headers={
                            "Origin": "https://invalid.example",
                            "X-Playground-Token": server.token,
                        },
                    )
                    response = connection.getresponse()
                    self.assertEqual(response.status, 403)
                    response.read()
            finally:
                server.shutdown()
                thread.join()
