"""Verify the browser playground with a real PDF and a deterministic test endpoint."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import expect, sync_playwright
from reportlab.pdfgen.canvas import Canvas

from playground import PlaygroundServer


class ModelHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        assert self.path == "/v1/chat/completions"
        candidate = {
            "status": "extracted",
            "value": "USD 50",
            "evidence": [{"page": "1", "quote": "Debt USD 50", "path": ""}],
        }
        response = json.dumps(
            {"choices": [{"message": {"content": json.dumps(candidate)}, "finish_reason": "stop"}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def main():
    with (
        TemporaryDirectory() as directory,
        PlaygroundServer(0) as server,
        ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler) as model,
    ):
        pdf = Path(directory) / "report.pdf"
        canvas = Canvas(str(pdf))
        canvas.drawString(70, 700, "Debt USD 50")
        canvas.save()
        threads = [Thread(target=service.serve_forever, daemon=True) for service in (server, model)]
        for thread in threads:
            thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(server.origin)
                expect(page.locator("#run")).to_be_enabled()
                assert (
                    page.locator("html").evaluate("(el) => getComputedStyle(el).colorScheme")
                    == "dark"
                )
                modes = page.locator("#quick [data-config-path='retrieval.strategy'] option")
                assert modes.count() == 8
                assert page.locator("#quick [data-config-path]").count() == 3
                expect(page.locator("[data-settings-group='retrieval']")).not_to_have_attribute(
                    "open", ""
                )
                expect(page.locator("[data-settings-group='inference'] input").first).to_be_hidden()
                page.locator("#profile").select_option("defaults")
                page.locator("#files").set_input_files(str(pdf))
                page.get_by_role("button", name="Parse only", exact=True).click()
                page.locator("#run").click()
                expect(page.locator("#status")).to_have_text("Extraction completed.", timeout=60000)
                assert "Debt USD 50" in page.locator("#result-content").inner_text()
                page.get_by_role("button", name="Prompt", exact=True).click()
                page.locator("#prompt").fill("Find the reported debt amount.")
                page.locator("#quick [data-config-path='retrieval.strategy']").select_option(
                    "all_pages"
                )
                expect(page.locator("[data-settings-group='embedding']")).to_be_hidden()
                page.locator("[data-settings-group='inference'] > summary").click()
                page.locator("[data-config-path='extraction.model']").fill("test-model")
                endpoint = page.locator("[data-config-path='extraction.base_url']")
                endpoint.fill(f"http://127.0.0.1:{model.server_port}/v1")
                endpoint.press("Tab")
                page.locator("#advanced > summary").click()
                page.locator("#trace").check()
                page.locator("#run").click()
                expect(page.locator("#status")).to_have_text("Extraction completed.", timeout=60000)
                assert "extracted" in page.locator("#result-content").inner_text().lower()
                assert "USD 50" in page.locator("#result-content").inner_text()
                page.get_by_role("button", name="Evidence", exact=True).click()
                assert "Debt USD 50" in page.locator("#result-content").inner_text()
                page.get_by_role("button", name="Retrieval", exact=True).click()
                assert "pages searched" in page.locator("#result-content").inner_text()
                page.get_by_role("button", name="Model exchanges", exact=True).click()
                assert "model trace" in page.locator("#result-content").inner_text()
                for width in (1440, 390):
                    page.set_viewport_size({"width": width, "height": 900})
                    assert page.evaluate(
                        "document.documentElement.scrollWidth <= window.innerWidth"
                    )
                assert not errors, errors
                browser.close()
        finally:
            for service in (server, model):
                service.shutdown()
            for thread in threads:
                thread.join()
    print("Playground browser verification passed.")


if __name__ == "__main__":
    main()
