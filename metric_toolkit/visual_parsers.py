"""Isolated opt-in local PDF parser workers using upstream inference APIs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def _local_path(value, name, *, directory=False):
    if not value:
        raise ValueError(f"configure {name}")
    path = Path(value)
    if not path.is_absolute() or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{name} must be an existing absolute local path")
    return path


def _page_count(path):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(path) as document:
        return len(document)


def _validate_output(pages, count):
    expected = {str(number) for number in range(1, count + 1)}
    if (
        not isinstance(pages, dict)
        or set(pages) != expected
        or any(not isinstance(text, str) for text in pages.values())
    ):
        raise RuntimeError("visual parser did not return exactly one text per physical page")
    return pages


def parse_visual_pdf(path, config):
    python = _local_path(config.visual_python, "visual_python")
    _local_path(config.visual_model_dir, "visual_model_dir", directory=True)
    if not config.visual_revision:
        raise ValueError("configure visual_revision for the verified local snapshot")
    if config.backend == "paddleocr":
        _local_path(config.visual_layout_dir, "visual_layout_dir", directory=True)
    with TemporaryDirectory() as directory:
        settings = Path(directory) / "settings.json"
        output = Path(directory) / "pages.json"
        settings.write_text(json.dumps(asdict(config)), encoding="utf-8")
        subprocess.run(
            [
                str(python),
                str(Path(__file__).resolve()),
                str(Path(path).resolve()),
                str(settings),
                str(output),
            ],
            check=True,
        )
        pages = json.loads(output.read_text(encoding="utf-8"))
    return _validate_output(pages, _page_count(path))


def paddle_pages(path, settings):
    from paddleocr import PaddleOCRVL

    pipeline = PaddleOCRVL(
        pipeline_version="v1.6",
        device="gpu:0" if settings["device"] == "cuda" else "cpu",
        vl_rec_model_dir=settings["visual_model_dir"],
        layout_detection_model_dir=settings["visual_layout_dir"],
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_layout_detection=True,
    )
    pages = {}
    for result in pipeline.predict(str(path)):
        index = result.json["res"]["page_index"]
        if type(index) is not int or index < 0 or str(index + 1) in pages:
            raise RuntimeError("invalid or duplicate PaddleOCR PDF page index")
        pages[str(index + 1)] = result.markdown["markdown_texts"]
    return pages


def nemotron_pages(path, settings):
    import pypdfium2 as pdfium
    import torch
    from transformers import AutoModel, AutoProcessor, GenerationConfig

    model_dir = settings["visual_model_dir"]
    sys.path.insert(0, model_dir)
    from nemotron_parse.inference import DocumentParser, TransformersBackend

    device = settings["device"]
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True, dtype=dtype
    )
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True
    )
    generation = GenerationConfig.from_pretrained(model_dir, local_files_only=True)
    backend = TransformersBackend(model, processor, generation_config=generation)
    pages = {}
    with DocumentParser(backend=backend) as parser, pdfium.PdfDocument(path) as document:
        for index in range(len(document)):
            page = document[index]
            try:
                bitmap = page.render(scale=(settings["visual_dpi"] or 150) / 72)
                try:
                    image = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page.close()
            with image:
                result = parser.parse(image)
            if result.get("complete") is False:
                raise RuntimeError("incomplete Nemotron page generation")
            pages[str(index + 1)] = result["markdown"]
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    adapters = {"paddleocr": paddle_pages, "nemotron": nemotron_pages}
    pages = adapters[settings["backend"]](args.pdf, settings)
    _validate_output(pages, _page_count(args.pdf))
    args.output.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
