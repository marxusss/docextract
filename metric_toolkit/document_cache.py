"""Content-addressed parsed-page cache. No network or machine-specific defaults."""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import validate_pages

CACHE_FORMAT = 3


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _digest(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _page_digest(pages):
    return sha256(json.dumps(pages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cached_pages(path, config, load, *, subset=None):
    return _cached_document(path, config, load, subset=subset)


def cached_structure(path, config, load):
    return _cached_document(path, config, load, structured=True)


def _cached_document(path, config, load, *, subset=None, structured=False):
    if not config.cache_directory:
        return load()
    settings = asdict(config)
    settings.pop("cache_directory")
    settings.pop("full_parse_limit")
    for name in tuple(settings):
        if name.startswith("visual_"):
            settings.pop(name)
    packages = ["pypdf", "pypdfium2"]
    if config.backend == "docling" or config.ocr_fallback:
        packages.extend(["docling", "docling-core", "docling-ibm-models", "docling-parse"])
    identity = {
        "format": CACHE_FORMAT,
        "source": _digest(path),
        "settings": settings,
        "versions": {package: _version(package) for package in packages},
        "subset": None if subset is None else sorted(map(int, subset)),
    }
    if structured:
        identity["structured"] = True
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(config.cache_directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (key + ".json")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if data["identity"] != identity:
            raise ValueError("cache identity mismatch")
        pages = data["pages"]
        validate_pages(pages)
        if data["page_digest"] != _page_digest(pages):
            raise ValueError("cache page digest mismatch")
        if subset is not None and set(pages) != set(map(str, subset)):
            raise ValueError("cache page mismatch")
        if subset is None and set(pages) != {str(i + 1) for i in range(len(pages))}:
            raise ValueError("cache page mismatch")
        if structured:
            structure = data["structure"]
            if not isinstance(structure, dict) or data["structure_digest"] != _page_digest(
                structure
            ):
                raise ValueError("cache structure digest mismatch")
            return pages, structure
        return pages
    except (OSError, ValueError, KeyError, TypeError):
        pass
    loaded = load()
    pages, structure = loaded if structured else (loaded, None)
    validate_pages(pages)
    if structured and not isinstance(structure, dict):
        raise ValueError("parsed structure must be a mapping")
    if subset is not None and set(pages) != set(map(str, subset)):
        raise ValueError("parsed subset page mismatch")
    if subset is None and set(pages) != {str(i + 1) for i in range(len(pages))}:
        raise ValueError("parsed full document page mismatch")
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            data = {"identity": identity, "pages": pages, "page_digest": _page_digest(pages)}
            if structured:
                data.update(structure=structure, structure_digest=_page_digest(structure))
            json.dump(data, stream, ensure_ascii=False)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return loaded
