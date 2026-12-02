# Third-party software and models

This project uses separately distributed dependencies. Their respective licenses and notices apply; installing a dependency does not relicense it. Consult upstream for the terms applicable to the installed version.

- [Haystack](https://github.com/deepset-ai/haystack): lexical, dense and hybrid retrieval.
- [Docling](https://github.com/docling-project/docling), [pypdf](https://github.com/py-pdf/pypdf), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2): PDF parsing.
- [Pydantic AI](https://github.com/pydantic/pydantic-ai): optional agent orchestration.
- [LangExtract](https://github.com/google/langextract): optional staged extraction.
- [Sentence Transformers](https://github.com/huggingface/sentence-transformers): optional embedding and reranking.
- [jsonschema](https://github.com/python-jsonschema/jsonschema), [referencing](https://github.com/python-jsonschema/referencing), [Babel](https://github.com/python-babel/babel), [filelock](https://github.com/tox-dev/filelock): schema validation, normalization and file coordination.
- [NVIDIA Nemotron models](https://huggingface.co/nvidia): optional externally downloaded model weights; review each model's terms.
- Optional visual parsers and model runtimes have separate upstream terms. No model weights or external document datasets are distributed in this repository.

See pyproject.toml for dependency declarations. This list is an acknowledgement, not a complete notice inventory for redistributed binary dependencies.
