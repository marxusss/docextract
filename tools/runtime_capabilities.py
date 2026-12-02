"""Report runtime capability without loading any model."""

import importlib.util
import json
import platform


def capabilities():
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "haystack", "docling", "pypdfium2", "sentence_transformers")
        },
        "cuda_devices": [],
    }
    if result["dependencies"]["torch"]:
        try:
            import torch

            result["cuda_available"] = torch.cuda.is_available()
            result["mps_available"] = torch.backends.mps.is_available()
            for device in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(device)
                result["cuda_devices"].append(
                    {
                        "index": device,
                        "name": torch.cuda.get_device_name(device),
                        "free_bytes": free,
                        "total_bytes": total,
                    }
                )
        except Exception as exc:
            result["device_probe_error"] = type(exc).__name__
    return result


if __name__ == "__main__":
    print(json.dumps(capabilities(), indent=2))
