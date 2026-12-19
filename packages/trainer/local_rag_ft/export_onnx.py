"""Export the merged checkpoint to the Transformers.js q4 and q4f16 graphs.

Two pluggable backends:

``lfm-onnx-export``
    Liquid4All/onnx-export pinned to a commit that still writes a graph
    Transformers.js loads (``past_conv`` / ``past_key_values``, block-32
    ``MatMulNBits``). Needed for LFM models, whose hybrid conv cache other
    exporters cannot trace. Emits q4; q4f16 is converted from it.

``optimum``
    ``optimum-cli export onnx`` followed by ONNX Runtime 4-bit quantization.
    For standard decoder-only architectures (for example Qwen).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from local_rag_ft.config import (
    EXPORT_BACKENDS,
    LIQUID_ONNX_EXPORT_REPO,
    LIQUID_ONNX_EXPORT_REV,
    ConfigError,
    Project,
)

Runner = Callable[..., Any]


class ExportError(RuntimeError):
    """An export step failed or produced an unusable graph."""


@dataclass(frozen=True)
class ExportRequest:
    merged: Path
    work: Path
    vendor: Path
    base_model: str
    output_name: str = "model"
    block_size: int = 32


class ExportBackend(Protocol):
    name: str

    def export(self, request: ExportRequest) -> Path: ...


def check_backend_compat(backend: str, base_model: str) -> None:
    """Fail early when the backend cannot export this architecture."""
    is_lfm = "lfm" in base_model.lower()
    if backend == "lfm-onnx-export" and not is_lfm:
        raise ConfigError(
            f"exportBackend 'lfm-onnx-export' only supports LFM models, not {base_model!r}. "
            "Use 'optimum' for standard decoder-only models."
        )
    if backend == "optimum" and is_lfm:
        raise ConfigError(
            f"exportBackend 'optimum' cannot trace the hybrid conv cache of {base_model!r}. "
            "Use 'lfm-onnx-export'."
        )


# ---- command builders (pure, unit-tested) -----------------------------------


def lfm_export_command(request: ExportRequest) -> list[str]:
    return [
        "uv",
        "run",
        "lfm2-export",
        str(request.merged.resolve()),
        "--output-dir",
        str(request.work.resolve()),
        "--output-name",
        request.output_name,
        "--precision",
        "q4",
        "--block-size",
        str(request.block_size),
    ]


def optimum_export_command(request: ExportRequest, out_dir: Path) -> list[str]:
    return [
        "optimum-cli",
        "export",
        "onnx",
        "--model",
        str(request.merged),
        "--task",
        "text-generation-with-past",
        str(out_dir),
    ]


# ---- shared helpers --------------------------------------------------------


def layer_types_from_config(model_dir: Path) -> list[str]:
    """Per-layer cache kinds. Models without ``layer_types`` are all attention."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    layer_types = config.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        return [str(kind) for kind in layer_types]
    layers = config.get("num_hidden_layers")
    if isinstance(layers, int) and layers > 0:
        return ["full_attention"] * layers
    raise ExportError(f"{model_dir / 'config.json'} has neither layer_types nor num_hidden_layers")


def patch_config(model_dir: Path) -> None:
    path = model_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    js = config.get("transformers.js_config")
    if not isinstance(js, dict):
        js = {}
    js["use_external_data_format"] = True
    cache = js.get("kv_cache_dtype")
    if not isinstance(cache, dict):
        cache = {}
    cache["q4f16"] = "float16"
    cache["fp16"] = "float16"
    js["kv_cache_dtype"] = cache
    config["transformers.js_config"] = js
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


Q4_EXTERNAL_DATA_NAME = "model_q4.onnx_data"


def save_q4_with_external_data(model: Any, dest: Path) -> Path:
    """Write q4 weights beside the graph as ``model_q4.onnx_data``.

    ``ONNXModel.save_model_to_file(..., True)`` names the sidecar
    ``<filename>.data`` (``model_q4.onnx.data``). Transformers.js 4.3.2 and
    the runtime cache probe expect the underscore form used by q4f16.
    """
    import onnx

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data_name = f"{dest.stem}.onnx_data"
    for stale in (
        dest,
        dest.with_name(dest.name + ".data"),
        dest.with_name(data_name),
        dest.with_name(dest.name + "_data"),
    ):
        if stale.exists():
            stale.unlink()
    onnx.save_model(
        model,
        str(dest),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=0,
    )
    sidecar = dest.with_name(data_name)
    if not sidecar.exists():
        raise ExportError(f"q4 export did not write {sidecar}")
    loaded = onnx.load(str(dest), load_external_data=False)
    locations = {
        entry.value
        for tensor in list(loaded.graph.initializer)
        for entry in tensor.external_data
        if entry.key == "location"
    }
    if locations and locations != {data_name}:
        raise ExportError(f"q4 graph external data location is {sorted(locations)}, expected {data_name}")
    return sidecar


def drop_intermediates(onnx_dir: Path) -> None:
    for name in (
        "model.onnx",
        "model.onnx_data",
        "model.onnx.data",
        "model_fp16.onnx",
        "model_fp16.onnx_data",
        "model_fp16.onnx.data",
        "model_q4.onnx.data",
        "model_q4_intermediate.onnx",
        "model_q4_intermediate.onnx_data",
        "model_q4_intermediate.onnx.data",
    ):
        path = onnx_dir / name
        if path.exists():
            path.unlink()


def finalize(
    model_dir: Path,
    *,
    backend: str,
    layer_types: list[str],
    block_size: int,
    extra_manifest: dict[str, Any],
) -> Path:
    """Verify q4, derive q4f16, patch config, drop fp32 intermediates, write the manifest."""
    import onnx
    from onnx import TensorProto

    from local_rag_ft.q4f16 import ContractError, assert_transformersjs_contract, convert_q4_file_to_q4f16

    onnx_dir = model_dir / "onnx"
    q4 = onnx_dir / "model_q4.onnx"
    if not q4.exists():
        raise ExportError(f"{q4} was not produced")
    try:
        assert_transformersjs_contract(
            onnx.load(str(q4), load_external_data=False),
            layer_types,
            cache_dtype=TensorProto.FLOAT,
        )
    except ContractError as exc:
        raise ExportError(f"the q4 graph does not meet the transformers.js contract ({exc})") from exc
    method = convert_q4_file_to_q4f16(q4, onnx_dir / "model_q4f16.onnx", layer_types)
    patch_config(model_dir)
    drop_intermediates(onnx_dir)
    manifest = {
        "backend": backend,
        "precision": ["q4", "q4f16"],
        "blockSize": block_size,
        "symmetric": True,
        "q4f16Method": method,
        **extra_manifest,
    }
    (model_dir / "export-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return model_dir


# ---- backends --------------------------------------------------------------


class LfmOnnxExportBackend:
    name = "lfm-onnx-export"

    def __init__(self, runner: Runner = subprocess.run, checker: Runner = subprocess.check_output) -> None:
        self.runner = runner
        self.checker = checker

    def ensure_exporter(self, vendor_root: Path) -> Path:
        vendor = vendor_root / "onnx-export"
        if not (vendor / ".git").exists():
            vendor.parent.mkdir(parents=True, exist_ok=True)
            self.runner(["git", "clone", LIQUID_ONNX_EXPORT_REPO, str(vendor)], check=True)
        self.runner(["git", "checkout", LIQUID_ONNX_EXPORT_REV], cwd=vendor, check=True)
        head = self.checker(["git", "rev-parse", "HEAD"], cwd=vendor, text=True).strip()
        if head != LIQUID_ONNX_EXPORT_REV:
            raise ExportError(
                f"onnx-export is at {head}, not {LIQUID_ONNX_EXPORT_REV}. "
                "Newer commits write onnxruntime-genai folders that transformers.js cannot load."
            )
        self.runner(["uv", "sync"], cwd=vendor, check=True)
        return vendor

    def export(self, request: ExportRequest) -> Path:
        resolved_request = ExportRequest(
            merged=request.merged.resolve(),
            work=request.work.resolve(),
            vendor=request.vendor.resolve(),
            base_model=request.base_model,
            output_name=request.output_name,
            block_size=request.block_size,
        )
        exporter = self.ensure_exporter(resolved_request.vendor)
        if resolved_request.work.exists():
            shutil.rmtree(resolved_request.work)
        resolved_request.work.mkdir(parents=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""  # keep the exporter's torch off the training GPU
        self.runner(lfm_export_command(resolved_request), cwd=exporter, env=env, check=True)
        model_dir = resolved_request.work / "exports" / resolved_request.output_name
        layer_types = layer_types_from_config(model_dir)
        return finalize(
            model_dir,
            backend=self.name,
            layer_types=layer_types,
            block_size=request.block_size,
            extra_manifest={
                "exporter": LIQUID_ONNX_EXPORT_REPO,
                "exporterRevision": LIQUID_ONNX_EXPORT_REV,
            },
        )


class OptimumBackend:
    name = "optimum"

    def __init__(self, runner: Runner = subprocess.run) -> None:
        self.runner = runner

    def quantize_q4(self, source: Path, dest: Path, block_size: int) -> None:
        """4-bit symmetric block quantization of the fp32 graph."""
        import onnx

        try:
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        except ImportError as exc:
            raise ExportError(
                "the optimum backend needs the 'optimum' extra "
                "(onnxruntime>=1.30, onnx-ir, ml_dtypes)"
            ) from exc
        model = onnx.load(str(source), load_external_data=True)
        quantizer = MatMulNBitsQuantizer(model, bits=4, block_size=block_size, is_symmetric=True)
        quantizer.process()
        save_q4_with_external_data(quantizer.model.model, dest)

    def export(self, request: ExportRequest) -> Path:
        if request.work.exists():
            shutil.rmtree(request.work)
        model_dir = request.work / "exports" / request.output_name
        model_dir.mkdir(parents=True)
        self.runner(optimum_export_command(request, model_dir), check=True)

        onnx_dir = model_dir / "onnx"
        onnx_dir.mkdir()
        for path in list(model_dir.iterdir()):
            if path.is_file() and (path.suffix == ".onnx" or path.name.endswith(".onnx_data")):
                shutil.move(str(path), str(onnx_dir / path.name))
        fp32 = onnx_dir / "model.onnx"
        if not fp32.exists():
            raise ExportError(f"optimum-cli did not write {fp32}")
        self.quantize_q4(fp32, onnx_dir / "model_q4.onnx", request.block_size)
        return finalize(
            model_dir,
            backend=self.name,
            layer_types=layer_types_from_config(model_dir),
            block_size=request.block_size,
            extra_manifest={"exporter": "optimum-cli export onnx", "baseModel": request.base_model},
        )


BACKENDS: dict[str, Callable[[], ExportBackend]] = {
    "lfm-onnx-export": LfmOnnxExportBackend,
    "optimum": OptimumBackend,
}


def select_backend(name: str) -> ExportBackend:
    try:
        return BACKENDS[name]()
    except KeyError:
        raise ConfigError(f"unknown exportBackend {name!r}; choose one of {', '.join(EXPORT_BACKENDS)}") from None


def export_merged(project: Project, merged: Path | None = None, backend: ExportBackend | None = None) -> Path:
    """Return the folder ready to upload (tokenizer, config, q4, q4f16)."""
    base_model = project.base_model
    name = project.export_backend
    check_backend_compat(name, base_model)
    settings = project.export_settings
    request = ExportRequest(
        merged=merged or project.merged_dir,
        work=project.export_dir,
        vendor=project.vendor_dir,
        base_model=base_model,
        output_name=str(settings["outputName"]),
        block_size=int(settings["blockSize"]),
    )
    model_dir = (backend or select_backend(name)).export(request)
    print(f"onnx ready in {model_dir} (backend {name})")
    return model_dir
