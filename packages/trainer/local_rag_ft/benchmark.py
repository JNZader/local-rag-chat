"""Baseline vs fine-tuned model benchmark comparison.

Supports comparing a fine-tuned model against any base/reference Hugging Face
or ONNX model (including occ-ai/OCC-RAG-0.6B-ONNX via preset) across
answered and refused slices broken down by faithful, unsupported, and non_answer.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from local_rag_ft.bridge import Bridge
from local_rag_ft.chat import apply_chat_template
from local_rag_ft.config import Project
from local_rag_ft.evaluate import Generate, hf_generator, run_eval
from local_rag_ft.score import faithfulness_breakdown

BASELINE_PRESETS: dict[str, str] = {
    "occ-rag-0.6b-onnx": "occ-ai/OCC-RAG-0.6B-ONNX",
}


def resolve_baseline_model(
    project: Project,
    *,
    baseline_model: str | None = None,
    baseline_preset: str | None = None,
) -> tuple[str, str]:
    """Resolve (display_name, model_ref) from CLI arguments or presets."""
    if baseline_preset:
        key = baseline_preset.strip().lower()
        if key == "base":
            return (project.base_model, project.base_model)
        if key not in BASELINE_PRESETS:
            known = ", ".join(sorted([*BASELINE_PRESETS.keys(), "base"]))
            raise ValueError(f"unknown baseline preset {baseline_preset!r}; known presets: {known}")
        ref = BASELINE_PRESETS[key]
        return (ref, ref)
    if baseline_model:
        return (baseline_model, baseline_model)
    return (project.base_model, project.base_model)


def _extract_metrics(report: dict[str, Any]) -> dict[str, Any]:
    fixed = report.get("fixed") or {}
    items = list(fixed.get("items") or [])
    breakdown = fixed.get("breakdown") or faithfulness_breakdown(items)
    return {
        "total": int(fixed.get("total") or len(items)),
        "useful": int(fixed.get("useful") or 0),
        "invented": int(fixed.get("invented") or 0),
        "refusalsBroken": bool(fixed.get("refusalsBroken")),
        "breakdown": breakdown,
    }


def _slice_delta(base_slice: dict[str, int], cand_slice: dict[str, int]) -> dict[str, int]:
    return {
        key: int(cand_slice.get(key, 0)) - int(base_slice.get(key, 0))
        for key in ("total", "faithful", "unsupported", "non_answer")
    }


def compare_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    baseline_name: str,
    candidate_name: str,
) -> dict[str, Any]:
    """Produce a structured JSON comparison of baseline vs fine-tuned evaluation reports."""
    base = _extract_metrics(baseline_report)
    cand = _extract_metrics(candidate_report)
    return {
        "version": 1,
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": {"name": baseline_name, **base},
        "candidate": {"name": candidate_name, **cand},
        "delta": {
            "useful": cand["useful"] - base["useful"],
            "invented": cand["invented"] - base["invented"],
            "answered": _slice_delta(base["breakdown"]["answered"], cand["breakdown"]["answered"]),
            "refused": _slice_delta(base["breakdown"]["refused"], cand["breakdown"]["refused"]),
            "overall": _slice_delta(base["breakdown"]["overall"], cand["breakdown"]["overall"]),
        },
    }


def _fmt_delta(value: int) -> str:
    return f"+{value}" if value > 0 else str(value)


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render a concise Markdown table comparing baseline vs candidate across slices."""
    base = comparison["baseline"]
    cand = comparison["candidate"]
    delta = comparison["delta"]
    b_ans = base["breakdown"]["answered"]
    c_ans = cand["breakdown"]["answered"]
    d_ans = delta["answered"]
    b_ref = base["breakdown"]["refused"]
    c_ref = cand["breakdown"]["refused"]
    d_ref = delta["refused"]

    lines = [
        f"# Benchmark: {base['name']} vs {cand['name']}",
        "",
        f"| Metric | {base['name']} | {cand['name']} | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Useful (overall) | {base['useful']}/{base['total']} | {cand['useful']}/{cand['total']} | {_fmt_delta(delta['useful'])} |",
        f"| Invented citations/URLs | {base['invented']} | {cand['invented']} | {_fmt_delta(delta['invented'])} |",
        f"| Refusals broken | {'yes' if base['refusalsBroken'] else 'no'} | {'yes' if cand['refusalsBroken'] else 'no'} | - |",
        f"| Answered: faithful | {b_ans['faithful']}/{b_ans['total']} | {c_ans['faithful']}/{c_ans['total']} | {_fmt_delta(d_ans['faithful'])} |",
        f"| Answered: unsupported | {b_ans['unsupported']}/{b_ans['total']} | {c_ans['unsupported']}/{c_ans['total']} | {_fmt_delta(d_ans['unsupported'])} |",
        f"| Answered: non_answer | {b_ans['non_answer']}/{b_ans['total']} | {c_ans['non_answer']}/{c_ans['total']} | {_fmt_delta(d_ans['non_answer'])} |",
        f"| Refused: faithful | {b_ref['faithful']}/{b_ref['total']} | {c_ref['faithful']}/{c_ref['total']} | {_fmt_delta(d_ref['faithful'])} |",
        f"| Refused: unsupported | {b_ref['unsupported']}/{b_ref['total']} | {c_ref['unsupported']}/{c_ref['total']} | {_fmt_delta(d_ref['unsupported'])} |",
        f"| Refused: non_answer | {b_ref['non_answer']}/{b_ref['total']} | {c_ref['non_answer']}/{c_ref['total']} | {_fmt_delta(d_ref['non_answer'])} |",
        "",
    ]
    return "\n".join(lines)


def _select_onnx_file(path: Path) -> tuple[str | None, str | None]:
    """Deterministically select the final ONNX file in a local directory."""
    if not path.is_dir():
        return None, None
    preferred = ("model_q4f16.onnx", "model_q4.onnx", "model.onnx")
    for subfolder in ("onnx", None):
        search_dir = (path / subfolder) if subfolder else path
        if not search_dir.is_dir():
            continue
        candidates = sorted(
            p.name for p in search_dir.glob("*.onnx") if not p.name.endswith("_intermediate.onnx")
        )
        if not candidates:
            continue
        for name in preferred:
            if name in candidates:
                return subfolder, name
        return subfolder, candidates[0]
    return None, None


def _is_onnx_dir(path: Path) -> bool:
    _, file_name = _select_onnx_file(path)
    return file_name is not None


def _model_generator(model_ref: str, generation: dict[str, Any], *, fold_system: bool = False) -> Generate:
    """Load either a local merged dir, HF causal LM, or ONNXRuntime optimum model."""
    path = Path(model_ref)
    is_onnx = _is_onnx_dir(path) or (not path.is_dir() and "onnx" in model_ref.lower())
    if is_onnx:
        try:
            from optimum.onnxruntime import ORTModelForCausalLM
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                f"ONNX model {model_ref!r} requires optimum[onnxruntime] and transformers; "
                "install the 'optimum' extra."
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(model_ref)
        onnx_kwargs: dict[str, Any] = {}
        if path.is_dir():
            subfolder, file_name = _select_onnx_file(path)
            if subfolder:
                onnx_kwargs["subfolder"] = subfolder
            if file_name:
                onnx_kwargs["file_name"] = file_name
        model = ORTModelForCausalLM.from_pretrained(model_ref, **onnx_kwargs)
        enable_thinking = bool(generation.get("enableThinking", False))

        def _gen_onnx(system: str, question: str) -> str:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ]
            encoded = apply_chat_template(
                tokenizer,
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                enable_thinking=enable_thinking,
                fold_system=fold_system,
            )
            prompt_len = encoded["input_ids"].shape[-1]
            out = model.generate(
                **encoded,
                max_new_tokens=int(generation["maxNewTokens"]),
                do_sample=False,
                repetition_penalty=float(generation["repetitionPenalty"]),
                pad_token_id=tokenizer.eos_token_id,
            )
            return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)

        return _gen_onnx
    return hf_generator(path, generation, fold_system=fold_system)


def run_benchmark(
    project: Project,
    *,
    baseline_model: str | None = None,
    baseline_preset: str | None = None,
    candidate_merged: Path | None = None,
    baseline_generate: Generate | None = None,
    candidate_generate: Generate | None = None,
    bridge: Bridge | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Evaluate baseline and candidate on the exact same prepared prompts and compare."""
    baseline_name, baseline_ref = resolve_baseline_model(
        project, baseline_model=baseline_model, baseline_preset=baseline_preset
    )
    cand_dir = candidate_merged or project.merged_dir
    candidate_name = f"{project.hf_repo} (fine-tuned)"

    fold_system = project.fold_system_into_user
    base_gen = baseline_generate or _model_generator(baseline_ref, project.generation, fold_system=fold_system)
    cand_gen = candidate_generate or _model_generator(str(cand_dir), project.generation, fold_system=fold_system)

    baseline_report = run_eval(project, generate=base_gen, bridge=bridge, previous=None)
    candidate_report = run_eval(project, generate=cand_gen, bridge=bridge, previous=None)

    comparison = compare_reports(
        baseline_report,
        candidate_report,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
    )
    markdown = render_comparison_markdown(comparison)

    json_path = out_json or project.artifact("benchmark-report.json")
    md_path = out_md or project.artifact("benchmark-report.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    return comparison, markdown
