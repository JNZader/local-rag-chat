"""LoRA SFT on the configured base model. Unsloth when it imports, otherwise TRL+PEFT."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from local_rag_ft.chat import apply_chat_template, assistant_loss_error, assistant_only_loss_supported
from local_rag_ft.config import Project


def _seed(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{path} is empty")
    return rows


def missing_targets(found: set[str], targets: list[str]) -> list[str]:
    return [name for name in targets if name not in found]


def _require_targets(model: object, targets: list[str]) -> None:
    found: set[str] = set()
    for name, module in model.named_modules():  # type: ignore[attr-defined]
        if module.__class__.__name__ in {"Linear", "Conv1d"}:
            found.add(name.rsplit(".", 1)[-1])
    missing = missing_targets(found, targets)
    if missing:
        raise SystemExit(
            "LoRA target layers not found: "
            + ", ".join(missing)
            + ". Available linear layers: "
            + ", ".join(sorted(found))
            + ". Set trainer.lora.targetModules for this architecture."
        )


def _extract_token_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, dict) or (hasattr(encoded, "keys") and "input_ids" in encoded):
        ids = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
    else:
        ids = encoded
    if ids and isinstance(ids[0], (list, tuple)):
        return list(ids[0])
    return list(ids)


def _detect_precision() -> tuple[bool, bool]:
    """Return (use_bf16, use_fp16) based on available CUDA hardware."""
    import torch

    if torch.cuda.is_available():
        if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return True, False
        return False, True
    return False, False


def _preferred_dtype():
    import torch

    use_bf16, use_fp16 = _detect_precision()
    if use_bf16:
        return torch.bfloat16
    if use_fp16:
        return torch.float16
    return torch.float32


def fit_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_len: int,
    *,
    enable_thinking: bool = False,
    fold_system: bool = False,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        messages = row["messages"]
        try:
            encoded = apply_chat_template(
                tokenizer,
                messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
                fold_system=fold_system,
            )
        except TypeError:
            encoded = apply_chat_template(
                tokenizer,
                messages,
                tokenize=True,
                enable_thinking=enable_thinking,
                fold_system=fold_system,
            )
        ids = _extract_token_ids(encoded)
        stored = messages
        if fold_system:
            from local_rag_ft.chat import fold_system_into_user

            stored = fold_system_into_user(messages)
        if len(ids) <= max_len:
            kept.append({"messages": stored})
        else:
            skipped += 1
    print(f"examples within {max_len} tokens: {len(kept)} (skipped {skipped})")
    if not kept:
        raise SystemExit("no example fits the context window")
    return kept


def _sft_config(output_dir: str, lora: dict[str, Any], seed: int, *, assistant_only_loss: bool = True):
    from trl import SFTConfig

    use_bf16, use_fp16 = _detect_precision()
    common = {
        "output_dir": output_dir,
        "num_train_epochs": lora["epochs"],
        "per_device_train_batch_size": lora["batchSize"],
        "gradient_accumulation_steps": lora["gradientAccumulation"],
        "learning_rate": lora["learningRate"],
        "bf16": use_bf16,
        "fp16": use_fp16,
        "packing": False,
        "seed": seed,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "report_to": [],
        "gradient_checkpointing": True,
    }
    length = lora["maxSeqLength"]
    if assistant_only_loss:
        attempts = (
            {"max_length": length, "assistant_only_loss": True},
            {"max_seq_length": length, "assistant_only_loss": True},
            {"max_length": length, "completion_only_loss": True},
            {"max_seq_length": length, "completion_only_loss": True},
        )
    else:
        attempts = (
            {"max_length": length, "assistant_only_loss": False},
            {"max_seq_length": length, "assistant_only_loss": False},
            {"max_length": length},
            {"max_seq_length": length},
        )
    for extra in attempts:
        try:
            return SFTConfig(**common, **extra)
        except TypeError:
            continue
    raise SystemExit("TRL accepted none of max_length/completion_only_loss. Check the 'train' extra version.")


def _trainer(model, tokenizer, dataset, config, peft_config):
    from trl import SFTTrainer

    try:
        return SFTTrainer(
            model=model,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    except TypeError:
        return SFTTrainer(
            model=model,
            args=config,
            train_dataset=dataset,
            tokenizer=tokenizer,
            peft_config=peft_config,
        )


def _train_with_loss_fallback(model, tokenizer, dataset, config, peft_config, lora, seed, output_dir):
    try:
        trainer = _trainer(model, tokenizer, dataset, config, peft_config)
        trainer.train()
        return trainer
    except Exception as exc:  # noqa: BLE001 - retry without assistant-only masking
        if not assistant_loss_error(exc):
            raise
        print(f"assistant_only_loss unavailable ({exc}); training on the full sequence")
        fallback = _sft_config(output_dir, lora, seed, assistant_only_loss=False)
        trainer = _trainer(model, tokenizer, dataset, fallback, peft_config)
        trainer.train()
        return trainer


def _train_trl(project: Project, kept: list[dict[str, Any]], out: Path) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lora = project.lora
    base = project.base_model
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=_preferred_dtype(), device_map="auto")
    _require_targets(model, lora["targetModules"])
    peft_config = LoraConfig(
        r=lora["rank"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora["targetModules"],
    )
    assistant_only = assistant_only_loss_supported(tokenizer)
    if not assistant_only:
        print("chat template has no assistant-only loss markers; training on the full sequence")
    config = _sft_config(str(out / "checkpoints"), lora, project.seed, assistant_only_loss=assistant_only)
    trainer = _train_with_loss_fallback(
        model, tokenizer, Dataset.from_list(kept), config, peft_config, lora, project.seed, str(out / "checkpoints")
    )
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)


def _train_unsloth(fast: Any, project: Project, kept: list[dict[str, Any]], out: Path) -> None:
    import torch
    from datasets import Dataset

    lora = project.lora
    model, tokenizer = fast.from_pretrained(
        model_name=project.base_model,
        max_seq_length=lora["maxSeqLength"],
        dtype=_preferred_dtype(),
        load_in_4bit=False,
    )
    _require_targets(model, lora["targetModules"])
    model = fast.get_peft_model(
        model,
        r=lora["rank"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["targetModules"],
        use_gradient_checkpointing="unsloth",
    )
    assistant_only = assistant_only_loss_supported(tokenizer)
    if not assistant_only:
        print("chat template has no assistant-only loss markers; training on the full sequence")
    config = _sft_config(str(out / "checkpoints"), lora, project.seed, assistant_only_loss=assistant_only)
    _train_with_loss_fallback(
        model, tokenizer, Dataset.from_list(kept), config, None, lora, project.seed, str(out / "checkpoints")
    )
    model.save_pretrained_merged(str(out), tokenizer, save_method="merged_16bit")


def _merge_adapter_checkpoint(base_model: str, checkpoint: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=_preferred_dtype(), device_map="auto")
    merged = PeftModel.from_pretrained(base, str(checkpoint)).merge_and_unload()
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)


def train(
    project: Project,
    train_path: Path | None = None,
    out: Path | None = None,
    *,
    select_by_eval: bool = False,
) -> Path:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Training needs CUDA.")
    _seed(project.seed)
    print(f"GPU {torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}")
    target = out or project.merged_dir
    target.mkdir(parents=True, exist_ok=True)

    fast = None
    try:
        from unsloth import FastLanguageModel

        fast = FastLanguageModel
        print("backend=unsloth")
    except Exception as exc:  # noqa: BLE001 - any import failure falls back to TRL
        print(f"backend=trl+peft ({exc.__class__.__name__}: {exc})")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(project.base_model)
    kept = fit_rows(
        read_rows(train_path or project.train_path),
        tokenizer,
        project.lora["maxSeqLength"],
        enable_thinking=bool(project.generation.get("enableThinking")),
        fold_system=project.fold_system_into_user,
    )
    if fast is None:
        _train_trl(project, kept, target)
    else:
        _train_unsloth(fast, project, kept, target)
    should_select = select_by_eval or bool(project.lora.get("selectCheckpointByEval"))
    checkpoints_dir = target / "checkpoints"
    if should_select and checkpoints_dir.is_dir():
        from local_rag_ft.checkpoints import discover_checkpoints, select_best_checkpoint
        from local_rag_ft.evaluate import hf_generator, run_eval

        if discover_checkpoints(checkpoints_dir):
            eval_tmp_root = target / "_eval_tmp"

            def _eval_ckpt(ckpt: Path) -> dict[str, Any]:
                tmp_merged = eval_tmp_root / ckpt.name
                tmp_merged.mkdir(parents=True, exist_ok=True)
                _merge_adapter_checkpoint(project.base_model, ckpt, tmp_merged)
                return run_eval(
                    project,
                    generate=hf_generator(
                        tmp_merged,
                        project.generation,
                        fold_system=project.fold_system_into_user,
                    ),
                )

            try:
                selection = select_best_checkpoint(
                    checkpoints_dir,
                    _eval_ckpt,
                    out_path=project.artifact("checkpoint-selection.json"),
                )
                _merge_adapter_checkpoint(project.base_model, selection.best, target)
                print(f"selected checkpoint {selection.best.name} (step {selection.best_step})")
            finally:
                if eval_tmp_root.exists():
                    shutil.rmtree(eval_tmp_root, ignore_errors=True)
    print(f"merged model in {target}")
    return target
