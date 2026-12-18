"""Upload q4 and q4f16 to the Hugging Face repo and tag the revision."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from local_rag_ft.config import Project

LFM_LICENSE = {"id": "other", "name": "lfm1.0"}


def revision_for(corpus_hash: str, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d%H%M%S")
    return f"ft-{corpus_hash[:12]}-{stamp}"


def license_info(project: Project) -> dict[str, str]:
    """License front matter for the model card.

    Set ``trainer.publish.license`` ({"id", "name", "link"}) to be explicit.
    Without it, LFM models get the LFM Open License 1.0 and every other base
    model gets ``other`` with a link to the base model's license file, so the
    card never claims a license nobody checked.
    """
    configured = (project.trainer.get("publish") or {}).get("license")
    base = project.base_model
    link = f"https://huggingface.co/{base}/blob/main/LICENSE"
    if isinstance(configured, dict) and configured.get("id"):
        info = {"id": str(configured["id"])}
        if configured.get("name"):
            info["name"] = str(configured["name"])
        info["link"] = str(configured.get("link") or link)
        return info
    if "lfm" in base.lower():
        return {**LFM_LICENSE, "link": link}
    return {"id": "other", "link": link}


def _license_front_matter(info: dict[str, str]) -> str:
    lines = [f"license: {info['id']}"]
    if info.get("name"):
        lines.append(f"license_name: {info['name']}")
    if info["id"] == "other" or info.get("name"):
        lines.append(f"license_link: {info['link']}")
    return "\n".join(lines)


def model_card(project: Project, report: dict[str, Any], revision: str, repo: str) -> str:
    fixed = report["fixed"]
    auto = report["auto"]
    base = project.base_model
    info = license_info(project)
    gate = report.get("gate") or {}
    return f"""---
library_name: transformers.js
{_license_front_matter(info)}
base_model: {base}
pipeline_tag: text-generation
tags:
  - onnx
  - rag
  - local-rag-chat
---

# {repo.split('/')[-1]}

LoRA fine-tune of [{base}](https://huggingface.co/{base}), merged and exported to ONNX **q4** and **q4f16** for `@huggingface/transformers`.

The model does not memorize the corpus. It expects the `SOURCES` fragments and the system prompt produced by the `local-rag-chat` runtime. When the sources are insufficient it replies with the configured refusal text: `{project.refusal_text()}`

Revision: `{revision}`

## License

This repository is a derivative of `{base}` (the weights changed) and is subject to that model's license: <{info['link']}>. Read it, in particular any commercial-use terms, before shipping the weights in a product.

## Gate metrics

| Set | Useful | Total | Invented | Refusals broken |
| --- | --- | --- | --- | --- |
| Fixed questions | {fixed["useful"]} | {fixed["total"]} | {fixed["invented"]} | {fixed["refusalsBroken"]} |
| Changed content | {auto["useful"]} | {auto["total"]} | {auto["invented"]} | {auto["refusalsBroken"]} |

Required useful score: {gate.get("requiredUseful", "n/a")}. Evaluation is greedy (`do_sample: false`); the browser samples at its configured temperature. A URL that is not in the source fragments counts as invented.

## Usage

```js
import {{ pipeline }} from "@huggingface/transformers";

const generator = await pipeline("text-generation", "{repo}", {{
  dtype: "q4f16",
  device: "webgpu",
  revision: "{revision}",
}});
```

`dtype: "q4"` loads `onnx/model_q4.onnx`. `q4f16` loads `onnx/model_q4f16.onnx` (int4 weights, fp16 activations and cache).
"""


def publish_folder(project: Project, model_dir: Path, report: dict[str, Any], repo: str) -> str:
    from huggingface_hub import HfApi

    revision = revision_for(str(report["corpusSha256"]))
    (model_dir / "README.md").write_text(model_card(project, report, revision, repo), encoding="utf-8")
    shutil.copyfile(project.corpus_path, model_dir / "corpus.json")
    (model_dir / "eval-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    api = HfApi()
    api.create_repo(repo_id=repo, exist_ok=True, repo_type="model")
    uploaded = api.upload_folder(
        repo_id=repo,
        folder_path=str(model_dir),
        commit_message=f"publish {revision}",
    )
    oid = getattr(uploaded, "oid", None)
    api.create_tag(repo_id=repo, tag=revision, revision=oid)
    print(f"published {repo}@{revision}")
    return revision


def previous_eval_report(repo: str, revision: str) -> dict[str, Any] | None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub (extra 'publish') is needed to read the previous report") from exc
    try:
        path = hf_hub_download(repo_id=repo, filename="eval-report.json", revision=revision)
    except Exception as exc:  # noqa: BLE001 - classify below, re-raise anything but "not found"
        name = type(exc).__name__
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if name in {"RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError"} or status == 404:
            return None
        raise
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None
