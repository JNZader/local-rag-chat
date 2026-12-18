"""``local-rag-ft`` command line."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable

from local_rag_ft import __version__
from local_rag_ft.config import ConfigError, Project

COMMANDS = (
    "dataset",
    "train",
    "eval",
    "eval-retrieval",
    "eval-diff",
    "sweep-thresholds",
    "benchmark",
    "gate",
    "export-onnx",
    "publish",
    "pipeline",
    "bump",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-rag-ft",
        description="Fine-tune, evaluate, gate, export and publish a small local RAG chat model.",
    )
    parser.add_argument("--version", action="version", version=f"local-rag-ft {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="rag-chat.config.json", help="shared runtime/trainer config")
    common.add_argument("--manifest", default="small-model.json", help="small model manifest")
    common.add_argument("--corpus", default="corpus.json", help="retrieval corpus")
    common.add_argument("--eval-questions", default="eval-questions.json", help="fixed evaluation questions")
    common.add_argument("--workdir", default="artifacts", help="where datasets, models and reports go")
    common.add_argument(
        "--retriever",
        help="custom retriever module (.mjs) forwarded to local-rag-bridge prepare --retriever",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("dataset", parents=[common], help="build train/heldout JSONL from the corpus").add_argument(
        "--teacher", action="store_true", help="reserved; refuses to run"
    )
    train = sub.add_parser("train", parents=[common], help="LoRA SFT and merge")
    train.add_argument("--train-file", help="override the dataset path")
    train.add_argument(
        "--select-best-checkpoint",
        action="store_true",
        help="evaluate saved checkpoints and merge the best one on faithfulness/abstention",
    )
    evaluate = sub.add_parser("eval", parents=[common], help="score the merged model")
    evaluate.add_argument("--merged", help="merged model directory")
    evaluate.add_argument(
        "--llm-judge",
        action="store_true",
        help="dev-only: run an OpenAI-compatible LLM judge (configured via LOCAL_RAG_JUDGE_* env vars)",
    )
    evaluate.add_argument(
        "--retrieval-only",
        action="store_true",
        help="run model-free retrieval-only evaluation via bridge prepare (Hit@k, MRR, Recall@k, abstention)",
    )
    evaluate.add_argument("--k", type=int, help="cutoff k for Hit@k / Recall@k in --retrieval-only mode")

    eval_ret = sub.add_parser(
        "eval-retrieval",
        parents=[common],
        help="model-free retrieval-only evaluation (Hit@k, MRR, Recall@k, abstention accuracy)",
    )
    eval_ret.add_argument("--k", type=int, help="cutoff k for Hit@k / Recall@k")
    eval_ret.add_argument("--out", help="output JSON path (default: <workdir>/retrieval-eval-report.json)")
    eval_ret.add_argument("--json", action="store_true", dest="as_json", help="print JSON report to stdout")

    eval_diff = sub.add_parser(
        "eval-diff",
        help="paired question-by-question diff between two eval or retrieval-eval JSON reports",
    )
    eval_diff.add_argument("baseline", nargs="?", help="baseline report JSON path")
    eval_diff.add_argument("candidate", nargs="?", help="candidate report JSON path")
    eval_diff.add_argument("--out", help="optional path to write diff JSON")
    eval_diff.add_argument("--json", action="store_true", dest="as_json", help="print diff as JSON")

    sweep = sub.add_parser(
        "sweep-thresholds",
        parents=[common],
        help="model-free grid sweep over retrieval thresholds via bridge prepare",
    )
    sweep.add_argument("--core-token-floor", help="comma-separated floats, e.g. 0.25,0.4,0.5")
    sweep.add_argument("--min-cosine-score", help="comma-separated floats, e.g. 0.25,0.35,0.45")
    sweep.add_argument("--min-hybrid-score", help="comma-separated floats, e.g. 0.0,0.01")
    sweep.add_argument("--typo-weight", help="comma-separated floats, e.g. 0.35,0.5")
    sweep.add_argument("--prefix-weight", help="comma-separated floats, e.g. 0.45,0.6")
    sweep.add_argument("--k", type=int, help="cutoff k for Hit@k / Recall@k")
    sweep.add_argument("--top", type=int, default=10, help="number of top rows to display")
    sweep.add_argument("--out", help="output JSON path (default: <workdir>/threshold-sweep.json)")
    sweep.add_argument("--json", action="store_true", dest="as_json", help="print full sweep JSON to stdout")
    bench = sub.add_parser("benchmark", parents=[common], help="compare a baseline model against the fine-tuned model")
    bench.add_argument("--baseline-model", help="HF/ONNX model ID or local directory for the baseline")
    bench.add_argument(
        "--baseline-preset",
        choices=["base", "occ-rag-0.6b-onnx"],
        help="named baseline preset (e.g. occ-rag-0.6b-onnx -> occ-ai/OCC-RAG-0.6B-ONNX)",
    )
    bench.add_argument("--merged", help="fine-tuned merged model directory")
    bench.add_argument("--out-json", help="output JSON path (default: <workdir>/benchmark-report.json)")
    bench.add_argument("--out-md", help="output Markdown path (default: <workdir>/benchmark-report.md)")
    gate_args = argparse.ArgumentParser(add_help=False)
    gate_args.add_argument("--min-useful", type=int, help="absolute useful-score floor")
    gate_args.add_argument("--min-useful-ratio", type=float, help="useful fraction of the questions (0-1)")
    gate_args.add_argument(
        "--min-citation-grounding-rate",
        type=float,
        help="minimum sentence-level citation grounding rate (0-1)",
    )
    sub.add_parser("gate", parents=[common, gate_args], help="apply the publish gate to the report")
    export = sub.add_parser("export-onnx", parents=[common], help="export q4 and q4f16 ONNX")
    export.add_argument("--merged", help="merged model directory")
    sub.add_parser("publish", parents=[common], help="upload an exported folder (gate must have passed)").add_argument(
        "--model-dir", help="exported folder; defaults to the export-onnx output"
    )
    sub.add_parser("pipeline", parents=[common, gate_args], help="gate, export-onnx, publish")
    bump = sub.add_parser("bump", parents=[common], help="write the published revision into the manifest")
    bump.add_argument("--revision", help="revision to write; defaults to the pipeline's revision file")
    return parser


def _project(args: argparse.Namespace) -> Project:
    return Project.load(
        config_path=args.config,
        manifest_path=args.manifest,
        corpus_path=args.corpus,
        eval_questions_path=args.eval_questions,
        workdir=args.workdir,
    )


def cmd_dataset(args: argparse.Namespace) -> int:
    from local_rag_ft.bridge import Bridge
    from local_rag_ft.corpus import load_corpus
    from local_rag_ft.dataset import TeacherDisabled, build_dataset, write_split
    from local_rag_ft.questions import load_eval_questions

    project = _project(args)
    bridge = Bridge.from_project(project)
    chunks = load_corpus(project.corpus_path)
    questions = load_eval_questions(project.eval_questions_path)
    try:
        split = build_dataset(
            project, chunks, render=bridge.render, eval_questions=questions, teacher=args.teacher
        )
    except TeacherDisabled as exc:
        raise SystemExit(str(exc)) from exc
    write_split(split, project.train_path, project.heldout_path)
    print(f"train={len(split.train)} heldout={len(split.heldout)} refusal_ratio={split.refusal_ratio:.3f}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from local_rag_ft.train_lora import train

    project = _project(args)
    train(
        project,
        Path(args.train_file) if args.train_file else None,
        select_by_eval=bool(args.select_best_checkpoint),
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if getattr(args, "retrieval_only", False):
        return cmd_eval_retrieval(args)
    from local_rag_ft.evaluate import run_eval, write_report

    project = _project(args)
    judge = None
    if args.llm_judge:
        from local_rag_ft.judge import OpenAICompatibleJudge

        judge = OpenAICompatibleJudge()
    report = run_eval(project, merged=Path(args.merged) if args.merged else None, judge=judge)
    write_report(report, project.report_path)
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    import json
    from local_rag_ft.retrieval_eval import run_retrieval_eval, write_retrieval_report

    k = getattr(args, "k", None)
    if k is not None and k <= 0:
        raise ConfigError(f"--k must be a positive integer, got {k}")
    project = _project(args)
    report = run_retrieval_eval(project, k=k)
    out_path = Path(args.out) if getattr(args, "out", None) else project.artifact("retrieval-eval-report.json")
    as_json = bool(getattr(args, "as_json", False))
    write_retrieval_report(report, out_path, quiet=as_json)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_eval_diff(args: argparse.Namespace) -> int:
    import json
    from local_rag_ft.config import read_json
    from local_rag_ft.diff import diff_reports, render_diff_text

    if not args.baseline or not args.candidate:
        raise ConfigError("eval-diff requires <baseline.json> and <candidate.json>")
    baseline = read_json(Path(args.baseline), "baseline report")
    candidate = read_json(Path(args.candidate), "candidate report")
    diff = diff_reports(baseline, candidate)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(diff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.as_json:
        print(json.dumps(diff, ensure_ascii=False, indent=2))
    else:
        print(render_diff_text(diff), end="")
    return 0


def _parse_float_list(raw: str | None) -> list[float] | None:
    if not raw:
        return None
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def cmd_sweep_thresholds(args: argparse.Namespace) -> int:
    import json
    from local_rag_ft.sweep import render_sweep_table, run_threshold_sweep, write_sweep_report

    if args.k is not None and args.k <= 0:
        raise ConfigError(f"--k must be a positive integer, got {args.k}")
    if args.top is not None and args.top <= 0:
        raise ConfigError(f"--top must be a positive integer, got {args.top}")
    project = _project(args)
    explicit: dict[str, list[float]] = {}
    for flag_name, key in (
        ("core_token_floor", "coreTokenFloor"),
        ("min_cosine_score", "minCosineScore"),
        ("min_hybrid_score", "minHybridScore"),
        ("typo_weight", "typoWeight"),
        ("prefix_weight", "prefixWeight"),
    ):
        parsed = _parse_float_list(getattr(args, flag_name, None))
        if parsed:
            explicit[key] = parsed
    report = run_threshold_sweep(project, grid=explicit or None, k=args.k)
    out_path = Path(args.out) if args.out else project.artifact("threshold-sweep.json")
    write_sweep_report(report, out_path)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_sweep_table(report, top=args.top), end="")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from local_rag_ft.benchmark import run_benchmark

    project = _project(args)
    _, markdown = run_benchmark(
        project,
        baseline_model=args.baseline_model,
        baseline_preset=args.baseline_preset,
        candidate_merged=Path(args.merged) if args.merged else None,
        out_json=Path(args.out_json) if args.out_json else None,
        out_md=Path(args.out_md) if args.out_md else None,
    )
    print(markdown)
    return 0


def _previous_report():
    from local_rag_ft.publish import previous_eval_report

    return previous_eval_report


def _gate_overrides(args: argparse.Namespace) -> dict:
    min_useful = args.min_useful
    if min_useful is None and os.environ.get("FT_MIN_USEFUL"):
        min_useful = int(os.environ["FT_MIN_USEFUL"])
    return {
        "min_useful": min_useful,
        "min_useful_ratio": args.min_useful_ratio,
        "min_citation_grounding_rate": args.min_citation_grounding_rate,
    }


def cmd_gate(args: argparse.Namespace) -> int:
    from local_rag_ft.pipeline import apply_gate

    apply_gate(_project(args), previous_report=_previous_report(), **_gate_overrides(args))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from local_rag_ft.export_onnx import export_merged

    export_merged(_project(args), Path(args.merged) if args.merged else None)
    return 0


def _publish(project: Project, model_dir: Path, report: dict, repo: str) -> str:
    from local_rag_ft.publish import publish_folder

    return publish_folder(project, model_dir, report, repo)


def cmd_publish(args: argparse.Namespace) -> int:
    import json

    project = _project(args)
    report = json.loads(project.report_path.read_text(encoding="utf-8"))
    if not (report.get("gate") or {}).get("passed"):
        raise SystemExit("refusing to publish: the report has no passing gate. Run `local-rag-ft gate` first.")
    model_dir = Path(args.model_dir) if args.model_dir else project.export_dir
    if not model_dir.is_dir():
        raise SystemExit(f"{model_dir} does not exist. Run `local-rag-ft export-onnx` first.")
    revision = _publish(project, _find_model_dir(model_dir), report, str(report.get("repoId") or project.hf_repo))
    project.revision_path.parent.mkdir(parents=True, exist_ok=True)
    project.revision_path.write_text(revision + "\n", encoding="utf-8")
    return 0


def _find_model_dir(path: Path) -> Path:
    """Accept either the model folder itself or the exporter's work directory."""
    if (path / "onnx").is_dir():
        return path
    for candidate in sorted((path / "exports").glob("*")) if (path / "exports").is_dir() else []:
        if (candidate / "onnx").is_dir():
            return candidate
    raise SystemExit(f"no exported model (with an onnx/ folder) under {path}")


def cmd_pipeline(args: argparse.Namespace) -> int:
    from local_rag_ft.export_onnx import export_merged
    from local_rag_ft.pipeline import run_pipeline

    run_pipeline(
        _project(args),
        previous_report=_previous_report(),
        export=export_merged,
        publish=_publish,
        **_gate_overrides(args),
    )
    return 0


def cmd_bump(args: argparse.Namespace) -> int:
    from local_rag_ft.bump import bump

    project = _project(args)
    revision = args.revision
    if not revision:
        if not project.revision_path.exists():
            raise SystemExit("no --revision given and no revision file found")
        revision = project.revision_path.read_text(encoding="utf-8").strip()
    bump(revision, project.report_path, project.manifest_path, export_backend=project.export_backend)
    print(project.manifest_path)
    return 0


HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "dataset": cmd_dataset,
    "train": cmd_train,
    "eval": cmd_eval,
    "eval-retrieval": cmd_eval_retrieval,
    "eval-diff": cmd_eval_diff,
    "sweep-thresholds": cmd_sweep_thresholds,
    "benchmark": cmd_benchmark,
    "gate": cmd_gate,
    "export-onnx": cmd_export,
    "publish": cmd_publish,
    "pipeline": cmd_pipeline,
    "bump": cmd_bump,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from local_rag_ft.bridge import RETRIEVER_ENV

    previous = os.environ.get(RETRIEVER_ENV)
    if getattr(args, "retriever", None):
        # Every command that builds a Bridge.from_project picks this up.
        os.environ[RETRIEVER_ENV] = str(Path(args.retriever).resolve())
    try:
        return HANDLERS[args.command](args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if previous is None:
            os.environ.pop(RETRIEVER_ENV, None)
        else:
            os.environ[RETRIEVER_ENV] = previous


if __name__ == "__main__":
    raise SystemExit(main())
