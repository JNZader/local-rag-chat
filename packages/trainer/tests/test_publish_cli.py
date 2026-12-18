import json
from datetime import datetime, timezone

import pytest

from local_rag_ft import cli
from local_rag_ft.publish import license_info, model_card, revision_for
from local_rag_ft.textutil import chunk_digest, corpus_sha, first_sentences, normalize, strip_links, strip_thinking

REPORT = {"fixed": {"useful": 4, "total": 5, "invented": 0, "refusalsBroken": False}, "auto": {"useful": 0, "total": 0, "invented": 0, "refusalsBroken": False}, "gate": {"requiredUseful": 3}}


def test_revision_names_follow_the_corpus_hash_and_clock():
    when = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    assert revision_for("a" * 64, when) == "ft-aaaaaaaaaaaa-20260304050607"


def test_license_defaults_depend_on_the_base_model(project):
    qwen = license_info(project)
    assert qwen == {"id": "other", "link": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE"}
    project.config["trainer"]["baseModel"] = "LiquidAI/LFM2.5-350M"
    lfm = license_info(project)
    assert lfm["name"] == "lfm1.0" and lfm["id"] == "other"
    project.config["trainer"]["publish"] = {"license": {"id": "apache-2.0"}}
    assert license_info(project)["id"] == "apache-2.0"


def test_model_card_front_matter_and_content(project):
    card = model_card(project, REPORT, "ft-x", "acme/docs-chat-ONNX")
    assert card.startswith("---\nlibrary_name: transformers.js\n")
    assert "base_model: Qwen/Qwen2.5-0.5B-Instruct" in card
    assert "license: other" in card and "license_link:" in card
    assert "| Fixed questions | 4 | 5 | 0 | False |" in card
    assert 'revision: "ft-x"' in card
    project.config["trainer"]["publish"] = {"license": {"id": "apache-2.0"}}
    permissive = model_card(project, REPORT, "ft-x", "acme/docs-chat-ONNX")
    assert "license: apache-2.0" in permissive and "license_link" not in permissive.split("---")[1]


def test_lfm_card_names_the_lfm_license(project):
    project.config["trainer"]["baseModel"] = "LiquidAI/LFM2.5-350M"
    card = model_card(project, REPORT, "ft-x", "acme/docs-chat-ONNX")
    assert "license_name: lfm1.0" in card


def test_text_helpers():
    assert normalize("Canción  Ñandú!") == "cancion nandu"
    assert strip_thinking("<think>a</think> b") == "b"
    assert strip_links("see [x](/a) and https://e.com/z") == "see x and "
    assert first_sentences("One. Two. Three.") == "One. Two."
    assert first_sentences("") == ""
    assert corpus_sha([{"a": 1}]) == corpus_sha([{"a": 1}]) != corpus_sha([{"a": 2}])
    assert chunk_digest({"text": "a", "id": "1"}) == chunk_digest({"text": "a", "id": "2"})


def test_every_subcommand_is_registered():
    parser = cli.build_parser()
    for name in cli.COMMANDS:
        assert parser.parse_args([name]).command == name
    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["frobnicate"])


def run_cli(workspace, *args):
    base = [
        "--config", str(workspace / "rag-chat.config.json"),
        "--manifest", str(workspace / "small-model.json"),
        "--corpus", str(workspace / "corpus.json"),
        "--eval-questions", str(workspace / "eval-questions.json"),
        "--workdir", str(workspace / "artifacts"),
    ]
    return cli.main([args[0], *base, *args[1:]])


def test_gate_then_bump_end_to_end_through_the_cli(workspace, monkeypatch):
    report = {"repoId": "acme/docs-chat-ONNX", "previousRevision": "main", "fixed": {"total": 5, "useful": 5, "invented": 0, "refusalsBroken": False, "items": [{"expect": "answer", "label": "faithful"}] * 5}, "auto": {"total": 0, "useful": 0, "invented": 0, "refusalsBroken": False, "items": []}}
    artifacts = workspace / "artifacts"
    artifacts.mkdir()
    (artifacts / "eval-report.json").write_text(json.dumps(report))
    monkeypatch.setattr(cli, "_previous_report", lambda: (lambda repo, rev: None))
    assert run_cli(workspace, "gate") == 0
    assert json.loads((artifacts / "eval-report.json").read_text())["gate"]["passed"] is True
    (artifacts / "revision.txt").write_text("ft-test-1\n")
    assert run_cli(workspace, "bump") == 0
    manifest = json.loads((workspace / "small-model.json").read_text())
    assert manifest["revision"] == "ft-test-1" and manifest["usefulScore"] == 5
    assert manifest["exportBackend"] == "optimum"
    assert run_cli(workspace, "bump", "--revision", "explicit-2") == 0
    assert json.loads((workspace / "small-model.json").read_text())["revision"] == "explicit-2"


def test_gate_command_exits_nonzero_when_rejected(workspace, monkeypatch):
    report = {"fixed": {"items": [{"expect": "answer", "label": "partial"}] * 5}, "auto": {"items": []}}
    (workspace / "artifacts").mkdir()
    (workspace / "artifacts" / "eval-report.json").write_text(json.dumps(report))
    monkeypatch.setattr(cli, "_previous_report", lambda: (lambda repo, rev: None))
    with pytest.raises(SystemExit, match="gate rejected"):
        run_cli(workspace, "gate")


def test_ft_min_useful_environment_variable_feeds_the_gate(workspace, monkeypatch):
    report = {"fixed": {"items": [{"expect": "answer", "label": "faithful"}] * 3 + [{"expect": "answer", "label": "partial"}] * 2}, "auto": {"items": []}}
    (workspace / "artifacts").mkdir()
    (workspace / "artifacts" / "eval-report.json").write_text(json.dumps(report))
    monkeypatch.setattr(cli, "_previous_report", lambda: (lambda repo, rev: None))
    monkeypatch.setenv("FT_MIN_USEFUL", "4")
    with pytest.raises(SystemExit):
        run_cli(workspace, "gate")
    monkeypatch.setenv("FT_MIN_USEFUL", "3")
    assert run_cli(workspace, "gate") == 0


def test_publish_refuses_without_a_passing_gate(workspace):
    (workspace / "artifacts").mkdir()
    (workspace / "artifacts" / "eval-report.json").write_text(json.dumps({"gate": None}))
    with pytest.raises(SystemExit, match="no passing gate"):
        run_cli(workspace, "publish")


def test_dataset_command_writes_jsonl_through_a_stub_bridge(workspace, monkeypatch):
    from local_rag_ft.bridge import Bridge

    def render(self, requests):
        return {r["id"]: ("SYS", f"QUESTION:\n{r['query']}") for r in requests}

    monkeypatch.setattr(Bridge, "render", render)
    monkeypatch.setattr(Bridge, "from_project", classmethod(lambda cls, project: cls(["x"], project.config_path, project.corpus_path)))
    assert run_cli(workspace, "dataset") == 0
    rows = [json.loads(line) for line in (workspace / "artifacts" / "train.jsonl").read_text().splitlines()]
    assert rows and (workspace / "artifacts" / "heldout.jsonl").exists()
    with pytest.raises(SystemExit, match="teacher"):
        run_cli(workspace, "dataset", "--teacher")


def test_config_errors_exit_with_code_two(tmp_path, capsys):
    assert cli.main(["gate", "--config", str(tmp_path / "missing.json")]) == 2
    assert "error:" in capsys.readouterr().err
