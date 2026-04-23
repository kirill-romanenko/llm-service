from pathlib import Path

from src.application.services.prompts import PromptLoader


def test_prompt_loader_reads_text(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "writer.txt").write_text("hello", encoding="utf-8")

    loader = PromptLoader(prompts_dir)

    assert loader.load("writer") == "hello"
