from pathlib import Path


class PromptLoader:
    def __init__(self, prompts_path: Path | str) -> None:
        self.prompts_path = Path(prompts_path)

    def load(self, name: str) -> str:
        return (self.prompts_path / f"{name}.txt").read_text(encoding="utf-8")
