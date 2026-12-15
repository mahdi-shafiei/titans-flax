"""Verify executable Python code blocks in README.md with Sybil.

Every ``python`` fence in ``README.md`` is parsed by Sybil using
``CodeBlockParser`` and ``SkipParser`` (which honors invisible
``<!-- skip: next -->`` HTML comments on heavy training, benchmark, or
fragment blocks). Non-skipped blocks execute in document order inside an
isolated temporary working directory and shared page namespace.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import tempfile

import pytest
from sybil import Example, Sybil
from sybil.evaluators.python import PythonEvaluator
from sybil.parsers.markdown import CodeBlockParser, SkipParser

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
EXPECTED_EXECUTED_BLOCKS = 4


def _run_markdown_examples(markdown_path: Path) -> list[int]:
    """Execute all non-skipped Python blocks in ``markdown_path`` via Sybil.

    Args:
        markdown_path: Path to the Markdown document to evaluate.

    Returns:
        Line numbers of the Python code blocks that actually executed.
    """
    python_evaluator = PythonEvaluator()
    executed_lines: list[int] = []

    def _evaluate_and_record(example: Example) -> None:
        python_evaluator(example)
        executed_lines.append(example.line)

    sybil = Sybil(
        parsers=[
            CodeBlockParser(language="python", evaluator=_evaluate_and_record),
            SkipParser(),
        ],
        path=str(markdown_path.parent),
        patterns=[markdown_path.name],
    )
    document = sybil.parse(markdown_path)

    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        contextlib.chdir(tmp_dir),
    ):
        for example in document.examples():
            example.evaluate()

    return executed_lines


def test_readme_python_examples_execute() -> None:
    """Quick-start and language-modeling README Python blocks run without error."""
    assert README_PATH.is_file(), f"Missing README at {README_PATH}"
    executed_lines = _run_markdown_examples(README_PATH)
    assert len(executed_lines) == EXPECTED_EXECUTED_BLOCKS, (
        f"Expected {EXPECTED_EXECUTED_BLOCKS} executed README Python blocks, "
        f"got {len(executed_lines)} at lines {executed_lines}"
    )


def test_sybil_runner_fails_on_broken_example(tmp_path: Path) -> None:
    """Positive control: a failing Python block in Markdown fails evaluation."""
    broken_doc = tmp_path / "BROKEN.md"
    broken_doc.write_text(
        "# Broken Example\n\n```python\nassert 1 == 2, 'deliberate failure'\n```\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="deliberate failure"):
        _run_markdown_examples(broken_doc)


def test_sybil_runner_honors_html_skip_directive(tmp_path: Path) -> None:
    """Invisible HTML skip directives skip heavy blocks while running others."""
    doc = tmp_path / "SKIP.md"
    doc.write_text(
        "\n".join(
            [
                "# Skip Test",
                "",
                "```python",
                "value = 21 * 2",
                "assert value == 42",
                "```",
                "",
                "<!-- skip: next -->",
                "```python",
                "raise RuntimeError('should be skipped')",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    executed_lines: list[int] = _run_markdown_examples(doc)
    assert len(executed_lines) == 1
