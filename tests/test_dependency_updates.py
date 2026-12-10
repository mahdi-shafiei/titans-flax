"""Dependency updates arrive through maintainer pull requests, never from a bot.

A version-update bot opens pull requests against ``main`` on its own schedule. None is configured
in this repository. Dependabot alerts stay on: they report advisories and open nothing.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_automated_dependency_update_bots_are_configured() -> None:
    """No Dependabot or Renovate configuration exists, so no bot opens version-update PRs."""
    dependabot_files = sorted(
        path.name for path in (ROOT / ".github").glob("dependabot.y*ml")
    )
    renovate_files = sorted(
        [
            *(path.name for path in (ROOT / ".github").glob("renovate.json*")),
            *(path.name for path in ROOT.glob("renovate.json*")),
            *(path.name for path in ROOT.glob(".renovaterc*")),
        ]
    )
    assert dependabot_files == []
    assert renovate_files == []
