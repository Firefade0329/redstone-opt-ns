"""The documents say what is in the repository."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "machines").rglob("*.md"))]


def test_the_list_of_designs_is_up_to_date():
    r = subprocess.run([sys.executable, ROOT / "scripts/catalog.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, f"{r.stdout}run python scripts/catalog.py"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_lead_somewhere(page):
    text = page.read_text(encoding="utf-8")
    links = [x for x in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text) if "://" not in x]
    missing = [x for x in links if not (page.parent / x).exists()]
    assert not missing
    # files named in running text, such as `src/solver/lns.py`
    named = re.findall(r"`((?:src|scripts|tests|configs|docs|rust)/[\w./-]+\.\w+)`", text)
    assert not [x for x in named if not (ROOT / x).exists()]
