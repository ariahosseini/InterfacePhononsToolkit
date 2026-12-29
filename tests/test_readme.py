"""README.md: its code runs, and its links and images point to files that exist"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
TEXT = (ROOT / 'README.md').read_text(encoding='utf-8')
CODE = re.findall(r'```python\n(.*?)```', TEXT, re.DOTALL)


@pytest.mark.parametrize('code', CODE, ids=range(len(CODE)))
def test_code_runs(code, monkeypatch):
    monkeypatch.chdir(ROOT)
    exec(compile(code, 'README.md', 'exec'), {})


def test_links_and_images_exist():
    prose = re.sub(r'```.*?```', '', TEXT, flags=re.DOTALL)
    targets = re.findall(r'\]\(([^)]+)\)', prose)
    anchors = {'#' + re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')
               for title in re.findall(r'^#+ (.+)$', prose, re.MULTILINE)}
    for target in targets:
        if target.startswith('#'):
            assert target in anchors
        elif not target.startswith('https://'):
            assert (ROOT / target).exists(), target
