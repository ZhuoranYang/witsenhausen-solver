"""Execute the tutorial with the same namespace a notebook reader would use."""

from pathlib import Path
import re


def test_algorithm_walkthrough():
    path = Path("docs/algorithm.md")
    blocks = re.findall(r"```python\n(.*?)\n```", path.read_text(), re.S)
    assert len(blocks) >= 15
    namespace = {}
    for i, block in enumerate(blocks, 1):
        exec(compile(block, f"{path} (Python block {i})", "exec"), namespace)
    assert abs(namespace["integration_se"] - 0.0002358) < 1e-7
