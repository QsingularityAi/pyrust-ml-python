"""Create the Python-version-selecting pip requirements file from release wheels."""

from pathlib import Path
from hashlib import sha256

root = Path(__file__).resolve().parents[1]
version = "0.2.2"
url = f"https://github.com/QsingularityAi/pyrust-ml-python/releases/download/v{version}"
lines = [
    "# Standard CPython on Apple Silicon. NumPy is installed by pip when necessary."
]
for minor in range(11, 15):
    (wheel,) = (root / "dist").glob(
        f"pyrust_ml-{version}-cp3{minor}-cp3{minor}-*_arm64.whl"
    )
    digest = sha256(wheel.read_bytes()).hexdigest()
    lines.append(
        f'pyrust-ml @ {url}/{wheel.name}#sha256={digest} ; python_version == "3.{minor}"'
    )
(root / "install.txt").write_text("\n".join(lines) + "\n")
