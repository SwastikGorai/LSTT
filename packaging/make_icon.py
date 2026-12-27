"""Generate build/lstt.ico from the tray icon drawing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lstt.app import IDLE, _make_icon  # noqa: E402

out = ROOT / "build" / "lstt.ico"
out.parent.mkdir(parents=True, exist_ok=True)
_make_icon(IDLE).save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64)])
print(out)
