"""Build the flat upload ZIP: solution.py, recon_*.py, params.json (+README.md)."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "submission.zip"
    files = [ROOT / "solution.py", ROOT / "params.json", *sorted(ROOT.glob("recon_*.py"))]
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            assert f.suffix in {".py", ".json", ".txt", ".md"} and f.stat().st_size < 2 * 2**20
            info = zipfile.ZipInfo(f.name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, f.read_bytes())
    print(out, [f.name for f in files])


if __name__ == "__main__":
    main()
