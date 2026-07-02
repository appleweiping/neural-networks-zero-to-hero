"""Download the datasets used across the repo so it is reproducible without
committing large / third-party data files.

Files fetched into ``data/``:
  - names.txt        : ~32k names, used by the makemore models.
  - input.txt        : tiny-shakespeare, used by the GPT model.

Run:
    python scripts/get_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import Request, urlopen

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FILES = {
    "names.txt": "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt",
    "input.txt": "https://raw.githubusercontent.com/karpathy/ng-video-lecture/master/input.txt",
}


def download(url: str, dest: Path) -> None:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (csdiy get_data)"})
    with urlopen(req, timeout=60) as resp:  # noqa: S310 - trusted raw.githubusercontent URL
        data = resp.read()
    dest.write_bytes(data)


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = DATA_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {name} already present ({dest.stat().st_size} bytes)")
            continue
        print(f"[get ] {name} <- {url}")
        download(url, dest)
        print(f"[ok  ] {name} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
