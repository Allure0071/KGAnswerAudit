"""Regenerate the historical exclusion sets before deriving V2 cohorts."""

from pathlib import Path
from shutil import copyfile

from kgaudit import audit, prepare

from . import split


def main():
    old = Path("local/v1")
    old.mkdir(exist_ok=True)
    # V1 writes timing summaries; keep the published reference files intact.
    refs = [Path("reproduction") / name for name in ("audit.json", "split.json")]
    saved = [f.read_bytes() for f in refs]
    try:
        prepare.prepare()
        audit.check()
        for part in ["train", "dev", "test", "probes"]:
            copyfile("local/" + part + ".json", old / (part + ".json"))
    finally:
        for f, b in zip(refs, saved):
            f.write_bytes(b)
    split.prepare()


if __name__ == "__main__":
    main()
