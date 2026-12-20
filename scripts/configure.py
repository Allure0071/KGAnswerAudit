"""Register a local MetaQA download, accepting nested vanilla folders."""

import sys
from pathlib import Path
from shutil import copyfile

src = Path(sys.argv[1]).resolve()
dst = Path("local/data")
files = ["qa_train.txt", "qa_train_qtype.txt", "qa_dev.txt", "qa_test.txt"]
for h in ("2-hop", "3-hop"):
    for key in files:
        candidates = [src / h / key, src / h / "vanilla" / key]
        path = next((f for f in candidates if f.is_file()), None)
        if not path:
            raise SystemExit(f"Missing {h}/{key} under {src}")
        (dst / h).mkdir(parents=True, exist_ok=True)
        if path.resolve() != (dst / h / key).resolve():
            copyfile(path, dst / h / key)
if (src / "kb.txt").resolve() != (dst / "kb.txt").resolve():
    copyfile(src / "kb.txt", dst / "kb.txt")
Path("local/source.txt").write_text("local/data", encoding="utf8")
print("Run python -m kgaudit.prepare next.")
