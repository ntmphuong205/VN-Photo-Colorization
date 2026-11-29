# Thân kernel "vnc-data-summary" (CPU, vài giây).
# Output của vnc-prepare-data có >30k file nên API Kaggle liệt kê/tải bị rate-limit.
# Kernel này đọc output đó (kernel_sources) và chỉ xuất splits/ + summary.json (vài chục file).
import json
import shutil
from collections import defaultdict
from glob import glob
from pathlib import Path

hits = sorted(glob("/kaggle/input/**/splits/coco_report.json", recursive=True))
if not hits:
    raise SystemExit("Không thấy output của vnc-prepare-data")
data = Path(hits[0]).parents[1]
print("Data root:", data)

out = Path("/kaggle/working")
shutil.copytree(data / "splits", out / "splits", dirs_exist_ok=True)

count, size = defaultdict(int), defaultdict(int)
for f in data.rglob("*"):
    if f.is_file():
        key = "/".join(f.relative_to(data).parts[:2])
        count[key] += 1
        size[key] += f.stat().st_size
summary = {
    "dirs": {k: {"files": count[k], "MB": round(size[k] / 1e6, 1)} for k in sorted(count)},
    "total_GB": round(sum(size.values()) / 1e9, 3),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
