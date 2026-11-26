import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".ultralytics")

from src.pipeline.detector import WildlifeDetector

det = WildlifeDetector()
presets = {
    'elephant': Path(r'D:\PythonProject object detection\final_data\test\images\0299.jpg'),
    'zebra': Path(r'D:\PythonProject object detection\final_data\test\images\0300.jpg'),
    'buffalo': Path(r'D:\PythonProject object detection\final_data\test\images\0017.jpg'),
    'rhino': Path(r'D:\PythonProject object detection\final_data\test\images\0758.jpg'),
    'deer': Path('data/raw/deer/real_000.jpg'),
    'wolf': Path('data/raw/wolf/real_000.jpg')
}

print("=" * 65)
print(" TESTING RHINO SAMPLES FROM TEST SET")
print("=" * 65)
lbl_dir = Path(r"D:\PythonProject object detection\final_data\test\labels")
img_dir = Path(r"D:\PythonProject object detection\final_data\test\images")
rhinos = []
for f in sorted(lbl_dir.glob("*.txt")):
    for line in f.read_text().strip().split("\n"):
        if line.strip().startswith("2 "):
            cand_img = img_dir / (f.stem + ".jpg")
            if cand_img.exists():
                rhinos.append(cand_img)
            break
    if len(rhinos) >= 5:
        break

for rf in rhinos:
    res = det.detect(rf)
    print(f"File {rf.name:<12} -> Detected: {res['species'].upper():<10} | Conf: {res['confidence']}% | Top 3: {[c['species'] for c in res['candidates'][:3]]}")

print(" VERIFYING 19-SPECIES WILDGUARD AI DETECTOR")
print("=" * 65)
print(" TESTING RHINO SAMPLES FROM TEST SET")
print("=" * 65)
lbl_dir = Path(r"D:\PythonProject object detection\final_data\test\labels")
img_dir = Path(r"D:\PythonProject object detection\final_data\test\images")
rhinos = []
for f in sorted(lbl_dir.glob("*.txt")):
    for line in f.read_text().strip().split("\n"):
        if line.strip().startswith("2 "):
            cand_img = img_dir / (f.stem + ".jpg")
            if cand_img.exists():
                rhinos.append(cand_img)
            break
    if len(rhinos) >= 5:
        break

for rf in rhinos:
    res = det.detect(rf)
    print(f"File {rf.name:<12} -> Detected: {res['species'].upper():<10} | Conf: {res['confidence']}% | Top 3: {[c['species'] for c in res['candidates'][:3]]}")

for name, p in presets.items():
    if p.exists():
        res = det.detect(p)
        cands = [f"{c['species']}({c['confidence']}%)" for c in res.get('candidates', res.get('top_candidates', []))]
        box = res['bounding_box']
        print(f"[{name.upper():<8}] -> Detected: {res['species'].upper():<10} | Conf: {res['confidence']}% | Box: {box}")
        print(f"             Top Candidates: {', '.join(cands)}")
print("=" * 65)
print(" TESTING RHINO SAMPLES FROM TEST SET")
print("=" * 65)
lbl_dir = Path(r"D:\PythonProject object detection\final_data\test\labels")
img_dir = Path(r"D:\PythonProject object detection\final_data\test\images")
rhinos = []
for f in sorted(lbl_dir.glob("*.txt")):
    for line in f.read_text().strip().split("\n"):
        if line.strip().startswith("2 "):
            cand_img = img_dir / (f.stem + ".jpg")
            if cand_img.exists():
                rhinos.append(cand_img)
            break
    if len(rhinos) >= 5:
        break

for rf in rhinos:
    res = det.detect(rf)
    print(f"File {rf.name:<12} -> Detected: {res['species'].upper():<10} | Conf: {res['confidence']}% | Top 3: {[c['species'] for c in res['candidates'][:3]]}")

