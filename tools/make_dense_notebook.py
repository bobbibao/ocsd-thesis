"""Pack the local SD 1.5 study into a single uploadable Colab notebook."""
import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "assets/heldout_v3"
CONFIRM = ROOT / "assets/heldout_v2"
files = [
    *sorted((ROOT / "ocsd").glob("*.py")),
    ROOT / "requirements-colab.txt",
    ROOT / "tools/make_notebooks.py",  # included in the Runner's source fingerprint
    ROOT / "assets/paper_v3/expected_scenes.json",
    ROOT / "assets/xl_paper_v1/protocol.json",
    ROOT / "assets/dense_sd15_v1/provenance.json",
    ROOT / "assets/dense_sd15_v1/reference.csv",
    ROOT / "docs/paper3_20261105/run_manifest.json",
    DEV / "manifest.json",
    DEV / "tuned_paper_v2.json",
    *sorted((DEV / "quickdraw").glob("h3_qd_8p_*/*")),
    CONFIRM / "manifest.json",
    *sorted((CONFIRM / "quickdraw").glob("h2_qd_8p_*/*")),
]
payload = BytesIO()
with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
    for path in files:
        archive.writestr(ZipInfo(path.relative_to(ROOT).as_posix()), path.read_bytes(), compress_type=ZIP_DEFLATED)
packed = payload.getvalue()
code_id = sha256(packed).hexdigest()
intro = """# OCSD trên cảnh có từ 8 vật thể

**Mục tiêu là OPR trên 80% ở nhóm 8+ vật thể.** OCSD đã đo được 62,47% trên 18 cảnh của biểu đồ. Bản sửa M4 và M5 giữ SD 1.5 + ControlNet, hai nhánh và năm module. OPR của bản sửa cần đo bằng ảnh mới.

1. Giữ `STAGE = "dev"`, chọn GPU L4 hoặc A100 và **Runtime → Run all**. Notebook sinh 36 ảnh trên sáu cảnh để so OCSD cũ với hai cấu hình tinh chỉnh 3 hoặc 6 bước. OWLv2 chấm OPR theo cảnh. Khi OPR bằng nhau, chọn mIoU cao hơn, sau đó ưu tiên 6 bước.
2. Nếu cấu hình đã chọn vượt 80% và vượt OCSD cũ trên cùng sáu cảnh, notebook khóa cấu hình và sinh thêm 12 ảnh trên sáu cảnh khác. Cả hai lượt dùng seed 0 và 1. Nếu một lượt chưa vượt ngưỡng, notebook dừng và lưu điểm.
3. Khi cả hai lượt đạt, chọn `STAGE = "paper"` để đo 18 cảnh × 2 seed. Bước này cần bộ phác thảo gốc ở `MyDrive/KLTN_OCSD/data/benchmarks/quickdraw`. File `report.json` cho biết OPR thực đo có vượt 80% và có đứng đầu biểu đồ hay không.

Kết quả được giữ ở `MyDrive/KLTN_OCSD/dense_sd15_v1/` để chạy tiếp. Notebook tải về một ZIP nhỏ chứa quyết định và các bảng điểm đã có. Chế độ `check` trên CPU chỉ xác minh dữ liệu và điểm cũ.
"""
setup = '''#@title Kết nối dữ liệu và chuẩn bị môi trường
from google.colab import drive
from pathlib import Path
import os
import shutil
import subprocess
import sys

STAGE = "dev"  #@param ["dev", "paper", "check"]
DRIVE_ROOT = "/content/drive/MyDrive/KLTN_OCSD"  #@param {type:"string"}
if STAGE != "check":
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Chọn Runtime → Change runtime type → GPU L4 hoặc A100, rồi Run all.")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    drive.mount("/content/drive")
os.environ["HF_HOME"] = "/content/hf_cache"
'''
bundle = f'''#@title Nạp mã OCSD và các cảnh phát triển
import base64
import hashlib
import io
import zipfile

code_id = "{code_id}"
data = base64.b64decode("{base64.b64encode(packed).decode('ascii')}")
assert hashlib.sha256(data).hexdigest() == code_id
project = Path("/content") / ("ocsd_dense_" + code_id[:12])
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(project)
# PEFT 0.21 checks torchao during M3 even when training ordinary LoRA.
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version
try:
    if Version(version("torchao")) < Version("0.16.0"):
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
except PackageNotFoundError:
    pass
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(project / "requirements-colab.txt")], check=True)
'''
run = '''#@title Chạy thực nghiệm và xem kết quả
# Mỗi lần chạy dùng tiến trình mới để nạp đúng phiên bản thư viện.
worker = """from pathlib import Path
import sys
from ocsd.dense_study import run
result = run(sys.argv[1], sys.argv[2])
if result:
    Path(sys.argv[3]).write_text(str(result))
"""
receipt = project / "last_result.txt"
subprocess.run([sys.executable, "-u", "-c", worker, DRIVE_ROOT, STAGE, str(receipt)], cwd=project, check=True)
if STAGE != "check":
    from google.colab import files
    folder = Path(receipt.read_text()).parent
    bundle_path = folder / f"ocsd_dense_{STAGE}_scores.zip"
    reports = [folder / name for name in ("selection.json", "confirmation.json", "report.json")]
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in reports + sorted(folder.glob("*/scores/quickdraw/per_image_*.csv")):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    print(f"Bản lưu trên Drive: {bundle_path}")
    try:
        files.download(str(bundle_path))
    except Exception:
        print("Mở đường dẫn trên Drive để lấy ZIP kết quả.")
'''
n = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(intro)] + [nb.v4.new_code_cell(c) for c in (setup, bundle, run)])
for i, cell in enumerate(n.cells):
    cell.id = f"dense-{i}"
n.metadata = {"accelerator": "GPU", "colab": {"gpuType": "L4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}
nb.validate(n)
nb.write(n, ROOT / "notebooks/07_ocsd_dense.ipynb")
