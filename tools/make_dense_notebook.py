"""Build the SD 1.5 Colab launcher and its separately downloadable study files."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fixed", action="store_true", help="build the locked M5 verification notebook")
fixed = parser.parse_args().fixed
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
bundle_path = Path("assets/dense_sd15_v1/colab") / f"{code_id}.zip"
(ROOT / bundle_path).parent.mkdir(parents=True, exist_ok=True)
(ROOT / bundle_path).write_bytes(packed)
bundle_url = f"https://raw.githubusercontent.com/bobbibao/ocsd-thesis/main/{bundle_path.as_posix()}"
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
import hashlib
import io
import zipfile
from urllib.request import urlopen

code_id = "{code_id}"
bundle_url = "{bundle_url}"
with urlopen(bundle_url, timeout=60) as response:
    data = response.read()
if hashlib.sha256(data).hexdigest() != code_id:
    raise ValueError("Gói tải về không khớp bản đã khóa. Hãy chạy lại ô này để tải lại.")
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
    reports = [folder / name for name in ("protocol.json", "selection.json", "confirmation.json", "report.json")]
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
if fixed:
    intro = """# Kiểm chứng OCSD trên cảnh có từ 8 vật thể

**Giả thuyết được khóa trước khi sinh ảnh.** Khi M5 phát hiện thiếu vật thể, dùng một mẫu M2 khác cho đúng vật thể ấy có thể giúp OWLv2 nhận ra nhiều vật thể hơn. Hai nhánh, M1–M5, SD 1.5 + ControlNet và cường độ M4 0,20 của hai cấu hình đối chứng cơ chế đã cố định. Điểm đo trước đây là 62,47%. Mục tiêu của ứng viên là vượt 80%.

**Bằng chứng trước Colab.** Trên chín cảnh lưu dạng JPEG 384 px, một phép ghép thử dùng Grounding DINO để chọn vùng và mượn nội dung từ ảnh Collage. OWLv2 chấm 63,40% trước sửa, 67,13% sau sửa và 65,90% nếu chỉ nhận các lần sửa được Grounding DINO xác nhận tăng số vật thể mà vẫn giữ các vật thể cũ. Phép thử này đo tác dụng của sửa vùng trên ảnh lưu trữ. OPR của cấu hình OCSD đầy đủ còn chờ đo. [Báo cáo và dữ liệu](https://github.com/bobbibao/ocsd-thesis/blob/main/reports/Gi%E1%BB%AF%20v%E1%BA%ADt%20th%E1%BB%83%20trong%20OCSD.md)

1. Chọn GPU L4 hoặc A100, giữ `STAGE = "dev"` rồi **Runtime → Run all**. Notebook ghi `protocol.json` trước khi nạp mô hình. Sáu cảnh × hai seed × ba phương pháp cho 36 ảnh. Ba phương pháp là OCSD trên biểu đồ, M5 dùng lại mẫu M2 ban đầu và M5 dùng mẫu M2 thay thế. OWLv2 chấm cả ba. Kết quả cho biết những vật thể nào được khôi phục và những vật thể nào bị mất.
2. Nếu ứng viên đã định trước vượt cả 80% và OCSD cũ, notebook kiểm chứng tiếp trên sáu cảnh khác × hai seed. Cấu hình dùng mẫu ban đầu chỉ dùng để đo tác dụng của việc đổi mẫu. Dù cấu hình này được điểm cao hơn, notebook vẫn giữ nguyên ứng viên đã đăng ký. Khi một lượt chưa đạt, notebook lưu điểm và dừng.
3. Khi cả hai lượt đạt, chọn `STAGE = "paper"` và **Run all** để đo 18 cảnh × hai seed của biểu đồ. Bước này đọc phác thảo từ `MyDrive/KLTN_OCSD/data/benchmarks/quickdraw`. File `report.json` chứa OPR, khoảng bootstrap theo cảnh và chênh lệch ghép cặp với từng phương pháp.

Kết quả ở `MyDrive/KLTN_OCSD/instance_sd15_v1/`. Notebook tải về ZIP bảng điểm. Chế độ `check` trên CPU xác minh dữ liệu đầu vào và điểm gốc."""
    run = run.replace("run(sys.argv[1], sys.argv[2])", "run(sys.argv[1], sys.argv[2], fixed=True)")
n = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(intro)] + [nb.v4.new_code_cell(c) for c in (setup, bundle, run)])
for i, cell in enumerate(n.cells):
    cell.id = f"dense-{i}"
n.metadata = {"accelerator": "GPU", "colab": {"gpuType": "L4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}
nb.validate(n)
filename = "08_ocsd_instances.ipynb" if fixed else "07_ocsd_dense.ipynb"
nb.write(n, ROOT / "notebooks" / filename)
