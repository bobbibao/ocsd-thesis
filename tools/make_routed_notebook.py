"""Pack the H4/paper inputs first. After publishing the bundle, use --revision to build notebook 14."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import nbformat

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('assets/heldout_v4')
SELECTION = DATA / 'selection.json'
SCRIPTS = ('make_notebooks', 'routed_holdout', 'routed_candidate', 'routed_generation',
           'routed_placement', 'paper_dense_inputs', 'donor_replay', 'donor_holdout')


def bundle():
    declared = json.loads((ROOT / DATA / 'manifest.json').read_text())
    inputs = [DATA / p for p in declared]
    if not all(re.fullmatch(r'quickdraw/h4_qd_8p_(simple|medium|complex)_00[01]/(sketch\.png|scene\.json|masks\.npz|obj_\d\d\.png)', p)
               for p in declared):
        raise ValueError('Unexpected H4 asset in the manifest')
    for p in inputs:
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != declared[p.relative_to(DATA).as_posix()]:
            raise ValueError(f'H4 file changed: {p}')
    files = [*(p.relative_to(ROOT) for p in (ROOT / 'ocsd').glob('*.py')),
             *(Path('tools') / f'{mod}.py' for mod in SCRIPTS), *inputs, SELECTION,
             DATA/'manifest.json', DATA/'protocol.json', Path('assets/heldout_v3/tuned_paper_v2.json'),
             Path('assets/paper_v3/expected_scenes.json'), Path('docs/paper3_20261105/run_manifest.json'),
             Path('requirements-colab.txt'), *(Path('assets/dense_sd15_v1')/name for name in
                                              ('provenance.json','reference.csv','paper_inputs.zip'))]
    buf = io.BytesIO()
    with ZipFile(buf, 'w') as z:
        for path in sorted(files):
            z.writestr(ZipInfo(path.as_posix()), (ROOT/path).read_bytes(),
                       compress_type=ZIP_STORED if path.suffix == '.zip' else ZIP_DEFLATED)
        z.writestr(ZipInfo('tools/__init__.py'), b'')
    return buf.getvalue()


INTRO = """# Kiểm chứng OCSD trên cảnh có từ 8 vật thể

Chọn GPU L4 hoặc A100 và **Runtime → Run all**. Cho phép kết nối Google Drive khi Colab yêu cầu. Phác thảo, cấu hình và điểm của các phương pháp so sánh đều đã có trong gói dữ liệu. Nếu phiên ngắt, mở cùng notebook và chạy lại để tiếp tục từ các kết quả đã lưu.

Cấu hình đã khóa sửa tối đa bốn vị trí do CLIP xếp hạng rồi sinh lại mẫu M2 cho vật thể Grounding DINO vẫn báo thiếu. OPR phát triển H2 đạt **78,82%**. H4 là phép kiểm chứng tùy chọn trên sáu cảnh mới, mỗi cảnh hai seed. Đối chứng chính là OCSD sửa các vị trí thiếu bằng mẫu M2 đã định khung, từng đạt 73,26% trên H2. OWLv2 chấm ảnh toàn cảnh của cả hai phương pháp trên H4.

Nếu OPR trung bình theo cảnh vượt 80% và cao hơn đối chứng trên H4, notebook tự chạy tiếp 18 cảnh gốc để đối chiếu thứ hạng. Các phiên bản trung gian đều có điểm riêng. Nhật ký và bộ ảnh đầy đủ ở Google Drive. Tệp tải về chỉ gồm bảng điểm và báo cáo."""

SETUP = """#@title Kết nối GPU và Drive, tải gói đã khóa
from pathlib import Path
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from urllib.request import urlopen
from google.colab import drive, files

if not shutil.which("nvidia-smi"):
    raise RuntimeError("Chọn Runtime → Change runtime type → GPU L4 hoặc A100 rồi Run all.")
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
print("GPU Colab —", gpu)
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive/KLTN_OCSD")
logs = drive_root/"routed_sd15_v1"/"logs"
logs.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
os.environ.update(HF_HOME="/content/hf_cache", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
project = Path("/content") / ("ocsd_routed_" + bundle_sha[:12])
for attempt in range(3):
    try:
        with urlopen(bundle_url, timeout=90) as response:
            packet = response.read()
        if hashlib.sha256(packet).hexdigest() != bundle_sha:
            raise ValueError("Mã SHA-256 của gói dữ liệu khác bản đã khóa.")
        break
    except (OSError, ValueError):
        if attempt == 2:
            raise
        time.sleep(2 ** attempt)
with zipfile.ZipFile(io.BytesIO(packet)) as archive:
    archive.extractall(project)
print("Đã kiểm tra SHA-256 và giải nén dữ liệu trên Colab.")
"""

DEPS = """#@title Cài môi trường tái lập trên máy Colab
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version

def logged(command, name):
    log_path = logs / f"{stamp}_{name}.log"
    print(f"Đang chạy {name}. Nhật ký trên Drive tại {log_path}")
    with log_path.open("a") as log:
        result = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} dừng với mã {result.returncode}. Xem {log_path}")

try:
    if Version(version("torchao")) < Version("0.16.0"):
        logged([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], "torchao")
except PackageNotFoundError:
    pass
logged([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
        "-r", str(project/"requirements-colab.txt")], "cai_moi_truong")
"""

STAGE = """#@title Chạy H4 và tự động so sánh trên 18 cảnh khi H4 đạt
selection = project/"assets/heldout_v4/selection.json"

def run_stage(stage):
    receipt = project/f"receipt_{stage}.txt"
    receipt.unlink(missing_ok=True)
    logged([sys.executable, "-u", "-m", "tools.routed_holdout", "--drive-root", str(drive_root),
            "--stage", stage, "--selection", str(selection), "--receipt", str(receipt)], stage)
    full = Path(receipt.read_text().strip())
    report = json.loads((full.parent/"report.json").read_text())
    print(f"{stage.upper()} — OPR {report['opr']:.2%}. Bộ ảnh và báo cáo đầy đủ trên Drive: {full}")
    return full.parent, report

h4, report_h4 = run_stage("h4")
completed = [h4]

def save_scores(folders):
    target = folders[0].parent / "ocsd_routed_scores.zip"
    tmp = target.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as compact:
        for folder in folders:
            for name in ("report.json", "per_image.csv"):
                compact.write(folder/name, folder.name + "/" + name)
    tmp.replace(target)
    return target

compact = save_scores(completed)
if report_h4["passed"]:
    paper, report_paper = run_stage("paper")
    completed.append(paper)
    compact = save_scores(completed)
    result = report_paper["benchmark"]
    print("Đứng đầu theo OPR trung bình:", result["first_by_mean"], "· Vượt 80%:", result["exceeds_target"])
else:
    print("H4 chưa đạt điều kiện chuyển tiếp. Kết quả đã lưu trên Drive.")
print("Tệp điểm:", compact)
try:
    files.download(str(compact))
except Exception:
    print("Bạn có thể lấy tệp điểm tại đường dẫn Drive ở trên.")
"""


def notebook(sha, url):
    prefix = f'bundle_sha = "{sha}"\nbundle_url = "{url}"\n'
    title, setup = SETUP.split('\n', 1)
    code = [title + '\n' + prefix + setup, DEPS, STAGE]
    cells = [nbformat.v4.new_markdown_cell(INTRO)]
    for source in code:
        ast.parse(source)
        cells.append(nbformat.v4.new_code_cell(source))
    for i, cell in enumerate(cells):
        cell.id = f'routed-stage-{i}'
    book = nbformat.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType':'L4'}, 'kernelspec': {'display_name':'Python 3','name':'python3'}})
    nbformat.validate(book)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', help='Commit that already contains the exact content-addressed bundle')
    args = parser.parse_args()
    data = bundle()
    sha = hashlib.sha256(data).hexdigest()
    path = Path('assets/dense_sd15_v1/colab') / (sha+'.zip')
    if args.revision:
        if not re.fullmatch('[0-9a-f]{40}', args.revision):
            raise ValueError('Pass an immutable 40-character commit')
        archived = subprocess.check_output(['git','show',f'{args.revision}:{path.as_posix()}'], cwd=ROOT)
        if archived != data:
            raise ValueError('Source files differ from the published bundle; rebuild against the frozen revision')
        url = f'https://raw.githubusercontent.com/bobbibao/ocsd-thesis/{args.revision}/{path.as_posix()}'
        dest = ROOT/'notebooks/14_ocsd_routed_h4_paper.ipynb'
        nbformat.write(notebook(sha, url), dest)
        print(dest.relative_to(ROOT), dest.stat().st_size)
    else:
        (ROOT/path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT/path).write_bytes(data)
    print(path, len(data), sha)


if __name__ == '__main__':
    main()
