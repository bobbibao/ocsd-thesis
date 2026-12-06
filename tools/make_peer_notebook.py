"""Build the frozen H5 verification bundle, then publish notebook 15 with --revision."""
import argparse
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import nbformat

from tools.make_routed_notebook import DEPS, ROOT, SCRIPTS, SETUP


H5 = Path('assets/heldout_v5')
H4 = Path('assets/heldout_v4')
DENSE = Path('assets/dense_sd15_v1')
H2 = Path('reports/m5_peer_dev')
DEST = ROOT / 'notebooks/15_ocsd_peer_h5_paper.ipynb'


def bundle():
    manifest = json.loads((ROOT / H5 / 'manifest.json').read_bytes())
    files = set()
    for name, sha in manifest.items():
        if not re.fullmatch(r'quickdraw/h5_qd_8p_(simple|medium|complex)_00[0-3]/(sketch\.png|scene\.json|masks\.npz|obj_\d\d\.png)', name):
            raise ValueError(f'Unexpected H5 input {name}')
        path = H5 / name
        if sha256((ROOT / path).read_bytes()).hexdigest() != sha:
            raise ValueError(f'H5 input changed: {path}')
        files.add(path)

    files.update(p.relative_to(ROOT) for p in (ROOT / 'ocsd').glob('*.py'))
    files.update(Path('tools') / f'{m}.py' for m in (*SCRIPTS, 'peer_instance', 'peer_holdout'))
    files.update(H5 / f for f in ('manifest.json', 'protocol.json', 'selection.json', 'source_lock.json'))
    files.add(H4 / 'selection.json')
    files.update(H2 / f for f in ('lock.json', 'score.json', 'independent_cpu.json'))
    files.update(DENSE / f for f in ('provenance.json', 'reference.csv', 'paper_inputs.zip'))
    files.update(map(Path, ('assets/heldout_v3/tuned_paper_v2.json', 'assets/paper_v3/expected_scenes.json',
                            'docs/paper3_20261105/run_manifest.json', 'requirements-colab.txt')))

    buf = BytesIO()
    with ZipFile(buf, 'w') as archive:
        for path in sorted(files):
            archive.writestr(ZipInfo(path.as_posix()), (ROOT / path).read_bytes(),
                             compress_type=ZIP_STORED if path.suffix == '.zip' else ZIP_DEFLATED)
        archive.writestr(ZipInfo('tools/__init__.py'), b'')
    return buf.getvalue()


INTRO = """# Kiểm chứng OCSD trên cảnh có từ 8 vật thể

Chọn GPU **L4 hoặc A100**, bấm **Runtime → Run all** và cấp quyền Google Drive. Nếu Colab ngắt phiên, mở lại cùng notebook và chạy lại với cùng Drive. Khi hoàn tất, gửi tệp **ocsd_peer_results.zip**.

Bản OCSD dùng SD 1.5 + ControlNet, giữ hai nhánh và năm mô-đun. Ở M5, một vật thể đã sinh trong cảnh có thể làm mẫu để sửa tối đa hai vị trí cùng lớp. Trên sáu cảnh phát triển H2, OPR trung bình theo cảnh là 82,75% so với 78,82% của bản trước. H5 kiểm chứng trên 12 phác thảo mới, mỗi phác thảo hai seed. OWLv2 chấm toàn ảnh sau khi đã khóa các quyết định và ảnh cuối.

Nếu OPR H5 vượt 80% và cao hơn bản trước trên cùng đầu vào, notebook tự chạy 18 cảnh gốc để so sánh với các phương pháp trong khóa luận. Điểm và ảnh đầy đủ được lưu trên Drive. GPU của Colab thực hiện toàn bộ quá trình sinh ảnh và chấm điểm."""


STAGE = """#@title Kiểm chứng H5 và so sánh trên bộ gốc khi đạt điều kiện
selection = project / "assets/heldout_v5/selection.json"

def run_stage(stage):
    receipt = project / f"receipt_{stage}.txt"
    receipt.unlink(missing_ok=True)
    logged([sys.executable, "-u", "-m", "tools.peer_holdout", "--drive-root", str(drive_root),
            "--stage", stage, "--selection", str(selection), "--receipt", str(receipt)], stage)
    archive = Path(receipt.read_text().strip())
    report = json.loads((archive.parent / "report.json").read_bytes())
    print(f"{stage.upper()} · OPR {report['opr']:.2%}")
    return archive, report

def collect(archives):
    target = archives[0].parent.parent / "ocsd_peer_results.zip"
    partial = target.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for archive in archives:
            stage = archive.parent.name
            output.write(archive, f"{stage}_results.zip", compress_type=zipfile.ZIP_STORED)
            for name in ("report.json", "per_image.csv"):
                output.write(archive.parent / name, f"{stage}/{name}")
    partial.replace(target)
    return target

h5, report = run_stage("h5")
result_file = collect([h5])
if report["passed"]:
    paper, paper_report = run_stage("paper")
    result_file = collect([h5, paper])
    comparison = paper_report["benchmark"]
    print("Đứng đầu theo OPR trung bình:", comparison["first_including_four_redraw"], "· Vượt 80%:", comparison["exceeds_target"])
else:
    print("Đã hoàn tất H5. Kết quả chưa đạt ngưỡng để mở bộ so sánh gốc.")

print("Gửi tệp này:", result_file)
try:
    files.download(str(result_file))
except Exception:
    print("Mở Google Drive và tải tệp theo đường dẫn ở trên.")
"""


def notebook(sha, url):
    title, body = SETUP.split('\n', 1)
    body = body.replace('"routed_sd15_v1"', '"peer_sd15_v1"').replace('"ocsd_routed_"', '"ocsd_peer_"')
    setup = f'{title}\nbundle_sha = "{sha}"\nbundle_url = "{url}"\n{body}'
    cells = [nbformat.v4.new_markdown_cell(INTRO)]
    for code in (setup, DEPS, STAGE):
        ast.parse(code)
        cells.append(nbformat.v4.new_code_cell(code))
    for i, cell in enumerate(cells):
        cell.id = f'peer-stage-{i}'
    book = nbformat.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'L4'}, 'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}})
    nbformat.validate(book)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', help='Immutable published commit containing the bundle')
    args = parser.parse_args()
    data = bundle()
    sha = sha256(data).hexdigest()
    path = DENSE / 'colab' / (sha + '.zip')
    if args.revision:
        if not re.fullmatch('[0-9a-f]{40}', args.revision):
            raise ValueError('Expected an immutable Git commit')
        if subprocess.check_output(['git', 'show', f'{args.revision}:{path.as_posix()}'], cwd=ROOT) != data:
            raise ValueError('Bundle differs from the published version')
        url = f'https://raw.githubusercontent.com/bobbibao/ocsd-thesis/{args.revision}/{path.as_posix()}'
        nbformat.write(notebook(sha, url), DEST)
        print(DEST.name, DEST.stat().st_size)
    else:
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_bytes(data)
    print(path.as_posix(), len(data))


if __name__ == '__main__':
    main()
