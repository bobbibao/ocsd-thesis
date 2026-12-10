"""Build the content-addressed H7 Colab 17 bundle and publish notebooks/17_ocsd_h7_paper.ipynb with --revision."""
import argparse
import ast
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import nbformat
from tools.make_routed_notebook import DEPS, ROOT, SETUP

H7 = Path('assets/heldout_v7')
DEV = Path('reports/m5_v17_dev')
BUNDLES = Path('assets/dense_sd15_v1/colab')
BOOK = Path('notebooks/17_ocsd_h7_paper.ipynb')
TOOL_MODULES = (
    'sketch_harmonized',
    'v17_holdout',
    'canonical_library',
    'canonical_plate',
    'canonical_repair',
    'grounded_rank',
    'peer_instance',
    'routed_generation',
    'routed_placement',
    'paper_dense_inputs',
    'donor_holdout',
    'donor_replay',
    'make_notebooks',
)


def bundle() -> bytes:
    manifest = json.loads((ROOT / H7 / 'manifest.json').read_bytes())
    selection = json.loads((ROOT / H7 / 'selection.json').read_bytes())
    files = {}

    for rel, sha in manifest.items():
        if not re.fullmatch(r'quickdraw/h7_qd_8p_(simple|medium|complex)_00[0-3]/(sketch\.png|scene\.json|masks\.npz|obj_\d\d\.png)', rel):
            raise ValueError(f'Unexpected H7 manifest entry: {rel}')
        p = H7 / rel
        raw = (ROOT / p).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Changed H7 input: {p}')
        files[p.as_posix()] = raw

    for rel, sha in selection['files'].items():
        p = Path(rel)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError(f'Invalid path in selection.json: {rel}')
        raw = (ROOT / p).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Frozen H7 dependency changed: {rel}')
        files[p.as_posix()] = raw

    extra = [
        *(p.relative_to(ROOT) for p in (ROOT / 'ocsd').glob('*.py')),
        *(Path('tools') / f'{m}.py' for m in TOOL_MODULES),
        H7 / 'selection.json',
        Path('assets/dense_sd15_v1/provenance.json'),
        Path('assets/dense_sd15_v1/reference.csv'),
        Path('assets/dense_sd15_v1/paper_inputs.zip'),
        Path('assets/heldout_v3/tuned_paper_v2.json'),
        Path('assets/paper_v3/expected_scenes.json'),
        Path('docs/paper3_20261105/run_manifest.json'),
        Path('requirements-colab.txt'),
    ]
    for p in extra:
        files[p.as_posix()] = (ROOT / p).read_bytes()

    buf = BytesIO()
    with ZipFile(buf, 'w') as z:
        for name, payload in sorted(files.items()):
            z.writestr(ZipInfo(name), payload, compress_type=ZIP_STORED if name.endswith('.zip') else ZIP_DEFLATED)
        z.writestr(ZipInfo('tools/__init__.py'), b'')
    return buf.getvalue()


STAGE = """#@title Kiểm chứng H7 (>85% OPR) và tự động so sánh trên 18 cảnh gốc khi đạt
def run_stage(stage):
    receipt = project / f"receipt_{stage}.txt"
    receipt.unlink(missing_ok=True)
    logged([sys.executable, "-u", "-m", "tools.v17_holdout", "--drive-root", str(drive_root),
            "--stage", stage, "--receipt", str(receipt)], stage)
    archive = Path(receipt.read_text().strip())
    report = json.loads((archive.parent / "report.json").read_bytes())
    sk = report["sketch_fidelity"]
    st = report["structural_means"]["ocsd_dense"]
    print(f"{stage.upper()} · OPR {report['opr']:.2%} · mIoU {st['miou']:.3f} · RA {st['ra']:.2%} · CountAcc {st['count_acc']:.2%} · SketchIoU {sk['mean_sketch_silhouette_iou']:.3f} ({sk['sketch_guided_fraction']:.1%} M2-sketch)")
    return archive, report

def collect(archives):
    target = archives[0].parent.parent / "ocsd_h7_results.zip"
    partial = target.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for archive in archives:
            stage = archive.parent.name
            output.write(archive, f"{stage}_results.zip", compress_type=zipfile.ZIP_STORED)
            for name in ("report.json", "per_image.csv"):
                output.write(archive.parent / name, f"{stage}/{name}")
    partial.replace(target)
    return target

h7_zip, h7_report = run_stage("h7")
result_file = collect([h7_zip])
if h7_report["passed"]:
    paper_zip, paper_report = run_stage("paper")
    result_file = collect([h7_zip, paper_zip])
    cmp = paper_report["benchmark"]
    print("Đứng đầu toàn bộ (kể cả bản 81.01%):", cmp["first_including_plate_v1"],
          "· Vượt 85%:", cmp["exceeds_85"], "· Vượt 90%:", cmp["exceeds_90"])
else:
    print("Đã hoàn tất H7. Kết quả chưa vượt ngưỡng đã đăng ký (>85% OPR) để mở 18 cảnh gốc.")

print("Gửi tệp này:", result_file)
try:
    files.download(str(result_file))
except Exception:
    print("Mở Google Drive và tải tệp theo đường dẫn ở trên.")
"""


def notebook(sha: str, revision: str):
    dev_score = json.loads((ROOT / DEV / 'score.json').read_bytes())
    h2_opr = dev_score['structural']['opr'] * 100
    h2_miou = dev_score['structural']['miou']
    h2_ra = dev_score['structural']['ra'] * 100
    h2_sk = dev_score['structural']['sketch_guided_fraction'] * 100
    intro = f"""# Kiểm chứng OCSD v17 (Sketch-Faithful Clean-Backdrop) trên cảnh có từ 8 vật thể

Chọn GPU **L4 hoặc A100**, bấm **Runtime → Run all** rồi cấp quyền Google Drive. Khi hoàn tất, gửi tệp **ocsd_h7_results.zip**. Nếu phiên ngắt, mở lại cùng notebook và Drive để tiếp tục từ kết quả đã lưu.

OCSD v17 giữ nguyên hai nhánh, năm mô-đun và nền SD 1.5 + ControlNet Scribble:
- **M2**: sinh vật thể trọn vẹn bám phác thảo sớm (`cn_scale=0.50, cn_end=0.45`, lề 35%) kết hợp cặp mẫu chuẩn theo đúng cụm từ, tách mặt nạ SAM sạch viền và loại bỏ mẫu bị cắt cạnh.
- **M4**: sinh nền môi trường sạch bằng SD 1.5 có hiệu ứng độ sâu trường ảnh quang học (DoF), đặt vật thể theo thứ tự chiều sâu tối đa hóa độ khớp mặt nạ phác thảo (`o.mask`) và độ hiển thị không bị che khuất, kèm bóng tiếp xúc mặt đất.
- **M5**: kiểm định hai góc nhìn Grounding DINO + biên CLIP đa lớp trên toàn bộ $N$ vị trí, hoán đổi lớp sạch và chọn một ảnh hoàn chỉnh từ cặp phương án `(0, 2)` và `(1, 3)`. OWLv2 chỉ chấm độc lập sau khi toàn bộ ảnh PNG đã khóa mã băm.

Trên sáu cảnh phát triển H2, OCSD v17 đạt **OPR {h2_opr:.2f}%**, **mIoU {h2_miou:.3f}**, **RA {h2_ra:.2f}%** ({h2_sk:.1f}% vị trí dùng trực tiếp ứng viên bám phác thảo M2). H7 kiểm chứng độc lập trên **12 phác thảo mới** (QuickDraw dòng 12.001–15.000, tách biệt hoàn toàn với H1–H6 và 72 cảnh gốc) với ngưỡng khóa trước **OPR > 85%**. Khi H7 đạt, notebook tự chạy tiếp **18 cảnh gốc** để đối chiếu trực tiếp với mọi phương pháp trước đó (kể cả mốc 81,01%)."""

    path = (BUNDLES / f'{sha}.zip').as_posix()
    url = f'https://raw.githubusercontent.com/bobbibao/ocsd-thesis/{revision}/{path}'
    title, body = SETUP.split('\n', 1)
    setup = (
        f'{title}\nbundle_sha = "{sha}"\nbundle_url = "{url}"\n'
        + body.replace('routed_sd15_v1', 'ocsd_v17_h7').replace('ocsd_routed_', 'ocsd_v17_')
    )
    cells = [nbformat.v4.new_markdown_cell(intro)]
    for text in (setup, DEPS, STAGE):
        ast.parse(text)
        cells.append(nbformat.v4.new_code_cell(text))
    for idx, c in enumerate(cells):
        c.id = f'ocsd-h7-{idx}'
    book = nbformat.v4.new_notebook(
        cells=cells,
        metadata=dict(
            accelerator='GPU',
            colab={'gpuType': 'L4'},
            kernelspec={'display_name': 'Python 3', 'name': 'python3'},
        ),
    )
    nbformat.validate(book)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', help='Immutable 40-char commit SHA containing the bundle')
    args = parser.parse_args()
    data = bundle()
    sha = hashlib.sha256(data).hexdigest()
    p = BUNDLES / f'{sha}.zip'
    if args.revision:
        if not re.fullmatch('[a-f0-9]{40}', args.revision):
            raise ValueError('Immutable 40-char commit SHA required')
        if subprocess.check_output(['git', 'show', f'{args.revision}:{p.as_posix()}'], cwd=ROOT) != data:
            raise ValueError('Packed bundle differs from frozen git commit')
        nbformat.write(notebook(sha, args.revision), ROOT / BOOK)
        print(BOOK, (ROOT / BOOK).stat().st_size)
    else:
        (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / p).write_bytes(data)
    print(p, len(data))


if __name__ == '__main__':
    main()
