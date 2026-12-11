"""Build the content-addressed H8 Colab 18 bundle and publish notebooks/18_ocsd_h8_paper.ipynb with --revision."""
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

H8 = Path('assets/heldout_v8')
DEV = Path('reports/m5_v18_dev')
BUNDLES = Path('assets/dense_sd15_v1/colab')
BOOK = Path('notebooks/18_ocsd_h8_paper.ipynb')
TOOL_MODULES = (
    'grounded_natural',
    'v18_holdout',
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
    manifest = json.loads((ROOT / H8 / 'manifest.json').read_bytes())
    selection = json.loads((ROOT / H8 / 'selection.json').read_bytes())
    files = {}

    for rel, sha in manifest.items():
        if not re.fullmatch(r'quickdraw/h8_qd_8p_(simple|medium|complex)_00[0-3]/(sketch\.png|scene\.json|masks\.npz|obj_\d\d\.png)', rel):
            raise ValueError(f'Unexpected H8 manifest entry: {rel}')
        p = H8 / rel
        raw = (ROOT / p).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Changed H8 input: {p}')
        files[p.as_posix()] = raw

    for rel, sha in selection['files'].items():
        p = Path(rel)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError(f'Invalid path in selection.json: {rel}')
        raw = (ROOT / p).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Frozen H8 dependency changed: {rel}')
        files[p.as_posix()] = raw

    extra = [
        *(p.relative_to(ROOT) for p in (ROOT / 'ocsd').glob('*.py')),
        *(Path('tools') / f'{m}.py' for m in TOOL_MODULES),
        H8 / 'selection.json',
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


STAGE = """#@title Kiểm chứng H8 (>88% OPR & 0% Clone) và tự động đối chiếu trên 18 cảnh gốc khi đạt
def run_stage(stage):
    receipt = project / f"receipt_{stage}.txt"
    receipt.unlink(missing_ok=True)
    logged([sys.executable, "-u", "-m", "tools.v18_holdout", "--drive-root", str(drive_root),
            "--stage", stage, "--receipt", str(receipt)], stage)
    archive = Path(receipt.read_text().strip())
    report = json.loads((archive.parent / "report.json").read_bytes())
    sk = report["sketch_fidelity"]
    st = report["structural_means"]["ocsd_dense"]
    nat = report["naturalness"]
    print(
        f"{stage.upper()} · OPR {report['opr']:.2%} (IoU.30 {nat['opr_iou30']:.2%}, IoU.50 {nat['opr_iou50']:.2%}) "
        f"· mIoU {st['miou']:.3f} · RA {st['ra']:.2%} · CountAcc {st['count_acc']:.2%} "
        f"· gCLIP {nat['global_clip']:.2f} · oCLIP {nat['obj_clip']:.2f} "
        f"· Clean {nat['clean_non_truncated_fraction']:.1%} · Clones {nat['clone_rate']:.1%} "
        f"· SketchIoU {sk['mean_sketch_silhouette_iou']:.3f} ({sk['sketch_guided_fraction']:.1%} M2-sketch)"
    )
    return archive, report

def collect(archives):
    target = archives[0].parent.parent / "ocsd_h8_results.zip"
    partial = target.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for archive in archives:
            stage = archive.parent.name
            output.write(archive, f"{stage}_results.zip", compress_type=zipfile.ZIP_STORED)
            for name in ("report.json", "per_image.csv"):
                output.write(archive.parent / name, f"{stage}/{name}")
    partial.replace(target)
    return target

h8_zip, h8_report = run_stage("h8")
result_file = collect([h8_zip])
if h8_report["passed"]:
    paper_zip, paper_report = run_stage("paper")
    result_file = collect([h8_zip, paper_zip])
    cmp = paper_report["benchmark"]
    print(
        "Đứng đầu toàn bộ:", cmp["first_including_v17"],
        "· Vượt 90%:", cmp["exceeds_90"],
        "· Δ so với v17 (92.11%):", f"{cmp['vs_ocsd_v17']['delta']:+.2%}",
        "· Δ so với Clean-Plate v1 (81.01%):", f"{cmp['vs_clean_plate_v1']['delta']:+.2%}",
    )
else:
    print("Đã hoàn tất H8. Kết quả chưa vượt ngưỡng đã đăng ký (>88% OPR & 0% Clone) để mở 18 cảnh gốc.")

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
    h2_gclip = dev_score['naturalness']['global_clip']
    h2_clone = dev_score['naturalness']['clone_rate'] * 100
    intro = f"""# Kiểm chứng OCSD v18 (Horizon-Grounded Natural & Zero-Clone) trên cảnh dày từ 8 vật thể

Chọn GPU **L4 hoặc A100**, bấm **Runtime → Run all** rồi cấp quyền Google Drive. Khi hoàn tất, gửi tệp **ocsd_h8_results.zip**. Nếu phiên ngắt, mở lại cùng notebook và Drive để tiếp tục từ kết quả đã lưu.

OCSD v18 giữ nguyên hai nhánh, năm mô-đun và nền SD 1.5 + ControlNet Scribble, nâng cấp đồng thời độ tự nhiên thị giác và bảo toàn vật thể:
- **M1 & M2**: chuẩn hóa từ chỉ tỷ lệ khung (`big/small/tall`) khi sinh mẫu đơn 512×512 để lấy trọn giải phẫu tự nhiên, kết hợp ControlNet Scribble giai đoạn sớm (`margin=0.36`, kèm 1 lượt thử lùi xa `v1` `margin=0.46` nếu cắt cạnh), tách nền rỗng bên trong nan hoa xe đạp/khung ghế và siết bộ lọc chạm biên `10%`.
- **M3 & M4**: sinh nền góc nhìn ngang tầm mắt với mặt đất trải sâu lên đường chân trời cao (xóa hiện tượng thú/xe lơ lửng mà không biến thành bản đồ flycam), kết hợp độ sâu trường ảnh quang học (DoF), bóng tiếp xúc hai lớp (AO + Penumbra) và hòa sắc nhiệt độ màu cục bộ.
- **M5**: đảm bảo **0% nhân bản trùng mẫu (Zero-Clone)**, chống che khuất tiền cảnh và kiểm định bằng Grounding DINO hai góc nhìn + CLIP đa lớp + `Global CLIPScore`. OWLv2 chỉ chấm độc lập một lần sau khi khóa mã băm PNG.

Trên sáu cảnh phát triển H2, OCSD v18 đạt **OPR {h2_opr:.2f}%**, **mIoU {h2_miou:.3f}**, **RA {h2_ra:.2f}%**, **Global CLIPScore {h2_gclip:.2f}**, **Clone Rate {h2_clone:.1f}%** ({h2_sk:.1f}% vị trí dùng trực tiếp ứng viên M2 bám phác thảo). Tập **H8** kiểm chứng độc lập trên **12 phác thảo mới** (QuickDraw dòng 15.001–18.000, tách biệt hoàn toàn với H1–H7 và 72 cảnh gốc) với ngưỡng khóa trước **OPR > 88% & 0% Clone**."""

    path = (BUNDLES / f'{sha}.zip').as_posix()
    url = f'https://raw.githubusercontent.com/bobbibao/ocsd-thesis/{revision}/{path}'
    title, body = SETUP.split('\n', 1)
    setup = (
        f'{title}\nbundle_sha = "{sha}"\nbundle_url = "{url}"\n'
        + body.replace('routed_sd15_v1', 'ocsd_v18_h8').replace('ocsd_routed_', 'ocsd_v18_')
    )
    cells = [nbformat.v4.new_markdown_cell(intro)]
    for text in (setup, DEPS, STAGE):
        ast.parse(text)
        cells.append(nbformat.v4.new_code_cell(text))
    for idx, c in enumerate(cells):
        c.id = f'ocsd-h8-{idx}'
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
