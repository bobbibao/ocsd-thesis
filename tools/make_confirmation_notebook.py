"""Build a lightweight, content-addressed H6 Colab and verify its immutable runtime revision."""
import argparse
import ast
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

import nbformat
from tools.make_routed_notebook import DEPS, ROOT, SETUP
from tools.make_peer_notebook import STAGE as LAST_STAGE

H6=Path('assets/heldout_v6')
BUNDLES=Path('assets/dense_sd15_v1/colab')
H5_SHA='e4fefac2e5fc47db95e5b3f624d57e9621600055e3273fc1892ab56d21db2d3d'
BOOK=Path('notebooks/16_ocsd_h6_paper.ipynb')


def bundle():
    previous=(ROOT/BUNDLES/(H5_SHA+'.zip')).read_bytes()
    if hashlib.sha256(previous).hexdigest()!=H5_SHA:
        raise ValueError('Unexpected historical OCSD runtime')
    with ZipFile(BytesIO(previous)) as archive:
        files={n:archive.read(n) for n in archive.namelist() if not n.startswith('assets/heldout_v5/quickdraw/')}
    frozen=json.loads((ROOT/H6/'selection.json').read_bytes())
    inputs=json.loads((ROOT/H6/'manifest.json').read_bytes())
    hashed={**frozen['files'], **{(H6/name).as_posix():h for name,h in inputs.items()}}
    for name,sha in hashed.items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts:raise ValueError('Invalid relative filename')
        payload=(ROOT/p).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=sha:raise ValueError(f'Changed input {name}')
        files[name]=payload
    for p in [H6/'selection.json',Path('tools/confirmation_holdout.py')]:
        files[p.as_posix()]=(ROOT/p).read_bytes()
    buf=BytesIO()
    with ZipFile(buf,'w') as z:
        for name,payload in sorted(files.items()):
            z.writestr(ZipInfo(name),payload,compress_type=ZIP_STORED if name.endswith('.zip') else ZIP_DEFLATED)
    return buf.getvalue()


def notebook(sha,revision):
    intro="""# Kiểm chứng OCSD trên cảnh có từ 8 vật thể

Chọn GPU **L4 hoặc A100**, bấm **Runtime → Run all** rồi cấp quyền Google Drive. Khi hoàn tất, gửi **ocsd_h6_results.zip**. Toàn bộ quá trình sinh ảnh và chấm điểm chạy trên GPU Colab. Nếu phiên ngắt, mở lại cùng notebook và Drive để tiếp tục.

M5 chọn một trong hai ảnh OCSD bằng cách kiểm tra từng vật thể với Grounding DINO trên ảnh gốc và ảnh lật ngang. Trên sáu cảnh phát triển H2, OPR của sáu ảnh được chọn đạt 84,72%, so với 82,75% nếu chọn ngẫu nhiên từ cùng hai ảnh. Ở phép thử phụ trên ba cảnh H3 với phiên bản OCSD cũ hơn, kết quả giảm từ 82,50% xuống 80,00%. Chưa có kết quả của công thức này trên H6 hay bộ 18 cảnh gốc.

H6 gồm 12 phác thảo mới. Mỗi cảnh dùng hai cặp seed riêng, (0, 2) và (1, 3), để xuất hai ảnh. Mỗi ảnh đầu ra cần hai phương án sinh. Hai phương pháp dùng cùng đầu vào và cùng bộ chấm OWLv2 trên toàn ảnh. Nếu OPR trung bình theo cảnh vượt 80% và cao hơn bản OCSD của Colab 15, notebook tự chạy 18 cảnh gốc để xác định thứ hạng. Kết quả H5 của Colab 15 được giữ theo lần đo đã công bố."""
    path=(BUNDLES/(sha+'.zip')).as_posix()
    url=f'https://raw.githubusercontent.com/bobbibao/ocsd-thesis/{revision}/{path}'
    title,body=SETUP.split('\n',1)
    setup=f'{title}\nbundle_sha = "{sha}"\nbundle_url = "{url}"\n'+body.replace('routed_sd15_v1','ocsd_confirmation_h6').replace('ocsd_routed_', 'ocsd_confirm6_')
    stage=(LAST_STAGE.replace('H5','H6').replace('h5','h6').replace('assets/heldout_v5/selection.json','assets/heldout_v6/selection.json')
           .replace('tools.peer_holdout','tools.confirmation_holdout').replace('ocsd_peer_results.zip','ocsd_h6_results.zip')
           .replace('first_including_four_redraw','first_including_peer')
           .replace('selection = project / "assets/heldout_v6/selection.json"\n','').replace('"--selection", str(selection), ',''))
    cells=[nbformat.v4.new_markdown_cell(intro)]
    for text in (setup,DEPS,stage):
        ast.parse(text)
        cells.append(nbformat.v4.new_code_cell(text))
    for idx,c in enumerate(cells):
        c.id=f'ocsd-h6-{idx}'
    book=nbformat.v4.new_notebook(cells=cells,metadata=dict(accelerator='GPU',colab={'gpuType':'L4'},
            kernelspec={'display_name':'Python 3','name':'python3'}))
    nbformat.validate(book)
    return book


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--revision')
    args=parser.parse_args()
    data=bundle()
    sha=hashlib.sha256(data).hexdigest()
    p=BUNDLES/(sha+'.zip')
    if args.revision:
        if not re.fullmatch('[a-f0-9]{40}',args.revision):raise ValueError('Immutable commit required')
        if subprocess.check_output(['git','show',f'{args.revision}:{p.as_posix()}'],cwd=ROOT)!=data:
            raise ValueError('The packed runtime differs from the frozen commit')
        nbformat.write(notebook(sha,args.revision),ROOT/BOOK)
    else:
        (ROOT/p).write_bytes(data)
    print(p,len(data))
