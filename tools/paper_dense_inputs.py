"""Restore the original eighteen 8+ comparison inputs from their verified public bundle."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from zipfile import ZipFile

from ocsd import dense_study
from ocsd.provenance import digest, file_hash
from hashlib import sha256


def paper_scenes(reference):
    package = dense_study.ASSETS / 'paper_inputs.zip'
    expected = dense_study.ROOT / reference['expected_scene_manifest']
    if file_hash(expected) != reference['expected_scene_manifest_sha256']:
        raise ValueError('The paper scene definitions changed')
    inputs = json.loads(expected.read_text())['scenes']
    names = set(reference['scenes'])
    if len(names) != 18 or names != {s for s,v in inputs.items() if v['count_bin']=='8+'}:
        raise ValueError('Expected the same eighteen dense scenes as the published benchmark')
    prefix = 'benchmarks_v2/quickdraw/'
    cache = Path(gettempdir()) / 'ocsd-paper-dense' / reference['paper_dataset_id']
    with ZipFile(package) as z:
        manifest = json.loads(z.read('dataset_manifest.json'))
        if digest(manifest) != reference['paper_dataset_id']:
            raise ValueError('Archived input identities do not reproduce the published 72-scene data ID')
        required = {s+'/'+f for s in names for f in
                    ['scene.json','sketch.png','masks.npz',*(f'obj_{i:02}.png' for i in range(inputs[s]['n_obj']))]}
        members = z.namelist()
        if len(members) != len(set(members)) or set(members) != required | {'dataset_manifest.json','ATTRIBUTION.txt'}:
            raise ValueError('Unexpected or incomplete dense input bundle')
        for member in sorted(required):
            check = manifest[prefix + member]
            path = cache / member
            data = z.read(member)
            if sha256(data).hexdigest() != check:
                raise ValueError('Wrong paper input: ' + member)
            if path.is_file() and file_hash(path) == check:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as out:
                out.write(data)
                temp = Path(out.name)
            os.replace(temp, path)
    return [cache / s for s in reference['scenes']]
