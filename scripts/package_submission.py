"""Package source, report and reproducibility evidence, excluding third-party Git history."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
required = [ROOT / 'report/第9组-LightGCL复现报告.pdf', ROOT / 'results/summary.csv', ROOT / 'results/full_ranking.json']
for path in required:
    assert path.exists(), path
for ds in ['Grocery_and_Gourmet_Food','MovieLens_1M']:
    for m in ['BPRMF','LightGCN','LightGCL']:
        assert (ROOT / 'results' / f'{ds}__{m}__s2026__main/metrics.json').exists()
files = [ROOT / x for x in ['README.md','requirements.txt','.gitignore']]
for folder in ['scripts', 'report', 'results', 'ReChorus/src', 'ReChorus/docs']:
    for path in (ROOT / folder).rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc' or path.name in ['.runlock', 'submission_manifest.json']:
            continue
        if any('__pilot' in part for part in path.parts) or 'console.log' in path.name:
            continue
        if '汇报讲稿' not in path.name and path.name != 'pdf_qa.json' and not path.name.startswith('~$'):
            files.append(path)
files.extend(ROOT / 'ReChorus' / name for name in ['LICENSE','README.md','requirements.txt'])
# MovieLens is downloaded by prepare_data.py.
for ds in ['Grocery_and_Gourmet_Food']:
    files.extend(ROOT / 'ReChorus/data' / ds / (phase + '.csv') for phase in ['train','dev','test'])
files.append(ROOT / 'ReChorus/data/README.md')
files.append(ROOT / 'ReChorus/data/MovieLens_1M/README.GroupLens.txt')
manifest = {str(p.relative_to(ROOT)).replace('\\','/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(ROOT / 'results/submission_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
files.append(ROOT / 'results/submission_manifest.json')
out = ROOT / 'output'
out.mkdir(exist_ok=True)
with zipfile.ZipFile(out / 'LightGCL-source.zip','w',zipfile.ZIP_DEFLATED) as source:
    for path in sorted(set(files)):
        rel = path.relative_to(ROOT)
        if rel.parts[0] not in ('report','results') or path.name == 'report_template.md':
            if str(rel) == 'README.md' or path.name == 'report_template.md':
                source.writestr(rel.as_posix(),path.read_text(encoding='utf8').replace('成员一','成员一').replace('成员二','成员二'))
            else:
                source.write(path,rel)
archive = out / '期末作业-小组编号(9)-成员一-成员二.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for path in sorted(set(files)):
        z.write(path, path.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(archive, 'bytes=', archive.stat().st_size, 'files=',len(files))
