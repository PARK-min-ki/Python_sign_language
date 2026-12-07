"""Merge separately collected ZIP/TAR datasets without filename or class-ID collisions.

Class meaning comes from the nearest class directory (0_r, r, 14_k, ...).
Archive names are source namespaces, NOT class labels. Originals are read-only.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import stat
import tarfile
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from PIL import Image
from ksl.observability import progress

from ksl.common import CONSONANTS, OTHER, TOKENS, VOWELS, parse_label, write_json

KEYS = dict(zip('rsefaqtdwczxvg', CONSONANTS))
KEYS.update(dict(zip('koiOjpuPhynbml', VOWELS)))
# Collector convention: double a lowercase key instead of using Shift.
# Keep O/P too, so existing datasets remain compatible.
KEYS.update({'oo': 'ㅒ', 'pp': 'ㅖ'})
KEYS.update(dict(zip('REQTW', 'ㄲㄸㅃㅆㅉ')))
KEYS.update({'hk': 'ㅘ', 'ho': 'ㅙ', 'hl': 'ㅚ', 'nj': 'ㅝ', 'np': 'ㅞ',
             'nl': 'ㅟ', 'ml': 'ㅢ', OTHER: OTHER})
ORDER = CONSONANTS + VOWELS + list('ㄲㄸㅃㅆㅉㅘㅙㅚㅝㅞㅟㅢ') + [OTHER]
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.jpj', '.png', '.bmp'}
FORMAT_SUFFIX = {'JPEG': '.jpg', 'PNG': '.png', 'BMP': '.bmp'}
ARCHIVE_SUFFIXES = ('.zip', '.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.txz')


def natural_key(value):
    return tuple((0, int(x)) if x.isdigit() else (1, x)
                 for x in re.split(r'(\d+)', str(value)))


def safe_member_name(name):
    name = unicodedata.normalize('NFC', name.replace('\\', '/'))
    if '\x00' in name or name.startswith('/') or re.match(r'^[A-Za-z]:', name):
        raise ValueError(f'허용하지 않는 압축 경로: {name!r}')
    parts = name.split('/')
    if '..' in parts:
        raise ValueError(f'상위 폴더 이동 경로는 허용하지 않습니다: {name!r}')
    return PurePosixPath(*[x for x in parts if x not in ('', '.')]).as_posix()


@contextmanager
def open_archive(path, max_bytes):
    """Index regular files. Never call extractall on user data archives."""
    zipped = zipfile.is_zipfile(path)
    archive = zipfile.ZipFile(path) if zipped else tarfile.open(path, 'r|*')
    # TAR (including gzip) is read once, in order; repeated compressed seeks are very slow.
    scratch = tempfile.TemporaryDirectory(prefix='ksl-tar-') if not zipped else None
    try:
        members = archive.infolist() if zipped else archive
        entries = {}
        total = 0
        for index, member in enumerate(members):
            if index >= 250000:
                raise ValueError(f'압축 내부 항목이 너무 많습니다: {path.name}')
            original = member.filename if zipped else member.name
            name = safe_member_name(original)
            if zipped:
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                    raise ValueError(f'일반 파일/폴더만 허용합니다: {original}')
                directory, size = member.is_dir(), member.file_size
            else:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f'링크/특수 파일은 허용하지 않습니다: {original}')
                directory, size = member.isdir(), member.size
            if directory:
                continue
            if name in entries:
                raise ValueError(f'압축 내부에 중복 경로가 있습니다: {name}')
            if size > 128 * 1024**2:
                raise ValueError(f'개별 파일이 128 MiB를 초과합니다: {name}')
            total += size
            if total > max_bytes:
                raise ValueError(f'압축 해제 크기 제한을 초과합니다: {path.name}')
            if zipped:
                entries[name] = member
            else:
                extracted = Path(scratch.name) / str(index)
                with archive.extractfile(member) as source, extracted.open('wb') as target:
                    shutil.copyfileobj(source, target)
                entries[name] = extracted
        def read(name):
            if isinstance(archive, zipfile.ZipFile):
                return archive.read(entries[name])
            return entries[name].read_bytes()
        yield entries, read
    finally:
        archive.close()
        if scratch:
            scratch.cleanup()


def class_from_path(path, overrides):
    for part in reversed(PurePosixPath(path).parent.parts):
        if part in overrides:
            name = overrides[part]
            match = re.match(r'^(\d+)_', part)
            return name, int(match[1]) if match else None, part
        match = re.fullmatch(r'(?:(\d+)_)?(.+)', part)
        key = match[2]
        name = overrides.get(key, KEYS.get(key, key if key in TOKENS else None))
        if name:
            return name, int(match[1]) if match[1] else None, part
    raise ValueError(f'클래스 폴더를 해석할 수 없습니다: {path}. 0_r/r/ㄱ/17_oo 형식 또는 --folder-map 사용')


def archive_namespace(path, index):
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', path.name).strip('_')[:35] or 'archive'
    digest = hashlib.sha256(path.name.encode('utf-8')).hexdigest()[:8]
    return f'a{index:02d}_{slug}_{digest}'


def merge(archives, out, folder_map=None, max_gib=40):
    archives = sorted((Path(x).resolve() for x in archives), key=lambda p: str(p))
    out = Path(out).resolve()
    if not archives or len(set(archives)) != len(archives):
        raise ValueError('서로 다른 압축파일을 하나 이상 지정하세요.')
    if len({p.name for p in archives}) != len(archives):
        raise ValueError('압축파일 이름도 서로 다르게 지정하세요.')
    if out.exists():
        raise ValueError(f'출력 경로가 이미 있습니다. 새 경로를 사용하세요: {out}')
    for path in archives:
        if not path.is_file() or not path.name.lower().endswith(ARCHIVE_SUFFIXES):
            raise ValueError(f'지원하는 ZIP/TAR 파일이 아닙니다: {path}')
        if out == path or out in path.parents:
            raise ValueError('출력 경로에 입력 압축파일이 포함되면 안 됩니다.')
    overrides = folder_map or {}
    if any(name not in TOKENS and name != OTHER for name in overrides.values()):
        raise ValueError('--folder-map 값은 한글 자모 또는 __other__ 여야 합니다.')
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{out.name}-', dir=out.parent))
    try:
        rows, archive_info, extension_fixes = [], [], []
        for ai, archive_path in enumerate(archives, 1):
            progress('압축 읽기', ai-1, len(archives), message=archive_path.name)
            namespace = archive_namespace(archive_path, ai)
            count = Counter()
            with open_archive(archive_path, int(max_gib * 1024**3)) as (entries, read):
                # Ignore OS metadata, but do not guess which image/label errors to skip.
                active = {name: obj for name, obj in entries.items()
                          if not any(part.startswith('.') or part == '__MACOSX'
                                     for part in PurePosixPath(name).parts)}
                images = sorted((name for name in active
                                 if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
                # Diagnose all unknown folders in this archive before decoding images.
                folder_samples = {}
                for name in images:
                    folder_samples.setdefault(str(PurePosixPath(name).parent), name)
                unknown = []
                for folder, sample in folder_samples.items():
                    try:
                        class_from_path(sample, overrides)
                    except ValueError:
                        unknown.append(folder)
                if unknown:
                    raise ValueError(f'{archive_path.name}: 해석하지 못한 클래스 폴더: {unknown}. '
                                     'FOLDER_MAP에 폴더명 또는 키와 실제 자모를 지정하세요. 예: {"oo":"ㅒ"}')
                labels = defaultdict(list)
                for name in active:
                    p = PurePosixPath(name)
                    if p.suffix.lower() == '.txt':
                        labels[(str(p.parent), p.stem)].append(name)
                used_labels = set()
                for index, name in enumerate(images):
                    if index % 25 == 0 or index+1 == len(images):
                        progress('이미지·라벨 병합', index+1, len(images), archive=archive_path.name, file=name)
                    source = PurePosixPath(name)
                    candidates = labels.get((str(source.parent), source.stem), [])
                    if len(candidates) != 1:
                        raise ValueError(f'{archive_path.name}/{name}: 같은 이름의 TXT가 정확히 하나 필요합니다.')
                    label_name = candidates[0]
                    if label_name in used_labels:
                        raise ValueError(f'한 TXT에 여러 이미지가 대응합니다: {archive_path.name}/{label_name}')
                    used_labels.add(label_name)
                    jamo, folder_id, folder = class_from_path(name, overrides)
                    group_hash = hashlib.sha256(str(source.parent).encode('utf-8')).hexdigest()[:12]
                    # _img_N suffix keeps each capture's original numeric order for blocked split.
                    stem = f'{namespace}_{group_hash}_img_{index:07d}'
                    group = Path('raw') / namespace / group_hash
                    (stage / group).mkdir(parents=True, exist_ok=True)
                    label_path = stage / group / (stem + '.txt')
                    raw_label = read(label_name)
                    if len(raw_label) > 16384:
                        raise ValueError(f'TXT가 너무 큽니다: {label_name}')
                    label_text = raw_label.decode('utf-8-sig')
                    label_path.write_text(label_text, encoding='utf-8')
                    old_id, box = parse_label(label_path)
                    if folder_id is not None and folder_id != old_id:
                        raise ValueError(f'{archive_path.name}/{name}: 폴더 ID {folder_id}와 TXT ID {old_id} 불일치. 원본 매핑을 확인하세요.')
                    image_bytes = read(name)
                    import io
                    with Image.open(io.BytesIO(image_bytes)) as im:
                        fmt, (width, height) = im.format, im.size
                        im.verify()
                    if fmt not in FORMAT_SUFFIX:
                        raise ValueError(f'지원하지 않는 실제 이미지 형식 {fmt}: {name}')
                    if box[2]*width < 16 or box[3]*height < 16:
                        raise ValueError(f'손 박스가 16px보다 작습니다: {name}')
                    suffix = FORMAT_SUFFIX[fmt]
                    if source.suffix.lower() not in (suffix, '.jpeg' if fmt == 'JPEG' else suffix):
                        extension_fixes.append({'archive': archive_path.name, 'file': name, 'to': suffix})
                    destination = group / (stem + suffix)
                    (stage / destination).write_bytes(image_bytes)
                    # Only replace the class ID later. Keep all four coordinate strings exactly.
                    coordinates = label_text.split()[1:]
                    rows.append({'archive': archive_path.name, 'namespace': namespace,
                                 'original_image': name, 'original_label': label_name,
                                 'class_folder': folder, 'original_class_id': old_id,
                                 'name': jamo, 'merged_image': destination.as_posix(),
                                 'merged_label': (group / (stem + '.txt')).as_posix(),
                                 '_coordinates': coordinates})
                    count[jamo] += 1
                # Mapping/readme TXT files are metadata; a numeric YOLO TXT without an image is an error.
                for name in sorted(set(n for names in labels.values() for n in names) - used_labels):
                    if PurePosixPath(name).name.lower() in ('class_mapping.txt', 'readme.txt', 'classes.txt'):
                        continue
                    payload = read(name)
                    if len(payload) > 16384:
                        continue
                    text = payload.decode('utf-8-sig', errors='replace').strip()
                    if re.match(r'^\d+\s+[-+.\d]', text) or re.search(r'_img_\d+\.txt$', name, re.I):
                        raise ValueError(f'이미지가 없는 라벨: {archive_path.name}/{name}')
            if not count:
                raise ValueError(f'이미지/TXT 쌍이 없습니다: {archive_path.name}')
            archive_info.append({'archive': archive_path.name, 'namespace': namespace,
                                 'pairs': sum(count.values()), 'class_counts': dict(count)})
            print(f'{archive_path.name}: {sum(count.values())} pairs', flush=True)
        present = {row['name'] for row in rows}
        names = [name for name in ORDER if name in present]
        mapping = {name: index for index, name in enumerate(names)}
        for row in rows:
            row['class_id'] = mapping[row['name']]
            coordinates = row.pop('_coordinates')
            (stage / row['merged_label']).write_text(str(row['class_id']) + ' ' + ' '.join(coordinates) + '\n', encoding='utf-8')
        write_json(stage / 'classes.json', {index: name for name, index in mapping.items()})
        with (stage / 'provenance.jsonl').open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        with (stage / 'class_remap.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            columns = ['archive', 'class_folder', 'original_class_id', 'class_id', 'name']
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for key in sorted({tuple(row[k] for k in columns) for row in rows}):
                writer.writerow(dict(zip(columns, key)))
        with (stage / 'sessions.template.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['prefix', 'session', 'split'])
            writer.writeheader()
            for entry in archive_info:
                writer.writerow({'prefix': entry['namespace'], 'session': entry['namespace'], 'split': 'EDIT_ME'})
        report = {'schema': 1, 'pairs': len(rows), 'classes': names,
                  'class_counts': dict(Counter(row['name'] for row in rows)), 'archives': archive_info,
                  'extension_fixes': extension_fixes,
                  'all_archives_have_all_classes': all(set(e['class_counts']) == present for e in archive_info),
                  'note': '실제 사진이 있는 클래스만 생성합니다. 없는 모음 클래스를 요구하지 않습니다. 촬영 세션은 압축파일과 반드시 같지 않습니다. 픽셀 중복 사진도 보존하며 prepare_data.py에서 같은 split에 묶습니다.'}
        write_json(stage / 'merge_report.json', report)
        stage.rename(out)
        return report
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', nargs='+', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--folder-map', type=Path, help='예외 폴더명 → 한글 자모 JSON; 예: {"14_ah":"ㅏ"}')
    parser.add_argument('--max-gib', type=float, default=40, help='압축파일 하나의 해제 크기 제한')
    args = parser.parse_args()
    if args.max_gib <= 0:
        parser.error('--max-gib must be positive')
    overrides = json.loads(args.folder_map.read_text(encoding='utf-8-sig')) if args.folder_map else None
    try:
        report = merge(args.archives, args.out, overrides, args.max_gib)
    except (ValueError, OSError, tarfile.TarError, zipfile.BadZipFile, UnicodeError) as error:
        parser.exit(2, f'병합 중단: {error}\n원본은 변경하지 않았습니다.\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'다음 단계: prepare_data.py --raw "{args.out}/raw" --classes "{args.out}/classes.json" ...')


if __name__ == '__main__':
    main()
