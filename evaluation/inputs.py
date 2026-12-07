"""Read held-out manifests or labelled class folders; never infer IDs from model order."""
import csv,hashlib,json,shutil,unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from merge_archives import open_archive,IMAGE_SUFFIXES,ARCHIVE_SUFFIXES,class_from_path
from ksl.common import parse_label,read_json,write_json
from ksl.observability import progress


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def active(path):return not any(p.startswith('.') or p=='__MACOSX' for p in path.parts)


def unpack(path,destination):
    destination.mkdir(parents=True,exist_ok=False)
    with open_archive(path,40*1024**3) as (entries,read):
        names=[n for n in entries if active(Path(n))]
        for i,name in enumerate(names,1):
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(read(name))
            if i%25==0 or i==len(names):progress('압축 풀기',i,len(names),file=name)
    return destination


def stage_data(source,destination):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if destination.exists():raise ValueError('새 데이터 작업 폴더가 필요합니다.')
    if source.is_file():return unpack(source,destination)
    if not source.is_dir():raise FileNotFoundError(source)
    if destination==source or source in destination.parents:raise ValueError('작업 폴더를 입력 폴더 안에 만들 수 없습니다.')
    files=[p for p in sorted(source.rglob('*')) if p.is_file() and active(p.relative_to(source))]
    archives=[p for p in files if p.name.lower().endswith(ARCHIVE_SUFFIXES)]
    loose=[p for p in files if p.suffix.lower() in IMAGE_SUFFIXES]
    if archives:
        if loose:raise ValueError('압축파일과 풀린 사진이 함께 있습니다. 평가할 데이터만 있는 폴더를 지정하세요.')
        destination.mkdir(parents=True)
        for i,path in enumerate(archives):unpack(path,destination/f'archive_{i:02d}_{path.stem}')
    else:
        destination.mkdir(parents=True)
        for i,path in enumerate(files,1):
            if path.is_symlink():raise ValueError('데이터 폴더의 심볼릭 링크는 지원하지 않습니다.')
            target=destination/path.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
            if i%25==0 or i==len(files):progress('테스트 폴더 복사',i,len(files),file=path.name)
    write_json(destination/'staging_info.json',{'original_root_name':source.name})
    return destination


def mapping_dict(path):
    if not path:return {}
    value=read_json(path)
    if isinstance(value,list):return {int(i):str(n) for i,n in enumerate(value)}
    if isinstance(value,dict) and 'names' in value:value=value['names']
    if isinstance(value,list):return {int(i):str(n) for i,n in enumerate(value)}
    return {int(k):str(v) for k,v in value.items()}


def label_for(path,root):
    choices={path.with_suffix('.txt')}
    rel=path.relative_to(root);parts=list(rel.parts)
    if 'images' in parts:
        i=parts.index('images');parts[i]='labels';choices.add((root/Path(*parts)).with_suffix('.txt'))
    found=[p for p in choices if p.is_file()]
    if len(found)>1:raise ValueError('대응 TXT가 두 곳에 있습니다: '+str(path))
    return found[0] if found else None


def read_inputs(root,names,out,folder_map=None,class_map=None,cropped=False,detector=False):
    root=Path(root).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    overrides=folder_map or {};mapping=mapping_dict(class_map)
    manifests=list(root.rglob('manifest.jsonl'))
    records=[];errors=[];ignored=0
    if len(manifests)>1:raise ValueError('manifest.jsonl이 여러 개입니다. 한 시험 세트만 지정하세요.')
    manifest=manifests[0] if manifests else None
    if manifest:
        base=manifest.parent
        raw=[json.loads(s) for s in manifest.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        ignored=sum(r.get('split')!='test' for r in raw);raw=[r for r in raw if r.get('split')=='test']
        for row in raw:
            source=Path(row['source'])
            if source.is_absolute() or '..' in source.parts:raise ValueError('휴대용 시험 묶음이 아닙니다. heldout_test.zip 또는 원본 클래스 폴더를 지정하세요.')
            records.append(dict(source=str(base/source),source_rel=str((base/source).relative_to(root)),
                name=row['name'],bbox=row.get('bbox'),label_path=None,expected_hash=row.get('sha256_pixels'),
                original_file=row.get('original_file',row.get('source_rel',row['source']))))
        origin='heldout_manifest'
    else:
        if not mapping and (root/'classes.json').is_file():mapping=mapping_dict(root/'classes.json')
        images=[p for p in sorted(root.rglob('*')) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and active(p.relative_to(root))]
        for path in images:
            try:
                rel=path.relative_to(root)
                label=label_for(path,root);cid,box=parse_label(label) if label else (None,None)
                original_root=read_json(root/'staging_info.json').get('original_root_name',root.name) if (root/'staging_info.json').is_file() else root.name
                logical=Path(original_root)/rel
                try:name,folder_id,_=class_from_path(logical.as_posix(),overrides)
                except ValueError:
                    name=None;folder_id=None
                    for part in reversed(logical.parent.parts):
                        text=unicodedata.normalize('NFC',part)
                        if text in names:name=text;break
                        if text.isdigit() and int(text) in mapping:name=mapping[int(text)];folder_id=int(text);break
                    if name is None and cid in mapping:name=mapping[cid]
                    if name is None:raise ValueError('정답 클래스가 없습니다. ㄱ/r/0_r 폴더 또는 CLASS_MAP_PATH를 사용하세요.')
                if cid is not None and folder_id is not None and cid!=folder_id:raise ValueError(f'폴더 ID {folder_id}와 TXT ID {cid} 불일치')
                if cid in mapping and mapping[cid]!=name:raise ValueError('폴더의 정답과 클래스 매핑이 다릅니다.')
                records.append(dict(source=str(path),source_rel=rel.as_posix(),original_file=rel.as_posix(),
                    name=name,bbox=box,label_path=str(label) if label else None,expected_hash=None))
            except (ValueError,OSError) as e:errors.append(dict(file=str(path),error=str(e)))
        origin='class_folders'
    if not records and not errors:raise ValueError('평가할 이미지가 없습니다.')
    complete=[]
    for i,row in enumerate(records,1):
        try:
            if row['name'] not in names:raise ValueError(f"모델에 없는 정답 클래스: {row['name']}")
            with Image.open(row['source']) as im:
                image=im.convert('RGB');fmt=im.format
            digest=hashlib.sha256(np.asarray(image).tobytes()+f'{image.width}x{image.height}'.encode()).hexdigest()
            if row['expected_hash'] and digest!=row['expected_hash']:raise ValueError('시험 사진의 저장된 픽셀 해시와 다릅니다.')
            if row['bbox'] is not None:
                v=np.asarray(row['bbox'],float)
                if v.shape!=(4,) or not np.isfinite(v).all():raise ValueError('잘못된 정답 박스')
                x,y,w,h=v
                if not (w>0 and h>0 and x-w/2>=-1e-5 and y-h/2>=-1e-5 and x+w/2<=1+1e-5 and y+h/2<=1+1e-5):raise ValueError('정답 박스 범위 오류')
            row.update(id=hashlib.sha256(row['source_rel'].encode()).hexdigest()[:20],sha256_pixels=digest,
                width=image.width,height=image.height,original_suffix={"JPEG":".jpg","PNG":".png","BMP":".bmp"}.get(fmt,'.png'))
            complete.append(row)
        except (ValueError,OSError) as e:errors.append(dict(file=row['source'],error=str(e)))
        if i%25==0 or i==len(records):progress('사진·정답 검사',i,len(records),file=row['source_rel'])
    write_json(out/'input_errors.json',errors)
    if errors:
        with (out/'input_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['file','error']);w.writeheader();w.writerows(errors)
        raise ValueError(f'{len(errors)}개 입력 오류. input_errors.csv를 확인하세요. 오류 사진을 조용히 제외하지 않습니다.')
    has_box=[r['bbox'] is not None for r in complete]
    if cropped:
        if any(has_box):raise ValueError('이미 크롭된 사진 옵션과 원본 좌표 라벨이 함께 있습니다. IMAGES_ARE_CROPPED=False로 확인하세요.')
        mode='cropped'
    elif all(has_box):mode='gt_boxes'
    elif any(has_box):raise ValueError('TXT/박스가 있는 사진과 없는 사진이 섞여 있습니다. 누락 라벨을 확인하세요.')
    elif detector:mode='detector'
    else:raise ValueError('손 위치 TXT가 없습니다. 이미 손만 자른 사진이면 IMAGES_ARE_CROPPED=True, 원본이면 DETECTOR_PATH를 지정하세요.')
    fingerprints=sorted((r['source_rel'],r['name'],r['sha256_pixels'],r['bbox']) for r in complete)
    report=dict(samples=len(complete),class_counts=dict(Counter(r['name'] for r in complete)),input_mode=mode,origin=origin,
        ignored_non_test_manifest_rows=ignored,duplicate_pixel_records=len(complete)-len({r['sha256_pixels'] for r in complete}),
        dataset_sha256=hashlib.sha256(json.dumps(fingerprints,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
        note='클래스 폴더는 지정한 모든 사진을 평가합니다. manifest는 test 행만 평가합니다. 사진 수 제한·중복 삭제 없음.')
    write_json(out/'input_summary.json',report)
    (out/'input_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in complete),encoding='utf-8')
    return complete,report
