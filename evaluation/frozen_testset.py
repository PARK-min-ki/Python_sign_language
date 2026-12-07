"""Publish once to KSL/teat, then verify the same images and labels before reuse."""
import argparse,hashlib,json,shutil,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from build_ksl_testset import NAMES,IMAGES,event,write_json,parse_label

LOCK='frozen_testset.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def files_in(folder):
    return sorted(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix.lower() in IMAGES|{'.txt'})


def fingerprint(files):
    return hashlib.sha256(json.dumps(files,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify(folder):
    folder=Path(folder)
    if not (folder/LOCK).is_file():raise ValueError('고정 기록이 없습니다: '+str(folder/LOCK)+'. 기존 폴더를 자동 덮어쓰지 않습니다.')
    lock=json.loads((folder/LOCK).read_text(encoding='utf-8'))
    expected=lock['files']
    if lock.get('names')!=NAMES or fingerprint(expected)!=lock.get('testset_sha256'):raise ValueError('고정 시험 기록의 내용/해시가 다릅니다.')
    actual={p.relative_to(folder).as_posix():p for p in files_in(folder)}
    expected_names=[r['path'] for r in expected]
    if len(set(expected_names))!=len(expected_names) or set(actual)!=set(expected_names):
        added=sorted(set(actual)-set(expected_names));missing=sorted(set(expected_names)-set(actual))
        raise ValueError(f'고정 시험 파일 목록이 바뀌었습니다. 추가 {added[:5]}, 누락 {missing[:5]}')
    for i,row in enumerate(expected,1):
        rel=Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('잘못된 시험 기록 경로')
        p=actual[row['path']]
        if p.is_symlink() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:
            raise ValueError('고정한 이미지/라벨 내용이 바뀌었습니다: '+str(p))
        if i%50==0 or i==len(expected):event('고정 teat 이미지·라벨 확인',i,len(expected),file=row['path'])
    result=dict(status='verified',folder=str(folder),testset_sha256=lock['testset_sha256'],
                images=lock['images'],labels=lock['labels'],class_counts=lock['class_counts'],
                verified_at=datetime.now(timezone.utc).isoformat())
    print('고정 시험 세트 확인:',result,flush=True)
    return result


def publish(built,folder):
    built,folder=Path(built),Path(folder)
    if folder.exists():return verify(folder)
    source=built/'test';candidates=files_in(source)
    images=[p for p in candidates if p.suffix.lower() in IMAGES]
    if not images:raise ValueError('완성된 test 이미지가 없습니다.')
    if set(p.with_suffix('.txt') for p in images)!={p for p in candidates if p.suffix.lower()=='.txt'}:
        raise ValueError('이미지와 TXT 짝이 맞지 않습니다.')
    sampling=json.loads((built/'sampling_report.json').read_text(encoding='utf-8'))
    folder.parent.mkdir(parents=True,exist_ok=True)
    stage=folder.parent/('.'+folder.name+'.partial_'+uuid.uuid4().hex[:8]);stage.mkdir()
    try:
        records=[];counts=Counter()
        for i,p in enumerate(candidates,1):
            rel=p.relative_to(source);target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            records.append(dict(path=rel.as_posix(),bytes=target.stat().st_size,sha256=sha(target)))
            if p.suffix.lower() in IMAGES:
                cid,_=parse_label(p.with_suffix('.txt').read_bytes());counts[NAMES[cid]]+=1
            if i%50==0 or i==len(candidates):event('고정 teat 폴더 저장',i,len(candidates),file=rel.as_posix())
        lock=dict(schema=1,names=NAMES,created_at=datetime.now(timezone.utc).isoformat(),
                  images=len(images),labels=len(images),class_counts=dict(counts),files=records,
                  testset_sha256=fingerprint(records),sampling=sampling)
        write_json(stage/LOCK,lock)
        verify(stage)
        if folder.exists():raise FileExistsError('저장 도중 teat 폴더가 생성되었습니다. 덮어쓰지 않습니다.')
        stage.rename(folder)
    except BaseException:
        if stage.exists():shutil.rmtree(stage)
        raise
    return dict(status='created',folder=str(folder),testset_sha256=lock['testset_sha256'],images=len(images),labels=len(images),class_counts=dict(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['publish','verify']);p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--built',type=Path);p.add_argument('--report',type=Path);a=p.parse_args()
    try:
        result=publish(a.built,a.folder) if a.action=='publish' else verify(a.folder)
        if a.report:a.report.parent.mkdir(parents=True,exist_ok=True);write_json(a.report,result)
        print('완료:',result,flush=True)
    except (ValueError,OSError,KeyError,IndexError,TypeError) as e:
        print('고정 시험 세트 확인 중단:',e,flush=True);raise SystemExit(2)
