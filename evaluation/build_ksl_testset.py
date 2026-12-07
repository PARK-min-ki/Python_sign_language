"""Audit Korean fingerspelling labels, exclude invalid data, reserve a fixed test set,
and split all remaining clean unique images into train/check (90/10 by default).

Dependencies: Pillow. Originals are never renamed, moved, or overwritten.
python build_ksl_testset.py --input datasets --out testset_run --per-class 100
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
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

NAMES = list('ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅐㅑㅒㅓㅔㅕㅖㅗㅛㅜㅠㅡㅣㅚㅟㅢ')
KEYS = ['r','s','e','f','a','q','t','d','w','c','z','x','v','g',
        'k','o','i','oo','j','p','u','pp','h','y','n','b','m','l','hl','nl','ml']
ALIASES = {**dict(zip(KEYS, range(31))), **dict(zip(NAMES, range(31))), 'O':17, 'P':21}
IMAGES = {'.jpg','.jpeg','.jpj','.png','.bmp'}
ARCHIVES = ('.zip','.tar','.tar.gz','.tgz','.tar.bz2','.tbz2','.tar.xz','.txz')


def event(stage, current=0, total=0, **extra):
    print('KSL_EVENT '+json.dumps(dict(kind='progress',stage=stage,current=current,total=total,**extra),ensure_ascii=False),flush=True)


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def write_csv(path, rows, fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def natural(value):
    return tuple((0,int(s)) if s.isdigit() else (1,s) for s in re.split(r'(\d+)',str(value)))


def clean_name(name):
    name=unicodedata.normalize('NFC',name.replace('\\','/'))
    if '\x00' in name or name.startswith('/') or re.match(r'^[A-Za-z]:',name) or '..' in name.split('/'):
        raise ValueError('허용하지 않는 압축 경로: '+repr(name))
    return PurePosixPath(*[s for s in name.split('/') if s not in ('','.')]).as_posix()


def visible(name):
    return not any(s.startswith('.') or s=='__MACOSX' for s in PurePosixPath(name).parts)


@contextmanager
def archive_files(path, max_bytes):
    zipped=zipfile.is_zipfile(path)
    archive=zipfile.ZipFile(path) if zipped else tarfile.open(path,'r|*')
    temp=tempfile.TemporaryDirectory(prefix='ksl_tar_') if not zipped else None
    try:
        entries={};total=0
        for index,entry in enumerate(archive.infolist() if zipped else archive):
            if index>=250000:raise ValueError('압축 내부 파일 수가 250,000개를 초과합니다.')
            original=entry.filename if zipped else entry.name;name=clean_name(original)
            if zipped:
                mode=entry.external_attr>>16
                if stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR):raise ValueError('링크/특수 파일: '+name)
                directory,size=entry.is_dir(),entry.file_size
            else:
                if not (entry.isfile() or entry.isdir()):raise ValueError('링크/특수 파일: '+name)
                directory,size=entry.isdir(),entry.size
            if directory:continue
            if name in entries:raise ValueError('압축 내부 중복 이름: '+name)
            total+=size
            if size>128*1024**2 or total>max_bytes:raise ValueError('압축 크기 제한 초과: '+str(path))
            if zipped:entries[name]=entry
            else:
                target=Path(temp.name)/str(index)
                with archive.extractfile(entry) as source,target.open('wb') as dest:shutil.copyfileobj(source,dest)
                entries[name]=target
            if index%1000==0:event('압축 목록 읽기',index+1,0,file=Path(path).name)
        def read(name):
            return archive.read(entries[name]) if zipped else entries[name].read_bytes()
        yield entries,read
    finally:
        archive.close()
        if temp:temp.cleanup()


def parse_label(data):
    lines=[line.split() for line in data.decode('utf-8-sig').splitlines() if line.strip()]
    if len(lines)!=1 or len(lines[0])!=5:raise ValueError('TXT에는 손 한 개의 YOLO 라벨: class x_center y_center width height가 필요합니다.')
    values=list(map(float,lines[0]))
    if not all(math.isfinite(v) for v in values) or values[0]!=int(values[0]):raise ValueError('TXT 숫자/클래스 ID 오류')
    cid=int(values[0]);x,y,w,h=values[1:]
    if not 0<=cid<31:raise ValueError(f'확정한 클래스 ID 0~30 범위를 벗어났습니다: {cid}')
    if not (0<w<=1 and 0<h<=1 and min(x-w/2,y-h/2)>=-1e-5 and max(x+w/2,y+h/2)<=1+1e-5):raise ValueError('TXT 바운딩박스가 정규화된 이미지 범위를 벗어납니다.')
    return cid,values[1:]


def folder_class(logical, overrides):
    parts=PurePosixPath(logical).parent.parts
    for i in range(len(parts)-1,-1,-1):
        part=unicodedata.normalize('NFC',parts[i]);match=re.fullmatch(r'(\d+)_(.+)',part)
        number=int(match[1]) if match else None;key=match[2] if match else part
        value=overrides.get(part,overrides.get(key,ALIASES.get(key)))
        if isinstance(value,str):value=NAMES.index(value) if value in NAMES else None
        if value is None and part.isdigit() and 0<=int(part)<31:value=int(part)
        if value is not None:
            value=int(value)
            if not 0<=value<31:raise ValueError('폴더 매핑 ID 범위 오류: '+part)
            if number is not None and number!=value:raise ValueError('폴더 숫자와 자모 이름 불일치: '+part)
            return value,'/'.join(parts[:i])
    return None,''


def pair_label(name, entries):
    p=PurePosixPath(name);choices={str(p.with_suffix('.txt'))};parts=list(p.parts)
    if 'images' in parts:
        parts[parts.index('images')]='labels';choices.add(str(PurePosixPath(*parts).with_suffix('.txt')))
    found=sorted(c for c in choices if c in entries)
    if len(found)!=1:raise ValueError('대응 TXT가 없거나 두 곳에 있습니다: '+name)
    return found[0]


def balanced_pick(rows, n, seed):
    groups=defaultdict(list)
    for row in rows:groups[row['source_group']].append(row)
    rng=random.Random(seed);sources=sorted(groups);rng.shuffle(sources)
    quota={s:0 for s in sources};remaining=n
    while remaining:
        for s in sources:
            if quota[s]<len(groups[s]):quota[s]+=1;remaining-=1
            if not remaining:break
    selected=[]
    for s in sorted(groups):
        group=sorted(groups[s],key=lambda r:natural(r['original_image']));count=quota[s]
        # Spread the sample over each source's filename sequence, rather than taking its first frames.
        for i in range(count):
            lo=i*len(group)//count;hi=(i+1)*len(group)//count
            selected.append(group[rng.randrange(lo,hi)])
    return selected


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()


def pixel_info(blob):
    from PIL import Image
    with Image.open(io.BytesIO(blob)) as im:
        fmt=im.format;rgb=im.convert('RGB');rgb.load()
    ext={'JPEG':'.jpg','PNG':'.png','BMP':'.bmp'}.get(fmt)
    if not ext:raise ValueError('JPEG/PNG/BMP 이미지가 아닙니다.')
    return rgb,ext,hashlib.sha256(rgb.tobytes()+f'{rgb.width}x{rgb.height}'.encode()).hexdigest()


def existing_test(folder):
    """Verify the fixed test set without requiring any external metadata or helper."""
    folder=Path(folder);lock=json.loads((folder/'frozen_testset.json').read_text(encoding='utf-8'))
    files=lock['files'];digest=hashlib.sha256(json.dumps(files,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if lock['names']!=NAMES or digest!=lock['testset_sha256']:raise ValueError('teat 고정 기록이 올바르지 않습니다.')
    actual={p.relative_to(folder).as_posix():p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGES|{'.txt'}}
    if len({r['path'] for r in files})!=len(files) or set(actual)!={r['path'] for r in files}:raise ValueError('teat 파일 목록이 바뀌었습니다.')
    for i,r in enumerate(files,1):
        rel=Path(r['path']);p=actual[r['path']]
        if rel.is_absolute() or '..' in rel.parts or p.is_symlink() or p.stat().st_size!=r['bytes'] or file_hash(p)!=r['sha256']:
            raise ValueError('teat 이미지/TXT 내용이 바뀌었습니다: '+str(p))
        if i%50==0 or i==len(files):event('기존 teat 동일성 검사',i,len(files),file=r['path'])
    rows=[]
    for rel,p in sorted(actual.items()):
        if p.suffix.lower() not in IMAGES:continue
        cid,box=parse_label(p.with_suffix('.txt').read_bytes());_,ext,pixel=pixel_info(p.read_bytes())
        rows.append(dict(path=p,relative=rel,class_id=cid,bbox=box,sha256_pixels=pixel))
    if not rows:raise ValueError('기존 teat에 사진이 없습니다.')
    if len({r['sha256_pixels'] for r in rows})!=len(rows):raise ValueError('기존 teat 안에 동일 픽셀 사진이 중복되어 있습니다.')
    return rows,lock


def manual_exclusions(path):
    result={}
    if not path:return result
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or not {'id','exclude'}<=set(reader.fieldnames):raise ValueError('제외 CSV에는 id, exclude 열이 필요합니다.')
        for row in reader:
            if row.get('exclude','').strip().lower() in {'1','true','yes','y','제외'}:
                key=row.get('sha256_pixels') or row['id']
                if not key:raise ValueError('제외 CSV의 id 또는 sha256_pixels가 비어 있습니다.')
                result[key]=row.get('reason') or '검토 후 사용자 제외'
    return result


def split_remaining(rows,check_ratio,seed):
    """Exact per-class rounded count, proportional allocation across collection sources."""
    rng=random.Random(seed);groups=defaultdict(list)
    for row in rows:groups[row['source_group']].append(row)
    wanted=int(math.floor(len(rows)*check_ratio+0.5))
    sources=sorted(groups);rng.shuffle(sources)
    quotas={s:int(len(groups[s])*check_ratio) for s in sources}
    ranked=sorted(sources,key=lambda s:-(len(groups[s])*check_ratio-quotas[s]))
    for s in ranked[:wanted-sum(quotas.values())]:quotas[s]+=1
    train=[];check=[]
    for s in sorted(groups):
        group=sorted(groups[s],key=lambda r:natural(r['original_image']));rng.shuffle(group)
        check.extend(group[:quotas[s]]);train.extend(group[quotas[s]:])
    return train,check


FIELDS=['id','class_id','name','source_group','original_image','original_label','sha256_pixels','sha256_file',
        'width','height','bbox','duplicate_of','status','reason','selected','selected_file','output_sha256_file','output_label_sha256']


def make_audit(out,records,cache,thumbnails=True):
    """Portable report. Model disagreement is never treated as proof of a bad label."""
    from PIL import Image,ImageDraw
    rejected=out/'rejected';rejected.mkdir(exist_ok=True)
    cards=[]
    for i,r in enumerate(records,1):
        image=cache/(r['id']+'.image');label=cache/(r['id']+'.txt')
        if r['status']=='rejected':
            target=rejected/r['id'];target.mkdir(exist_ok=True)
            if image.exists():shutil.copy2(image,target/('original'+r.get('extension','.bin')))
            for li in range(2):
                p=cache/(r['id']+f'.label{li}.txt')
                if p.exists():shutil.copy2(p,target/p.name)
            if label.exists():shutil.copy2(label,target/'original.txt')
            write_json(target/'reason.json',{k:v for k,v in r.items() if not k.startswith('_')})
        thumb=''
        if thumbnails and image.exists():
            try:
                with Image.open(image) as im:im=im.convert('RGB')
                box=r.get('bbox')
                if box:
                    x,y,w,h=box
                    ImageDraw.Draw(im).rectangle(((x-w/2)*im.width,(y-h/2)*im.height,(x+w/2)*im.width,(y+h/2)*im.height),outline='#ef4444',width=max(2,im.width//180))
                im.thumbnail((320,240));thumb='review/thumbs/'+r['id']+'.jpg'
                target=out/thumb;target.parent.mkdir(parents=True,exist_ok=True);im.save(target,quality=78)
            except (OSError,ValueError):pass
        cards.append({k:r.get(k,'') for k in ('id','name','class_id','status','reason','original_image','original_label','selected_file','sha256_pixels')}|dict(thumbnail=thumb,raw_label=r.get('raw_label','')))
        if i%50==0 or i==len(records):event('라벨 검토 이미지·오류 격리',i,len(records),file=r.get('original_image',''))
    errors=[dict(id=r['id'],file=r['original_image'] or r['original_label'],error=r['reason'],class_id=r['class_id'],name=r['name']) for r in records if r['status']=='rejected']
    write_csv(out/'input_errors.csv',errors,['id','file','error','class_id','name'])
    write_csv(out/'all_candidates.csv',records,FIELDS)
    write_csv(out/'duplicates.csv',[r for r in records if r['status']=='duplicate'],FIELDS)
    manual=[dict(id=r['id'],exclude=0,reason='',sha256_pixels=r['sha256_pixels'],name=r['name'],status=r['status'],original_image=r['original_image']) for r in records if r['status'] not in {'duplicate','rejected'}]
    write_csv(out/'manual_exclusions_template.csv',manual,['id','exclude','reason','sha256_pixels','name','status','original_image'])
    write_json(out/'review_rows.json',cards)
    payload=json.dumps(cards,ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>KSL 라벨 검사</title>
<style>body{font:15px system-ui;background:#f3f5f8;color:#172337;margin:24px}header{max-width:1100px}button,select,input{font:inherit;padding:9px;margin:4px}#cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}article{background:white;border:1px solid #d3dae4;border-radius:10px;padding:14px;overflow-wrap:anywhere}img{width:100%;height:225px;object-fit:contain;background:#eee}pre{white-space:pre-wrap}small{color:#57677b}.rejected{border-color:#df3939}</style>
<header><h1>라벨 검사 · 분할 결과</h1><p>빨간 사각형은 TXT의 박스입니다. <b>손모양의 의미가 라벨과 맞는지는 자동 판정하지 않습니다.</b> 폴더·TXT 불일치도 어느 쪽이 정답인지 고치지 않고 제외했습니다. 번호는 확정된 0~30 순서입니다.</p>
<p>오류 목록: <a href="input_errors.csv">input_errors.csv</a> · 전체 목록: <a href="all_candidates.csv">all_candidates.csv</a> · <a href="manual_exclusions_template.csv">수동 제외 CSV</a> (exclude=1, reason 입력 후 노트북 EXCLUDE_CSV에 지정)</p>
<select id="status"><option value="">전체 상태</option><option>rejected</option><option>teat</option><option>train</option><option>check</option><option>duplicate</option><option>candidate</option></select>
<select id="klass"><option value="">전체 자모</option></select><input id="search" placeholder="경로·ID·오류 검색"><button id="prev">이전</button><button id="next">다음</button><p id="count"></p></header><main id="cards"></main>
<script id="data" type="application/json">__DATA__</script><script>
const rows=JSON.parse(document.getElementById('data').textContent),q=s=>document.getElementById(s);let page=0;
for(const name of [...new Set(rows.map(r=>r.name).filter(Boolean))]){const o=document.createElement('option');o.textContent=name;q('klass').append(o)}
function render(){const text=q('search').value.toLowerCase(),items=rows.filter(r=>(!q('status').value||r.status===q('status').value)&&(!q('klass').value||r.name===q('klass').value)&&JSON.stringify(r).toLowerCase().includes(text));page=Math.max(0,Math.min(page,Math.ceil(items.length/24)-1));q('cards').replaceChildren();q('count').textContent=`${items.length}개 · ${page+1}/${Math.max(1,Math.ceil(items.length/24))} 페이지`;
for(const r of items.slice(page*24,(page+1)*24)){const a=document.createElement('article');a.className=r.status;const h=document.createElement('h3');h.textContent=`${r.name||'라벨 미확인'} [${r.class_id}] · ${r.status}`;a.append(h);if(r.thumbnail){const im=document.createElement('img');im.src=r.thumbnail;im.loading='lazy';a.append(im)}for(const [label,value] of [['사유',r.reason],['원본',r.original_image||r.original_label],['TXT',r.raw_label],['ID',r.id],['저장',r.selected_file]]){const p=document.createElement('p');p.textContent=label+': '+(value||'—');a.append(p)}q('cards').append(a)}}
for(const id of ['status','klass','search'])q(id).addEventListener('input',()=>{page=0;render()});q('prev').onclick=()=>{page--;render()};q('next').onclick=()=>{page++;render()};render();</script></html>'''
    (out/'label_review.html').write_text(page.replace('__DATA__',payload),encoding='utf-8')
    reports=[out/'label_review.html']+[out/n for n in ('review_rows.json','input_errors.csv','all_candidates.csv','duplicates.csv','manual_exclusions_template.csv')]
    zip_files(out/'label_review.zip',reports+list((out/'review').rglob('*.jpg'))+list(rejected.rglob('*')),out,'라벨 검토 ZIP')
    return len(errors)


def zip_files(destination,files,root,title):
    files=sorted(p for p in files if p.is_file())
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        if Path(destination).name=='train_check.zip':
            for name in ('train','check'):
                if not any(p.relative_to(root).parts[0]==name for p in files):z.writestr(name+'/',b'')
        for i,p in enumerate(files,1):
            z.write(p,p.relative_to(root))
            if i%50==0 or i==len(files):event(title,i,len(files),file=p.name)


def build(inputs,out,per_class=100,class_ids=None,seed=42,allow_short=False,folder_map=None,
          save_merged=False,max_gib=40,origin_map=None,check_ratio=0.1,error_policy='exclude',
          frozen_dir=None,exclude_csv=None,review_thumbnails=True):
    inputs=[Path(p).resolve() for p in inputs];out=Path(out).resolve()
    if not inputs or len(set(inputs))!=len(inputs):raise ValueError('서로 다른 입력 경로를 지정하세요.')
    if any(not p.exists() for p in inputs):raise FileNotFoundError('입력 경로가 없습니다.')
    if any(p.is_dir() and (out==p or p in out.parents) for p in inputs):raise ValueError('결과 폴더는 입력 데이터 폴더 밖이어야 합니다.')
    if out.exists():raise ValueError('기존 결과를 덮어쓰지 않습니다. 새 OUT_DIR를 지정하세요: '+str(out))
    ids=list(range(31)) if class_ids is None else list(class_ids)
    if not ids or len(set(ids))!=len(ids) or any(i not in range(31) for i in ids):raise ValueError('class_ids는 서로 다른 0~30 정수여야 합니다.')
    if per_class<1 or max_gib<=0 or not 0<check_ratio<1:raise ValueError('추출 수/용량은 양수, check_ratio는 0~1 사이여야 합니다.')
    if error_policy not in {'exclude','stop'}:raise ValueError('error_policy는 exclude 또는 stop입니다.')
    frozen,lock=existing_test(frozen_dir) if frozen_dir else ([],None)
    manual=manual_exclusions(exclude_csv)
    out.mkdir(parents=True);overrides=folder_map or {};origin_map=origin_map or {}
    records=[];units=[];seen_files=set()
    for p in inputs:
        if p.is_file():
            if not p.name.lower().endswith(ARCHIVES):raise ValueError('입력 파일은 ZIP/TAR여야 합니다: '+str(p))
            units.append(('archive',p,None))
        else:
            files=[f for f in sorted(p.rglob('*')) if f.is_file() and visible(f.relative_to(p).as_posix())]
            if any(f.is_symlink() for f in files):raise ValueError('입력 폴더의 파일 링크는 지원하지 않습니다.')
            archives=[f for f in files if f.name.lower().endswith(ARCHIVES)]
            for f in archives:units.append(('archive',f,None))
            loose={clean_name(f.relative_to(p).as_posix()):f for f in files if not f.name.lower().endswith(ARCHIVES)}
            if any(PurePosixPath(n).suffix.lower() in IMAGES for n in loose):units.append(('folder',p,loose))
    def origin(path):
        for local,actual in sorted(origin_map.items(),key=lambda x:-len(x[0])):
            try:return str(Path(actual)/Path(path).relative_to(local))
            except ValueError:pass
        return str(path)
    with tempfile.TemporaryDirectory(prefix='ksl_candidates_') as cache_name:
        cache=Path(cache_name)
        def scan(unit,kind,entries,read):
            images=sorted((n for n in entries if PurePosixPath(n).suffix.lower() in IMAGES and visible(n)),key=natural)
            def original(name):return origin(unit)+'!'+name if kind=='archive' else origin(unit/name)
            used_labels=set()
            for i,name in enumerate(images,1):
                original_image=original(name)
                if original_image in seen_files:continue
                seen_files.add(original_image);uid=hashlib.sha256(original_image.encode()).hexdigest()[:20]
                r=dict(id=uid,class_id=None,name='',source_group=origin(unit),original_image=original_image,original_label='',
                       sha256_pixels='',sha256_file='',width=0,height=0,bbox=None,duplicate_of='',selected=False,
                       selected_file='',extension=PurePosixPath(name).suffix.lower(),status='candidate',reason='',raw_label='')
                issues=[]
                try:
                    blob=read(name);(cache/(uid+'.image')).write_bytes(blob);r['sha256_file']=hashlib.sha256(blob).hexdigest()
                    rgb,ext,pixel=pixel_info(blob);r.update(extension=ext,width=rgb.width,height=rgb.height,sha256_pixels=pixel)
                except (ValueError,OSError) as e:issues.append('이미지 읽기 오류: '+str(e))
                parts=list(PurePosixPath(name).parts);choices={str(PurePosixPath(name).with_suffix('.txt'))}
                if 'images' in parts:
                    parts[parts.index('images')]='labels';choices.add(str(PurePosixPath(*parts).with_suffix('.txt')))
                labels=sorted(n for n in choices if n in entries);used_labels.update(labels)
                try:
                    for li,label in enumerate(labels):
                        data=read(label);(cache/(uid+f'.label{li}.txt')).write_bytes(data)
                    if len(labels)!=1:raise ValueError('대응 TXT가 없거나 두 곳에 있습니다.')
                    label=labels[0];data=read(label);(cache/(uid+'.txt')).write_bytes(data)
                    r.update(original_label=original(label),raw_label=data.decode('utf-8-sig',errors='replace'))
                    cid,box=parse_label(data);r.update(class_id=cid,name=NAMES[cid],bbox=box)
                except (ValueError,OSError,UnicodeError) as e:
                    if labels:r['original_label']=' | '.join(original(n) for n in labels)
                    issues.append('TXT 오류: '+str(e))
                try:
                    logical=Path(origin(unit)).name+'/'+name if kind=='folder' else name
                    folder_id,parent=folder_class(logical,overrides)
                    if folder_id is not None and r['class_id'] is not None and folder_id!=r['class_id']:
                        raise ValueError(f"폴더 정답 ID {folder_id}({NAMES[folder_id]})와 TXT {r['class_id']}({r['name']}) 불일치")
                    if folder_id is None:parent=str(PurePosixPath(name).parent);parent='' if parent=='.' else parent
                    r['source_group']=origin(unit)+('::'+parent if parent else '')
                except ValueError as e:issues.append(str(e))
                if uid in manual or r['sha256_pixels'] in manual:issues.append('수동 제외: '+manual.get(r['sha256_pixels'],manual.get(uid,'')))
                if issues:r.update(status='rejected',reason=' | '.join(issues))
                records.append(r)
                if i%25==0 or i==len(images):event('이미지·TXT·폴더 검사',i,len(images),file=name,archive=unit.name)
            # Label-like files with no image pair cannot enter any split; record them for review.
            for label in sorted(n for n in entries if PurePosixPath(n).suffix.lower()=='.txt' and visible(n) and n not in used_labels and '_img_' in PurePosixPath(n).stem):
                key=original(label);uid=hashlib.sha256(key.encode()).hexdigest()[:20]
                if key in seen_files:continue
                seen_files.add(key);data=read(label);(cache/(uid+'.txt')).write_bytes(data)
                records.append(dict(id=uid,class_id=None,name='',source_group=origin(unit),original_image='',original_label=key,
                                    sha256_pixels='',sha256_file='',width=0,height=0,bbox=None,duplicate_of='',selected=False,selected_file='',
                                    extension='.bin',status='rejected',reason='사진 없이 TXT만 있습니다.',raw_label=data.decode('utf-8-sig',errors='replace')))
        for ui,(kind,unit,entries) in enumerate(units,1):
            event('데이터 출처 처리',ui,len(units),file=str(unit))
            if kind=='archive':
                with archive_files(unit,int(max_gib*1024**3)) as (entries,read):scan(unit,kind,entries,read)
            else:scan(unit,kind,entries,lambda name:entries[name].read_bytes())
        pixels=defaultdict(list)
        for r in records:
            if r['sha256_pixels']:pixels[r['sha256_pixels']].append(r)
        for group in pixels.values():
            signatures={(r['class_id'],tuple(round(v,8) for v in r['bbox'] or [])) for r in group}
            conflict=len(signatures)>1 or len(group)>1 and any(r['status']=='rejected' for r in group)
            if conflict:
                for r in group:r.update(status='rejected',reason=(r['reason']+' | ' if r['reason'] else '')+'동일 픽셀 사진의 라벨·좌표 또는 검증 상태가 충돌합니다. 관련 사본 모두 제외.')
            else:
                for r in group[1:]:r.update(status='duplicate',duplicate_of=group[0]['id'],reason='동일 픽셀·라벨 중복 사본. 한 번만 사용.')
        eligible=[r for r in records if r['status']=='candidate']
        for r in eligible:
            if r['class_id'] not in ids:r.update(status='not_requested',reason='CLASS_IDS에 없는 클래스')
        eligible=[r for r in eligible if r['class_id'] in ids]
        counts=Counter(r['class_id'] for r in eligible);valid_counts=Counter(r['class_id'] for r in records if r['status']!='rejected')
        rejected_counts=Counter(r['class_id'] for r in records if r['status']=='rejected')
        availability=[dict(class_id=i,name=n,requested=per_class if i in ids else 0,valid_pairs=valid_counts[i],
                           unique_images=counts[i],rejected=rejected_counts[i],duplicates=sum(r['class_id']==i and r['status']=='duplicate' for r in records),
                           shortage=max(0,per_class-counts[i]) if i in ids else 0) for i,n in enumerate(NAMES)]
        write_csv(out/'availability.csv',availability,list(availability[0]));shortages=[a for a in availability if a['shortage']]
        def abort(message):
            make_audit(out,records,cache,review_thumbnails)
            raise ValueError(message)
        unmatched=set(manual)-{v for r in records for v in (r['id'],r['sha256_pixels'])}
        if unmatched:abort('수동 제외 목록의 일부 사진을 입력에서 찾지 못했습니다: '+', '.join(sorted(unmatched)[:5]))
        if error_policy=='stop' and any(r['status']=='rejected' for r in records):abort('라벨 오류를 보고 중단했습니다. ERROR_POLICY=exclude이면 제외 후 계속합니다.')
        if shortages and not allow_short and not frozen:
            abort('정상 고유 사진이 자모당 요청 수보다 부족합니다: '+', '.join(f"{a['name']} {a['unique_images']}/{per_class}" for a in shortages)+'. availability.csv 확인. CLASS_IDS 조정 또는 ALLOW_SHORTAGE=True를 명시하세요.')
        chosen=[];frozen_map={}
        if frozen:
            if set(r['class_id'] for r in frozen)-set(ids):abort('기존 teat의 클래스가 CLASS_IDS와 다릅니다. 기존 폴더는 유지했습니다.')
            frozen_counts=Counter(r['class_id'] for r in frozen)
            if any(frozen_counts[c]>per_class or (not allow_short and frozen_counts[c]!=per_class) for c in ids):abort('기존 teat 수량과 PER_CLASS가 다릅니다. 새 세트는 FIXED_TEST_DIR을 새 폴더명으로 지정하세요.')
            pool={r['sha256_pixels']:r for r in eligible}
            for old in frozen:
                r=pool.get(old['sha256_pixels'])
                if r is None or r['class_id']!=old['class_id'] or any(abs(a-b)>1e-8 for a,b in zip(r['bbox'],old['bbox'])):
                    abort('기존 teat 사진이 현재 정상 후보에 없거나 라벨이 바뀌었습니다: '+old['relative']+'. 기존 teat를 변경하지 않습니다. 검토 후 새 FIXED_TEST_DIR을 지정하세요.')
                chosen.append(r);frozen_map[r['id']]=old
        else:
            for cid in ids:
                pool=[r for r in eligible if r['class_id']==cid];chosen.extend(balanced_pick(pool,min(per_class,len(pool)),seed+1009*cid))
        if not chosen:abort('정상 시험 사진이 없습니다.')
        test_hashes={r['sha256_pixels'] for r in chosen};remaining=[r for r in eligible if r['sha256_pixels'] not in test_hashes]
        train=[];check=[]
        for cid in ids:
            tr,ch=split_remaining([r for r in remaining if r['class_id']==cid],check_ratio,seed+40009+cid*1009);train.extend(tr);check.extend(ch)
        hash_sets=[{r['sha256_pixels'] for r in group} for group in (chosen,train,check)]
        assert not any(hash_sets[i]&hash_sets[j] for i in range(3) for j in range(i)), '분할 간 동일 픽셀 발견'
        assert len(chosen)+len(train)+len(check)==len(eligible), '정상 후보 누락'
        source_codes={s:f's{i:03d}' for i,s in enumerate(sorted({r['source_group'] for r in records}),1)}
        for split,group in [('test',chosen),('train',train),('check',check)]:
            folder=out/split;folder.mkdir()
            for i,r in enumerate(group,1):
                old=frozen_map.get(r['id']) if split=='test' else None
                stem=f"{r['class_id']:02d}_{KEYS[r['class_id']]}_{source_codes[r['source_group']]}_{r['id']}"
                rel=Path(old['relative']) if old else Path(stem+r['extension']);target=folder/rel;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(old['path'] if old else cache/(r['id']+'.image'),target)
                shutil.copy2(old['path'].with_suffix('.txt') if old else cache/(r['id']+'.txt'),target.with_suffix('.txt'))
                r.update(status='teat' if split=='test' else split,selected=split=='test',selected_file=split+'/'+rel.as_posix(),
                         output_sha256_file=file_hash(target),output_label_sha256=file_hash(target.with_suffix('.txt')))
                if i%25==0 or i==len(group):event(split+' 사진·라벨 저장',i,len(group),file=rel.as_posix())
        if save_merged:
            merged=out/'merged_all';merged.mkdir()
            for r in eligible:
                stem=r['id'];shutil.copy2(cache/(stem+'.image'),merged/(stem+r['extension']));shutil.copy2(cache/(stem+'.txt'),merged/(stem+'.txt'))
        selected_counts=Counter(r['class_id'] for r in chosen);train_counts=Counter(r['class_id'] for r in train);check_counts=Counter(r['class_id'] for r in check)
        by_source=Counter((r['class_id'],r['source_group']) for r in eligible);picked_sources=Counter((r['class_id'],r['source_group']) for r in chosen)
        tr_sources=Counter((r['class_id'],r['source_group']) for r in train);ch_sources=Counter((r['class_id'],r['source_group']) for r in check)
        sources=[dict(class_id=c,name=NAMES[c],source=s,available=n,selected=picked_sources[(c,s)],train=tr_sources[(c,s)],check=ch_sources[(c,s)]) for (c,s),n in sorted(by_source.items())]
        for row in availability:row.update(selected=selected_counts[row['class_id']],train=train_counts[row['class_id']],check=check_counts[row['class_id']])
        write_csv(out/'availability.csv',availability,list(availability[0]));write_csv(out/'source_counts.csv',sources,['class_id','name','source','available','selected','train','check'])
        write_csv(out/'selection_manifest.csv',chosen,FIELDS);write_csv(out/'split_manifest.csv',chosen+train+check,FIELDS)
        (out/'selection_manifest.jsonl').write_text(''.join(json.dumps({k:v for k,v in r.items() if not k.startswith('_')},ensure_ascii=False)+'\n' for r in chosen),encoding='utf-8')
        write_json(out/'classes.json',{str(i):n for i,n in enumerate(NAMES)})
        excluded=make_audit(out,records,cache,review_thumbnails)
        report=dict(schema=2,names=NAMES,source_ids=list(range(31)),seed=seed,per_class=per_class,class_ids=ids,
                    scanned_images=sum(bool(r['original_image']) for r in records),excluded_records=excluded,error_policy=error_policy,
                    total_valid_pairs=sum(r['status']!='rejected' for r in records),unique_images=len(eligible),
                    exact_duplicates=sum(r['status']=='duplicate' for r in records),selected=len(chosen),train=len(train),check=len(check),
                    selected_counts={NAMES[i]:selected_counts[i] for i in ids},check_ratio=check_ratio,allow_shortage=allow_short,
                    split_rounding='check = floor(클래스별 남은 수 × check_ratio + 0.5), train = 나머지 전량',
                    shortages=shortages,input_sources=[origin(p) for p in inputs],reused_frozen=bool(frozen),
                    frozen_testset_sha256=lock['testset_sha256'] if lock else None,
                    exact_pixel_overlap=dict(test_train=0,test_check=0,train_check=0),
                    method='시험은 출처별 균등 할당. 남은 정상 고유 사진은 클래스별 check 수를 정한 후 출처 비례 배분.',
                    semantic_limit='손모양의 의미나 박스가 실제 손을 둘렀는지 자동 검증하지 않음. HTML에서 검토 후 수동 제외 가능.',
                    independence='학습 이력은 확인할 수 없습니다. 현재 분할의 동일 픽셀 중복만 제거합니다. 비슷한 연속 프레임/동일 촬영자는 분리되지 않을 수 있습니다.')
        write_json(out/'sampling_report.json',report)
        basic=[out/n for n in ('classes.json','sampling_report.json','selection_manifest.csv','selection_manifest.jsonl','availability.csv','source_counts.csv')]
        zip_files(out/'testset.zip',list((out/'test').rglob('*'))+basic,out,'시험 ZIP 만들기')
        zip_files(out/'train_check.zip',list((out/'train').rglob('*'))+list((out/'check').rglob('*'))+[out/n for n in ('classes.json','sampling_report.json','split_manifest.csv','availability.csv','source_counts.csv')],out,'train·check ZIP 만들기')
        print(f"완료: teat {len(chosen)}, train {len(train)}, check {len(check)}, 오류 제외 {excluded}, 중복 제외 {report['exact_duplicates']}",flush=True)
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-class',type=int,default=100);p.add_argument('--class-ids',nargs='+',type=int)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--allow-shortage',action='store_true')
    p.add_argument('--save-merged',action='store_true');p.add_argument('--folder-map',type=Path)
    p.add_argument('--origin-map',type=Path);p.add_argument('--max-gib',type=float,default=40)
    p.add_argument('--check-ratio',type=float,default=.1);p.add_argument('--error-policy',choices=['exclude','stop'],default='exclude')
    p.add_argument('--frozen-test',type=Path);p.add_argument('--exclude-csv',type=Path);p.add_argument('--no-thumbnails',action='store_true')
    a=p.parse_args()
    try:
        build(a.input,a.out,a.per_class,a.class_ids,a.seed,a.allow_shortage,
              json.loads(a.folder_map.read_text()) if a.folder_map else None,a.save_merged,a.max_gib,
              json.loads(a.origin_map.read_text()) if a.origin_map else None,a.check_ratio,a.error_policy,
              a.frozen_test,a.exclude_csv,not a.no_thumbnails)
    except (ValueError,OSError,KeyError,tarfile.TarError,zipfile.BadZipFile) as e:
        print('데이터 정제·분할 중단:',e,flush=True);raise SystemExit(2)


if __name__=='__main__':main()
