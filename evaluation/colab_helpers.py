"""Notebook-side progress display. Uses only the Colab kernel and stdlib/Pillow."""
import base64
import csv
import hashlib
import html
import io
import json
import os
import queue
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from pathlib import Path


def status_html(title, current=0, total=0, detail='', elapsed=0):
    count=f'{current:,} / {total:,} ({100*current/total:.1f}%)' if total else '진행 중'
    bar=f'<progress value="{current}" max="{total}" style="width:100%"></progress>' if total else '<progress style="width:100%"></progress>'
    return (f'<div style="background:#eef2ff;border:1px solid #c7d2fe;border-radius:10px;padding:12px;color:#172033">'
            f'<b>{html.escape(str(title))}</b> · {count} · 경과 {elapsed:.1f}초{bar}'
            f'<div style="font-size:13px;white-space:pre-wrap">{html.escape(str(detail))}</div></div>')


def run_live(command, *, cwd=None, env=None, log_dir=None, title=None):
    from IPython.display import HTML, display
    command=[str(x) for x in command]
    label=title or Path(command[0]).name
    status=display(HTML(status_html(label)),display_id=True)
    live=display(HTML(''),display_id=True)
    text=display(HTML(''),display_id=True)
    recent=deque(maxlen=10);events=queue.Queue();started=time.monotonic();updated=0.;last_picture=0.
    stage,current,total,detail=label,0,0,''
    log_dir=Path(log_dir or '/content/ksl_logs');log_dir.mkdir(parents=True,exist_ok=True)
    destination=log_dir/(time.strftime('%H%M%S')+'_'+str(time.time_ns())+'.log')
    process=subprocess.Popen(command,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    def reader():
        try:
            for line in process.stdout:events.put(line.rstrip())
        finally:events.put(None)
    threading.Thread(target=reader,daemon=True).start()
    try:
        ended=False
        with destination.open('w',encoding='utf-8') as log:
            log.write('COMMAND '+repr(command)+'\n')
            while not ended:
                try:line=events.get(timeout=.25)
                except queue.Empty:line=''
                now=time.monotonic()
                if line is None:
                    ended=True
                elif line.startswith('KSL_EVENT '):
                    entry=json.loads(line[len('KSL_EVENT '):])
                    log.write(json.dumps({k:v for k,v in entry.items() if k!='html'},ensure_ascii=False)+'\n');log.flush()
                    stage=entry.get('stage',label)
                    current=int(entry.get('current',entry.get('epoch',0)));total=int(entry.get('total',entry.get('stage_epochs',0)))
                    details=[]
                    if 'global_epoch' in entry:
                        details.append(f"전체 epoch {entry['global_epoch']} / 최대 {entry['max_epochs']} · 현재 단계 {entry.get('epoch',0)}/{entry.get('stage_epochs','?')}")
                    metrics=entry.get('metrics',{})
                    for key in ('loss','accuracy','val_loss','val_accuracy'):
                        value=entry.get(key,metrics.get(key))
                        if value is not None:details.append(f'{key}: {float(value):.4f}')
                    for key in ('message','file','archive'):
                        if entry.get(key):details.append(str(entry[key]))
                    if entry.get('kind')=='sample':
                        details.append(f"정답 {entry['true_name']} → 예측 {entry['predicted_name']} · 점수 {entry['score']:.3f} · {'정답' if entry['correct'] else '오답'}")
                    detail=' | '.join(details)
                    if 'html' in entry and (now-last_picture>.25 or entry['kind']=='preview' or current==total):
                        live.update(HTML(entry['html']));last_picture=now
                    if entry['kind'] in ('epoch_end','message'):
                        recent.append(stage+' | '+detail)
                    if entry['kind']=='summary':
                        recent.append('시험 완료: '+entry.get('html_file',''))
                elif line:
                    recent.append(line);log.write(line+'\n');log.flush()
                if now-updated>.3 or ended:
                    status.update(HTML(status_html(stage,current,total,detail,now-started)))
                    text.update(HTML('<pre style="max-height:180px;overflow:auto;white-space:pre-wrap">'+html.escape('\n'.join(recent))+'</pre>'))
                    updated=now
            code=process.wait()
    except BaseException:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        raise
    finally:
        process.stdout.close()
    if code:
        raise RuntimeError(f'{label} 실패 (exit {code}). 위 로그 또는 {destination} 확인.\n'+'\n'.join(recent))
    status.update(HTML(status_html(label+' 완료',1,1,f'로그: {destination}',time.monotonic()-started)))
    return destination


def copy_live(source, destination):
    from IPython.display import HTML, display
    source,destination=Path(source),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    total=source.stat().st_size;current=0;started=time.monotonic();last=0
    handle=display(HTML(status_html('복사: '+source.name,0,total)),display_id=True)
    temporary=destination.with_name(destination.name+'.partial')
    try:
        with source.open('rb') as src,temporary.open('wb') as dst:
            while chunk:=src.read(4*1024**2):
                dst.write(chunk);current+=len(chunk)
                now=time.monotonic()
                if now-last>.3 or current==total:
                    handle.update(HTML(status_html('복사: '+source.name,current,total,'바이트 기준',now-started)));last=now
        if current!=total:raise IOError('복사한 파일 크기가 다릅니다.')
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    return destination


def extract_testset(path, destination):
    from IPython.display import HTML, display
    path=Path(path)
    if path.is_dir():
        if (path/'manifest.jsonl').is_file():return path
        if (path/'testset/manifest.jsonl').is_file():return path/'testset'
        raise FileNotFoundError('시험 폴더에 manifest.jsonl이 없습니다.')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(path) as archive:
        entries=archive.infolist();seen=set();total=0
        for info in entries:
            item=Path(info.filename)
            if item.is_absolute() or '..' in item.parts or not item.parts or item.parts[0]!='testset' or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('시험 ZIP 경로 오류: '+info.filename)
            if info.filename in seen:raise ValueError('시험 ZIP에 같은 경로가 두 번 있습니다.')
            seen.add(info.filename);total+=info.file_size
        if total>40*1024**3:raise ValueError('시험 ZIP 해제 크기가 40 GiB를 넘습니다.')
        handle=display(HTML(status_html('고정 시험 세트 열기',0,len(entries))),display_id=True)
        for index,info in enumerate(entries,1):
            archive.extract(info,destination)
            if index%25==0 or index==len(entries):handle.update(HTML(status_html('고정 시험 세트 열기',index,len(entries))))
    result=destination/'testset'
    if not (result/'manifest.jsonl').is_file():raise FileNotFoundError('heldout_test.zip 형식이 아닙니다.')
    return result


def show_evaluation(folder):
    from IPython.display import HTML, display
    folder=Path(folder);summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    metrics=summary['classifier']
    cards=(f'<h3>시험 {summary["test_samples"]}장 완료</h3><p>정답 크롭 분류 정확도 <b>{metrics["accuracy"]:.1%}</b> · '
           f'macro-F1 <b>{metrics["macro_f1"]:.3f}</b> · 점수 기준 통과율 <b>{metrics["coverage"]:.1%}</b></p>')
    if summary['detector_enabled']:
        pipeline=summary['pipeline']
        cards+=f'<p>YOLO 손 위치 + 자모 정답 <b>{pipeline["success_rate"]:.1%}</b> · 손 미검출 {pipeline["missed"]}장</p>'
    cards+='<p>'+html.escape(summary['split_warning'])+'</p>'
    display(HTML(cards))
    # Interactive filter and pagination directly in Colab; CSV/HTML contain ALL images.
    import ipywidgets as widgets
    records=[json.loads(x) for x in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    gallery=json.loads((folder/'gallery.json').read_text(encoding='utf-8'))
    filter_box=widgets.Dropdown(options=[('전체','all'),('분류 오답','wrong'),('분류 정답','right'),('YOLO→분류 실패','pipeline')],description='보기')
    query=widgets.Text(description='검색',placeholder='파일명, 정답, 예측')
    page=widgets.IntSlider(value=1,min=1,max=max(1,(len(gallery)+5)//6),description='페이지')
    output=widgets.Output()
    def render(*args):
        term=query.value.strip().lower()
        selected=[r for r in gallery if (not term or term in (r['original_file']+' '+r['true_name']+' '+r['predicted_name']).lower())
                  and (filter_box.value=='all' or filter_box.value=='wrong' and not r['correct']
                  or filter_box.value=='right' and r['correct'] or filter_box.value=='pipeline' and r['detector_enabled'] and not r['pipeline_correct'])]
        page.max=max(1,(len(selected)+5)//6)
        with output:
            output.clear_output(wait=True)
            display(HTML(f'<p>검색 결과 {len(selected)}장 · {page.value}/{page.max} 페이지</p>'+''.join(r['card_html'] for r in selected[(page.value-1)*6:page.value*6])))
    for widget in (filter_box,query,page):widget.observe(render,names='value')
    display(widgets.VBox([widgets.HBox([filter_box,query]),page,output]));render()
    import pandas as pd
    display(pd.read_csv(folder/'predictions.csv').head(20))
    display(pd.DataFrame(metrics['per_class']))
    display(pd.DataFrame(metrics['confusion_matrix_rows_true_columns_pred'],index=summary['names'],columns=summary['names']).style.background_gradient(cmap='Blues'))
    print('전체 결과:',folder/'report.html')
    print('모든 이미지 수치:',folder/'predictions.csv')
    print('모든 클래스 점수:',folder/'scores.csv')
    return summary
