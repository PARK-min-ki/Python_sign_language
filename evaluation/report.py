import base64,html,json
from pathlib import Path
from ksl.common import write_json


def pct(value):return '—' if value is None else f'{value:.1%}'


def card(row,original,crop):
    e=lambda x:html.escape(str(x))
    score='—' if row['score'] is None else f"{row['score']:.4f}"
    color='#15803d' if row['correct'] else '#dc2626'
    pictures=f'<img src="{original}" alt="원본 및 박스">'+(f'<img class="crop" src="{crop}" alt="실제 모델 입력">' if crop else '<p>손 미검출: 분류 입력 없음</p>')
    pipeline=''
    if row.get('detector_enabled'):
        ps='—' if row['pipeline_score'] is None else f"{row['pipeline_score']:.4f}"
        iou=('미검출' if row.get('localization_evaluated') else '정답 박스 없음') if row['iou'] is None else f"{row['iou']:.3f}"
        pipeline=f"<p>YOLO → <b>{e(row['pipeline_predicted_name'])}</b> · 점수 {ps} · IoU {iou} · {'성공' if row['pipeline_correct'] else '실패'}</p>"
    full=''
    if row.get('class_scores'):
        full='<details><summary>전체 클래스 점수</summary><div class="scores">'+''.join(f'<span>{e(n)}: {v:.5f}</span>' for n,v in sorted(row['class_scores'].items(),key=lambda x:-x[1]))+'</div></details>'
    return f'''<article><div class="filename">{row['index']}. {e(row['original_file'])}</div><div class="pictures">{pictures}</div>
<p>정답 <b>{e(row['true_name'])}</b> → 예측 <b>{e(row['predicted_name'])}</b> · <strong style="color:{color}">{'정답' if row['correct'] else '오답'}</strong></p>
<p>최고 점수 {score} · 입력 판정 {e(row['decision'])}</p><p>Top-3: {e(row['top3_text'])}</p>{pipeline}{full}<small>학습 해시 기록: {e(row['training_overlap'])}</small></article>'''


def write_report(out,summary,gallery,plots):
    out=Path(out);write_json(out/'gallery.json',gallery)
    e=lambda x:html.escape(str(x))
    m=summary['classifier'];input_title={'gt_boxes':'정답 손 박스 → 분류','cropped':'입력 크롭 → 분류','detector':'YOLO 손 검출 → 분류','yolo_detection':'YOLO 단일 모델 · 원본 → 자모·박스 동시 출력'}[summary['input_mode']]
    badges=''.join(f'<div class="stat">{label}<b>{value}</b></div>' for label,value in [('평가 사진',str(m['samples'])),('분류 정확도',pct(m['accuracy'])),('macro-F1',f"{m['macro_f1']:.3f}"),('오답·미검출',str(m['wrong'])),('점수 기준 통과율',pct(m['coverage']))])
    if summary['detector_enabled']:
        badges+=f"<div class='stat'>검출 연계 성공<b>{pct(summary['pipeline']['success_rate'])}</b></div>"
    if 'benchmark' in summary:
        b=summary['benchmark']
        badges+=f"<div class='stat'>Top-3 정확도<b>{pct(b['top3_accuracy'])}</b></div>"
        if b['latency_p50_ms'] is not None:badges+=f"<div class='stat'>추론 중앙값<b>{b['latency_p50_ms']:.2f} ms</b></div>"
    warning=summary['classifier_provenance']['message']
    if summary['detector_provenance']:warning+=' / 검출기: '+summary['detector_provenance']['message']
    if summary.get('label_warnings'):warning+=' / 내장 이름과 사용자 확정 순서의 불일치: '+json.dumps(summary['label_warnings'],ensure_ascii=False)
    rows=''.join('<tr>'+''.join(f'<td>{e(v)}</td>' for v in [r['name'],r['support'],r['correct'],r['wrong'],pct(r['precision']),pct(r['recall']),pct(r['f1'])])+'</tr>' for r in m['per_class'])
    figures=''.join('<figure><img src="data:image/png;base64,'+base64.b64encode((out/p).read_bytes()).decode()+'" alt="'+e(Path(p).stem)+'"></figure>' for p in plots)
    safe=lambda obj:json.dumps(obj,ensure_ascii=False,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>자모 모델 이미지별 평가</title>
<style>body{font:15px system-ui,sans-serif;background:#f1f5f9;color:#172033;margin:0}main{max-width:1240px;margin:auto;padding:24px}h1{margin:8px 0}.muted{color:#526079}.stats{display:flex;gap:12px;flex-wrap:wrap}.stat{padding:16px;background:white;border:1px solid #e2e8f0;border-radius:10px;min-width:140px}.stat b{display:block;font-size:27px}.warning{padding:14px;background:#fff7ed;border-left:4px solid #f59e0b}table{border-collapse:collapse;background:white}th,td{border:1px solid #cbd5e1;padding:8px;text-align:center}.scroll{overflow:auto}figure{margin:14px 0}figure img{max-width:100%;height:auto}.toolbar{display:flex;gap:7px;flex-wrap:wrap;position:sticky;top:0;background:#e2e8f0;padding:12px;z-index:2}select,input,button{padding:8px;font:inherit;max-width:100%;border:1px solid #94a3b8;border-radius:5px}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}article{padding:14px;background:white;border:1px solid #cbd5e1;border-radius:10px;overflow-wrap:anywhere}.filename{font-size:12px;margin-bottom:10px}.pictures{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.pictures img{max-width:100%;height:auto}.pictures img.crop{max-width:140px}.scores{display:flex;gap:8px;flex-wrap:wrap;font-size:12px;padding:8px}small{color:#64748b}details{margin:16px 0}button{cursor:pointer}@media(max-width:500px){main{padding:12px}#cards{display:block}article{margin:10px 0}}</style>
<main><p class="muted">KSL · 저장된 모델의 독립 실행 평가</p><h1>사진별 정답과 모델 출력을 확인하세요</h1><p>__INPUT__ · 초록: 정답 박스 / 주황: YOLO 박스</p><p class="warning">__WARNING__</p><div class="stats">__STATS__</div>
<p>__NOTE__</p><p class="muted">macro-F1: 시험 사진이 있는 정답 클래스만 평균. 임계값은 입력 허용/보류에만 적용하며 Top-1 정확도를 바꾸지 않습니다.</p>
<details><summary>클래스별 정답·오답·Precision·Recall·F1</summary><div class="scroll"><table><tr><th>글자</th><th>사진 수</th><th>정답</th><th>오답</th><th>Precision</th><th>Recall</th><th>F1</th></tr>__TABLE__</table></div></details>
<details><summary>평가 그래프 보기</summary>__FIGURES__</details>
<h2>이미지별 결과</h2><div class="toolbar"><select id="filter"><option value="all">전체</option><option value="wrong">분류 오답</option><option value="right">분류 정답</option><option value="high">0.85 이상인데 오답</option><option value="rejected">점수 기준 보류</option><option value="pipeline">YOLO 연계 실패</option></select><select id="true"></select><select id="pred"></select><input id="query" placeholder="파일명 검색"><select id="sort"><option value="index">파일 순서</option><option value="score">높은 점수 순</option></select><button id="prev">이전</button><button id="next">다음</button><span id="page"></span></div><div id="cards"></div>
<p class="muted">원본·실제 입력·박스 표시 사진·예측 JSON은 errors/ 아래 정답/예측 조합별 폴더에 있습니다. 전체 점수는 scores.csv를 확인하세요.</p></main>
<script>const rows=__ROWS__,names=__NAMES__;let page=0;const size=12;const el=id=>document.getElementById(id);const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
el('true').innerHTML='<option value="">정답 전체</option>'+names.map(n=>'<option>'+esc(n)+'</option>').join('');el('pred').innerHTML='<option value="">예측 전체</option>'+[...names,'미검출'].map(n=>'<option>'+esc(n)+'</option>').join('');
function render(){const q=el('query').value.toLowerCase(),f=el('filter').value,t=el('true').value,p=el('pred').value;let selected=rows.filter(r=>(!q||r.original_file.toLowerCase().includes(q))&&(!t||r.true_name===t)&&(!p||r.predicted_name===p)&&(f==='all'||f==='wrong'&&!r.correct||f==='right'&&r.correct||f==='high'&&!r.correct&&r.score!==null&&r.score>=.85||f==='rejected'&&!r.accepted||f==='pipeline'&&r.detector_enabled&&!r.pipeline_correct));if(el('sort').value==='score')selected.sort((a,b)=>(b.score??-1)-(a.score??-1));let pages=Math.max(1,Math.ceil(selected.length/size));page=Math.max(0,Math.min(page,pages-1));el('page').textContent=`${page+1}/${pages} · ${selected.length}장`;el('cards').innerHTML=selected.slice(page*size,(page+1)*size).map(r=>r.card_html).join('');}
['filter','true','pred','query','sort'].forEach(id=>el(id).addEventListener('input',()=>{page=0;render()}));el('prev').onclick=()=>{page--;render()};el('next').onclick=()=>{page++;render()};render();</script></html>'''
    replacements={'__INPUT__':e(input_title),'__WARNING__':e(warning),'__STATS__':badges,'__NOTE__':e(summary['note']),'__TABLE__':rows,'__FIGURES__':figures,'__ROWS__':safe(gallery),'__NAMES__':safe(summary['names'])}
    for k,v in replacements.items():page=page.replace(k,v)
    if not summary['detector_enabled']:
        page=page.replace(' · 초록: 정답 박스 / 주황: YOLO 박스',' · 초록: 정답 손 박스')
        page=page.replace('<option value="pipeline">YOLO 연계 실패</option>','')
    if summary.get('model_kind')=='yolo_detect':
        page=page.replace('분류 정확도','최고 점수 박스 자모 정확도').replace('검출 연계 성공','자모+위치 성공')
        page=page.replace('임계값은 입력 허용/보류에만 적용하며 Top-1 정확도를 바꾸지 않습니다.','검출 confidence 임계값에 따라 미검출과 정확도가 달라집니다. 정답 박스 crop 분류 정확도와 구분하세요.')
    (out/'report.html').write_text(page,encoding='utf-8')
