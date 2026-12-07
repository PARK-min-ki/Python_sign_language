"""Machine-readable progress and portable HTML image cards for Colab."""
import base64
import html
import io
import json
import time
from PIL import Image, ImageDraw

PREFIX = 'KSL_EVENT '


def event(kind='progress', **data):
    print(PREFIX + json.dumps(dict(kind=kind, **data), ensure_ascii=False, allow_nan=False), flush=True)


def progress(stage, current, total, **data):
    event(stage=stage, current=current, total=total, **data)


def thumbnail(image, gt=None, predicted=None, width=340):
    picture = image.convert('RGB').copy()
    draw = ImageDraw.Draw(picture)
    line = max(2, round(picture.width/200))
    if gt is not None:
        draw.rectangle(gt, outline='#16a34a', width=line)
        draw.text((max(0,gt[0])+3, max(0,gt[1])+3), 'GT', fill='#16a34a')
    if predicted is not None:
        draw.rectangle(predicted, outline='#f97316', width=line)
        draw.text((max(0,predicted[0])+3, max(0,predicted[1])+17), 'PRED', fill='#f97316')
    picture.thumbnail((width, int(width*.80)))
    stream = io.BytesIO()
    picture.save(stream, format='JPEG', quality=78)
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def sample_card(record, source_thumb, crop_thumb=None):
    escape = lambda value: html.escape(str(value))
    correct = record.get('correct', False)
    color = '#15803d' if correct else '#dc2626'
    extras = ''
    if record.get('detector_enabled'):
        extras = (f"<p>YOLO→분류: <b>{escape(record.get('pipeline_predicted') or '손 미검출')}</b> · "
                  f"분류 점수: {format(record['pipeline_score'], '.3f') if record.get('pipeline_score') is not None else '—'} · IoU: {record.get('iou',0):.3f} · 전체 판정: "
                  f"{'정답' if record.get('pipeline_correct') else '실패'}</p>")
    if 'accepted' in record:
        extras += f'<p>점수 기준 입력 판정: <b>{escape(record.get("decision","보류"))}</b></p>'
    crop = f'<img src="{crop_thumb}" style="max-width:120px;max-height:120px" alt="모델 입력 크롭">' if crop_thumb else ''
    return (f'<article style="border:1px solid #cbd5e1;border-radius:12px;padding:12px;margin:8px 0;color:#172033;background:white;max-width:760px">'
            f'<div style="font-size:12px;word-break:break-all">{escape(record.get("original_file",record.get("id","")))}</div>'
            f'<div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap"><img src="{source_thumb}" style="max-width:100%" alt="원본과 박스">{crop}</div>'
            f'<p>정답 <b>{escape(record["true_name"])}</b> → 분류 예측 <b>{escape(record["predicted_name"])}</b> · '
            f'점수 {record["score"]:.3f} · <b style="color:{color}">{"정답" if correct else "오답"}</b></p>'
            f'<p style="font-size:12px">Top-3: {escape(record.get("top3_text",""))}</p>{extras}</article>')


def keras_monitor(tf, data, rows, meta, out, stage, stage_epochs, completed_epochs, max_epochs, preview_count=6):
    """Only validation examples are inspected during training; never the test set."""
    import csv
    import numpy as np
    from pathlib import Path
    data, out = Path(data), Path(out)
    by_class = {}
    for row in rows:
        if row['split'] == 'val':
            by_class.setdefault(row['name'], []).append(row)
    # Deterministic class-spread selection; never read test images here.
    selected = [by_class[name][0] for name in meta['names'] if name in by_class][:preview_count]
    preview_images=[]
    for row in selected:
        with Image.open(data/row['crop']) as image:
            preview_images.append(np.asarray(image.convert('RGB'),np.float32))
    preview_inputs = {'image':np.stack(preview_images)} if selected else None
    log_path = out/'epoch_progress.csv'
    preview_log = out/'epoch_validation_predictions.jsonl'
    class Monitor(tf.keras.callbacks.Callback):
        seen_epochs = 0
        def on_epoch_begin(self, epoch, logs=None):
            self.epoch = epoch
            self.started = time.monotonic()
            self.last_update = 0.
            event('epoch', stage=stage, epoch=epoch+1, stage_epochs=stage_epochs,
                  global_epoch=completed_epochs+epoch+1, max_epochs=max_epochs,
                  message='현재 epoch / 최대 예정 epoch (조기 종료 가능)')
        def on_train_batch_end(self, batch, logs=None):
            now = time.monotonic()
            total = int(self.params.get('steps') or 0)
            if now-self.last_update < .35 and batch+1 != total:
                return
            self.last_update = now
            event('batch', stage=stage, current=batch+1, total=total,
                  epoch=self.epoch+1, stage_epochs=stage_epochs,
                  global_epoch=completed_epochs+self.epoch+1, max_epochs=max_epochs,
                  metrics={k:float(v) for k,v in (logs or {}).items()}, seconds=now-self.started)
        def on_epoch_end(self, epoch, logs=None):
            self.seen_epochs += 1
            metrics = {k:float(v) for k,v in (logs or {}).items()}
            record = dict(stage=stage, epoch=epoch+1, global_epoch=completed_epochs+epoch+1,
                          max_epochs=max_epochs, seconds=time.monotonic()-self.started, **metrics)
            first = not log_path.exists()
            with log_path.open('a',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['stage','epoch','global_epoch','max_epochs','seconds','loss','accuracy','val_loss','val_accuracy'])
                if first: writer.writeheader()
                writer.writerow(record)
            event('epoch_end', **record)
            if not selected:
                return
            scores = self.model(preview_inputs, training=False).numpy()
            cards=[]
            with preview_log.open('a',encoding='utf-8') as stream:
                for row, probabilities in zip(selected,scores):
                    order=np.argsort(probabilities)[::-1][:3]
                    result=dict(id=row['id'], original_file=row.get('original_file',row['source_rel']),
                                true_name=row['name'],predicted_name=meta['names'][int(order[0])],
                                score=float(probabilities[order[0]]),correct=meta['names'][int(order[0])]==row['name'],
                                top3_text=' / '.join(f'{meta["names"][i]} {probabilities[i]:.3f}' for i in order),
                                stage=stage,epoch=epoch+1,global_epoch=completed_epochs+epoch+1,split='val')
                    stream.write(json.dumps(result,ensure_ascii=False)+'\n')
                    with Image.open(data/row['crop']) as image:
                        cards.append(sample_card(result,thumbnail(image,width=180)))
            content=f'<h3>Epoch {completed_epochs+epoch+1}: 고정 검증 사진 예측 — 시험 사진은 사용하지 않음</h3>'+''.join(cards)
            destination=out/'epoch_previews'/f'{completed_epochs+epoch+1:03d}_{stage}.html'
            destination.parent.mkdir(exist_ok=True)
            destination.write_text('<meta charset="utf-8">'+content,encoding='utf-8')
            event('preview', stage=stage, html=content, file=str(destination))
    return Monitor()
