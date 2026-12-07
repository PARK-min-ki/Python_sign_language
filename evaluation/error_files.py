import hashlib,re,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from ksl.common import write_json


def safe_name(text):
    clean=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',str(text)).strip(' .') or 'unknown'
    return clean if clean==text else clean+'_'+hashlib.sha256(str(text).encode()).hexdigest()[:6]


def font(size=22):
    path=Path(__file__).parent/'assets/KSLReport.otf'
    return ImageFont.truetype(str(path),size) if path.is_file() else ImageFont.load_default()


def review_image(image,record,gt=None,box=None):
    im=image.copy();draw=ImageDraw.Draw(im)
    if gt is not None:draw.rectangle(gt,outline='#16a34a',width=max(2,im.width//160))
    if box is not None:draw.rectangle(box,outline='#f97316',width=max(2,im.width//160))
    im.thumbnail((800,600));canvas=Image.new('RGB',(max(620,im.width),im.height+115),'white');canvas.paste(im,(0,115));draw=ImageDraw.Draw(canvas)
    score='—' if record['score'] is None else f"{record['score']:.4f}"
    lines=[f"정답: {record['true_name']}   예측: {record['predicted_name']}   점수: {score}",
           '초록: 정답 박스 / 주황: 검출 박스',record.get('reason','분류 오답')]
    for i,line in enumerate(lines):draw.text((12,8+i*32),line,font=font(22),fill='#172033')
    return canvas


def save_error(out,category,row,record,image,crop,gt=None,box=None,location_only=False):
    predicted=record['predicted_name']+('__위치오류' if location_only else '')
    folder=Path(out)/'errors'/category/('정답_'+safe_name(record['true_name']))/('예측_'+safe_name(predicted))
    folder.mkdir(parents=True,exist_ok=True)
    stem=row['id']+'_'+safe_name(Path(row['source_rel']).stem)[:70]
    source=folder/(stem+'_original'+row['original_suffix']);shutil.copy2(row['source'],source)
    paths={'original':source.relative_to(out).as_posix()}
    if crop is not None:
        path=folder/(stem+'_input.png');Image.fromarray(crop).save(path);paths['model_input']=path.relative_to(out).as_posix()
    path=folder/(stem+'_review.jpg');review_image(image,record,gt,box).save(path,quality=90);paths['review']=path.relative_to(out).as_posix()
    if row.get('label_path'):
        path=folder/(stem+'_label.txt');shutil.copy2(row['label_path'],path);paths['original_label']=path.relative_to(out).as_posix()
    path=folder/(stem+'_prediction.json')
    write_json(path,dict(record,files=paths,ground_truth_bbox_normalized=row['bbox'],pixel_sha256=row['sha256_pixels']))
    paths['prediction']=path.relative_to(out).as_posix()
    return dict(category=category,true_name=record['true_name'],predicted_name=record['predicted_name'],id=row['id'],**paths)
