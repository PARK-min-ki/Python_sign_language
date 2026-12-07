"""Inspect a TFLite classifier or raw Ultralytics YOLO detector without external metadata."""
import argparse,hashlib,json,math,platform,shutil,zipfile
from pathlib import Path
from class_order import NAMES,SOURCE_IDS
from ksl.common import write_json

KEYS=['r','s','e','f','a','q','t','d','w','c','z','x','v','g','k','o','i','oo','j','p','u','pp','h','y','n','b','m','l','hl','nl','ml']

def embedded_metadata(model):
    if not zipfile.is_zipfile(model):return {}
    with zipfile.ZipFile(model) as z:
        if 'metadata.json' not in z.namelist():return {}
        if z.getinfo('metadata.json').file_size>1024**2:raise ValueError('모델 내장 metadata.json이 너무 큽니다.')
        value=json.loads(z.read('metadata.json'))
        if not isinstance(value,dict):raise ValueError('모델 내장 메타데이터 형식 오류')
        return value


def prepare(model,out,crop_margin=.10,threads=2,input_range='auto',model_kind='auto',yolo_box_units='normalized'):
    import tensorflow as tf
    model,out=Path(model),Path(out)
    if model.suffix.lower()!='.tflite' or not model.is_file():raise ValueError('존재하는 .tflite 모델을 지정하세요.')
    if not math.isfinite(crop_margin) or crop_margin<0 or threads<1:raise ValueError('여백은 0 이상, 스레드 수는 1 이상이어야 합니다.')
    if input_range not in ('auto','raw_0_255','zero_one','minus_one_one'):raise ValueError('입력 전처리 설정 오류')
    if out.exists():raise ValueError('모델 작업 폴더는 새 경로여야 합니다. 설정 셀부터 새 실행을 시작하세요.')
    engine=tf.lite.Interpreter(model_path=str(model),num_threads=threads);engine.allocate_tensors()
    ins,outs=engine.get_input_details(),engine.get_output_details()
    if len(ins)!=1 or len(outs)!=1:raise ValueError('RGB 이미지 입력 하나·출력 텐서 하나인 모델만 지원합니다.')
    ishape=list(map(int,ins[0]['shape']));oshape=list(map(int,outs[0]['shape']))
    if len(ishape)!=4 or ishape[0]!=1:raise ValueError(f'배치 1의 4차원 RGB 입력이 필요합니다: {ishape}')
    if ishape[-1]==3:layout='NHWC';height,width=ishape[1:3]
    elif ishape[1]==3:layout='NCHW';height,width=ishape[2:4]
    else:raise ValueError(f'RGB 채널 위치를 확인할 수 없습니다: {ishape}')
    if height!=width or height<2:raise ValueError('현재 지원하는 모델 입력은 정사각 RGB입니다.')
    embedded=embedded_metadata(model)
    if oshape==[1,len(NAMES)]:kind='classifier'
    elif len(oshape)==3 and oshape[0]==1 and ((oshape[1]==len(NAMES)+4 and oshape[2]>35) or (oshape[2]==len(NAMES)+4 and oshape[1]>35)):
        kind='yolo_detect'
    else:raise ValueError(f'지원하지 않는 출력 {oshape}. 분류 [1,31] 또는 YOLO [1,35,N]/[1,N,35]가 필요합니다.')
    if model_kind not in ('auto',kind):raise ValueError(f'지정한 MODEL_KIND={model_kind}, 실제 출력 구조는 {kind}입니다.')
    if kind=='yolo_detect':
        if embedded.get('task') not in (None,'detect') or embedded.get('end2end') or embedded.get('head') not in (None,'Detect'):
            raise ValueError('raw YOLO Detect 출력만 지원합니다. NMS 포함·pose·segment·RT-DETR는 별도 해석이 필요합니다.')
        if not embedded and model_kind=='auto':
            raise ValueError('YOLO 모양 출력이지만 내장 모델 정보가 없습니다. raw YOLO 4+31 출력이 맞으면 MODEL_KIND="yolo_detect"와 YOLO_BOX_UNITS를 명시하세요.')
        if yolo_box_units not in ('normalized','pixels'):raise ValueError('YOLO 좌표 단위 설정 오류')
    preprocessing=('zero_one' if kind=='yolo_detect' else 'raw_0_255') if input_range=='auto' else input_range
    warnings=[];embedded_names=embedded.get('names',{})
    embedded_names={str(i):v for i,v in enumerate(embedded_names)} if isinstance(embedded_names,list) else embedded_names
    if embedded_names and len(embedded_names)!=len(NAMES):raise ValueError('내장 이름 개수와 31개 출력이 다릅니다.')
    for i,name in enumerate(NAMES):
        raw=embedded_names.get(str(i)) if embedded_names else None
        allowed={name,KEYS[i]}|({'O'} if i==17 else {'P'} if i==21 else set())
        if raw is not None and str(raw) not in allowed:
            warnings.append(dict(id=i,confirmed_name=name,expected_key=KEYS[i],embedded_name=raw,
                                 message='내장 표시 이름 불일치. 사용자 확정 ID 순서를 유지합니다. 실제 학습 라벨 ID도 확인하세요.'))
    out.mkdir(parents=True);shutil.copy2(model,out/'model.tflite')
    meta=dict(schema=2,names=NAMES,source_ids=SOURCE_IDS,mode='rgb' if kind=='classifier' else 'yolo_detect',
              model_kind=kind,input_layout=layout,image_size=height,input_height=height,input_width=width,
              crop_margin=crop_margin if kind=='classifier' else None,input_preprocessing=preprocessing,
              num_threads=threads,class_order_source='사용자가 확인한 31개 숫자 ID 순서',
              yolo_box_units=yolo_box_units if kind=='yolo_detect' else None,label_warnings=warnings)
    write_json(out/'metadata.json',meta);write_json(out/'classes.json',{str(i):n for i,n in enumerate(NAMES)})
    info=dict(model_name=model.name,sha256=hashlib.sha256(model.read_bytes()).hexdigest(),bytes=model.stat().st_size,
              model_kind=kind,input_layout=layout,input_shape=ishape,output_shape=oshape,
              input_dtype=str(ins[0]['dtype']),output_dtype=str(outs[0]['dtype']),
              input_quantization=[float(x) for x in ins[0]['quantization']],output_quantization=[float(x) for x in outs[0]['quantization']],
              class_names=NAMES,input_preprocessing=preprocessing,crop_margin=meta['crop_margin'],threads=threads,
              yolo_box_units=meta['yolo_box_units'],embedded_metadata=embedded,label_warnings=warnings,
              tensorflow=tf.__version__,python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),
              note='YOLO는 원본 사진을 RGB letterbox(114)·0~1로 입력. 분류기는 정답 박스 crop 및 지정한 정규화 사용. 이름 경고는 가중치가 잘못 학습됐다는 증거가 아닙니다.')
    write_json(out/'model_info.json',info)
    print('모델 확인 완료:',kind,layout,ishape,'→',oshape,'입력:',preprocessing,flush=True)
    for warning in warnings:print('클래스 이름 확인:',warning,flush=True)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--crop-margin',type=float,default=.10);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--input-range',default='auto',choices=['auto','raw_0_255','zero_one','minus_one_one'])
    p.add_argument('--model-kind',default='auto',choices=['auto','classifier','yolo_detect'])
    p.add_argument('--yolo-box-units',default='normalized',choices=['normalized','pixels'])
    a=p.parse_args();prepare(a.model,a.out,a.crop_margin,a.threads,a.input_range,a.model_kind,a.yolo_box_units)
