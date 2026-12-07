"""Raw YOLO 4+31 TFLite output decoder; RGB letterbox, class-aware NMS, no GT in selection."""
import time
from pathlib import Path
import cv2
import numpy as np
from ksl.common import read_json
from ksl.lite import interpreter_class,LiteClassifier


def letterbox(rgb,size):
    h,w=rgb.shape[:2];r=min(size/h,size/w);nw,nh=round(w*r),round(h*r)
    left=round((size-nw)/2-.1);right=round((size-nw)/2+.1)
    top=round((size-nh)/2-.1);bottom=round((size-nh)/2+.1)
    resized=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LINEAR) if (nw,nh)!=(w,h) else rgb.copy()
    image=cv2.copyMakeBorder(resized,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
    return image,dict(ratio=r,left=left,top=top,width=w,height=h,size=size)


def box_iou(box,boxes):
    boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
    a=np.maximum(box[:2],boxes[:,:2]);b=np.minimum(box[2:],boxes[:,2:]);inter=np.maximum(b-a,0).prod(axis=1)
    area=np.maximum(np.asarray(box)[2:]-np.asarray(box)[:2],0).prod();areas=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(axis=1)
    return inter/np.maximum(area+areas-inter,1e-12)


def decode(raw,geometry,names,confidence=.25,nms_iou=.45,max_detections=100,units='normalized'):
    pred=np.asarray(raw,dtype=float)
    if pred.ndim!=3 or pred.shape[0]!=1:raise ValueError('YOLO 출력 차원 오류')
    pred=pred[0]
    if pred.shape[0]==len(names)+4:pred=pred.T
    if pred.shape[1]!=len(names)+4:raise ValueError('YOLO 출력 클래스 차원 오류')
    if not np.isfinite(pred).all():raise ValueError('YOLO 출력에 NaN/Inf가 있습니다.')
    scores=pred[:,4:]
    if scores.min() < -.01 or scores.max()>1.01:raise ValueError('YOLO 클래스 점수가 0~1 범위가 아닙니다. 출력 해석을 확인하세요.')
    ids=scores.argmax(1);conf=scores.max(1);raw_best=int(conf.argmax())
    selected=np.flatnonzero(conf>=confidence);selected=selected[np.argsort(-conf[selected],kind='stable')]
    xywh=pred[:,:4].copy()
    if units=='normalized':xywh*=geometry['size']
    elif units!='pixels':raise ValueError('지원 좌표 단위가 아닙니다.')
    boxes=np.column_stack((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2))
    valid=(xywh[:,2:]>0).all(1)
    selected=selected[valid[selected]];keep=[]
    # NMS is class-aware in model letterbox coordinates, before clipping/scaling back.
    while len(selected) and len(keep)<max_detections:
        i=int(selected[0]);keep.append(i);others=selected[1:]
        suppress=(ids[others]==ids[i])&(box_iou(boxes[i],boxes[others])>nms_iou)
        selected=others[~suppress]
    detections=[]
    for i in keep:
        box=(boxes[i]-[geometry['left'],geometry['top'],geometry['left'],geometry['top']])/geometry['ratio']
        box=np.clip(box,[0,0,0,0],[geometry['width'],geometry['height'],geometry['width'],geometry['height']])
        if box[2]<=box[0] or box[3]<=box[1]:continue
        detections.append(dict(candidate_index=i,class_id=int(ids[i]),name=names[int(ids[i])],confidence=float(conf[i]),
                               box=box.tolist(),class_scores=scores[i].tolist()))
    return detections,dict(raw_max_score=float(conf[raw_best]),raw_best_class_id=int(ids[raw_best]),
                           raw_best_name=names[int(ids[raw_best])],raw_candidate_count=len(pred),
                           candidates_above_threshold=int((conf>=confidence).sum()))


class YoloLite:
    def __init__(self,model):
        self.path=Path(model);self.meta=read_json(self.path.parent/'metadata.json');self.names=self.meta['names']
        self.size=int(self.meta['image_size'])
        self.engine=interpreter_class()(model_path=str(self.path),num_threads=self.meta.get('num_threads',2));self.engine.allocate_tensors()
        self.input=self.engine.get_input_details()[0];self.output=self.engine.get_output_details()[0]
    def predict(self,rgb,confidence=.25,nms_iou=.45,max_detections=100):
        image,geometry=letterbox(np.asarray(rgb,np.uint8),self.size);x=image.astype(np.float32)
        setting=self.meta['input_preprocessing']
        if setting=='zero_one':x/=255.
        elif setting=='minus_one_one':x=x/127.5-1.
        elif setting!='raw_0_255':raise ValueError('지원 입력 정규화가 아닙니다.')
        if self.meta['input_layout']=='NCHW':x=x.transpose(2,0,1)
        x=LiteClassifier.quantize(x[None],self.input)
        if tuple(x.shape)!=tuple(self.input['shape']):raise ValueError('YOLO 입력 차원이 맞지 않습니다.')
        self.engine.set_tensor(self.input['index'],x);start=time.perf_counter();self.engine.invoke();ms=(time.perf_counter()-start)*1000
        raw=self.engine.get_tensor(self.output['index']).astype(np.float32)
        if np.issubdtype(self.output['dtype'],np.integer):
            scale,zero=self.output['quantization']
            if scale<=0:raise ValueError('출력 양자화 scale 오류')
            raw=(raw-zero)*scale
        detections,debug=decode(raw,geometry,self.names,confidence,nms_iou,max_detections,self.meta['yolo_box_units'])
        return detections,dict(debug,inference_ms=ms),image,raw
