"""YOLO11 ONNX CPU inference without PyTorch/Ultralytics on the Raspberry Pi."""
import ast
from pathlib import Path
import numpy as np


class OnnxDetector:
    def __init__(self,path,threads=4,imgsz=320):
        import onnxruntime as ort
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        inputs=self.session.get_inputs()
        if len(inputs)!=1 or inputs[0].type!='tensor(float)':
            raise ValueError('FP32 YOLO11 ONNX 모델이 필요합니다.')
        self.input_name=inputs[0].name
        shape=inputs[0].shape
        if len(shape)!=4 or shape[:2]!=[1,3] or not all(isinstance(x,int) for x in shape[2:]):
            raise ValueError('고정 입력 크기 [1,3,H,W] ONNX 모델이 필요합니다.')
        self.height,self.width=shape[2:]
        meta=self.session.get_modelmeta().custom_metadata_map
        if meta.get('task')!='detect' or 'names' not in meta:
            raise ValueError('YOLO 검출 메타데이터가 없습니다. train_yolo.py로 변환하세요.')
        names=ast.literal_eval(meta['names'])
        self.names={int(k):str(v) for k,v in names.items()} if isinstance(names,dict) else dict(enumerate(names))
        if set(self.names)!=set(range(len(self.names))):
            raise ValueError('연속된 검출 클래스 ID가 필요합니다.')

    @staticmethod
    def preprocess(frame,width,height):
        import cv2
        h,w=frame.shape[:2]
        ratio=min(width/w,height/h)
        nw,nh=round(w*ratio),round(h*ratio)
        dw,dh=(width-nw)/2,(height-nh)/2
        left,top=round(dw-.1),round(dh-.1)
        right,bottom=round(dw+.1),round(dh+.1)
        resized=cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_LINEAR)
        padded=cv2.copyMakeBorder(resized,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
        x=padded[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255.
        return np.ascontiguousarray(x),ratio,left,top

    @staticmethod
    def nms(boxes,scores,classes,threshold=.5,max_det=3):
        order=np.argsort(scores)[::-1][:3000]
        keep=[]
        while len(order) and len(keep)<max_det:
            index=int(order[0]);keep.append(index);rest=order[1:]
            if not len(rest): break
            left=np.maximum(boxes[index,:2],boxes[rest,:2])
            right=np.minimum(boxes[index,2:],boxes[rest,2:])
            intersection=np.prod(np.maximum(right-left,0),axis=1)
            area0=np.prod(np.maximum(boxes[index,2:]-boxes[index,:2],0))
            area=np.prod(np.maximum(boxes[rest,2:]-boxes[rest,:2],0),axis=1)
            overlap=intersection/np.maximum(area0+area-intersection,1e-6)
            order=rest[(overlap<=threshold)|(classes[rest]!=classes[index])]
        return keep

    def detect(self,frame,confidence=.35):
        x,ratio,left,top=self.preprocess(frame,self.width,self.height)
        output=self.session.run(None,{self.input_name:x})[0]
        expected=4+len(self.names)
        if output.ndim!=3 or output.shape[0]!=1 or output.shape[1]!=expected:
            raise ValueError(f'YOLO11 raw detection output [1,{expected},N] 필요: {output.shape}')
        data=output[0].T
        classes=np.argmax(data[:,4:],axis=1);scores=data[np.arange(len(data)),classes+4]
        valid=(scores>=confidence)&np.isfinite(data).all(axis=1)
        data,classes,scores=data[valid],classes[valid],scores[valid]
        if not len(data):return []
        boxes=np.concatenate([data[:,:2]-data[:,2:4]/2,data[:,:2]+data[:,2:4]/2],axis=1)
        keep=self.nms(boxes,scores,classes)
        result=[];h,w=frame.shape[:2]
        for index in keep:
            box=boxes[index].copy()
            box[[0,2]]=(box[[0,2]]-left)/ratio
            box[[1,3]]=(box[[1,3]]-top)/ratio
            box[[0,2]]=np.clip(box[[0,2]],0,w);box[[1,3]]=np.clip(box[[1,3]],0,h)
            if box[2]>box[0] and box[3]>box[1]:
                result.append({'box':box.tolist(),'class_id':int(classes[index]),'confidence':float(scores[index])})
        return result


class TorchDetector:
    def __init__(self,path,threads=4,imgsz=320):
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(threads)
        self.model=YOLO(str(path),task='detect');self.names=self.model.names;self.imgsz=imgsz

    def detect(self,frame,confidence=.35):
        result=self.model.predict(frame,imgsz=self.imgsz,conf=confidence,iou=.5,max_det=3,verbose=False,device='cpu')[0]
        return [{'box':b.xyxy[0].cpu().numpy().tolist(),'class_id':int(b.cls[0]),'confidence':float(b.conf[0])} for b in result.boxes]


def make_detector(path,threads=4,imgsz=320):
    suffix=Path(path).suffix.lower()
    if suffix=='.onnx':return OnnxDetector(path,threads,imgsz)
    if suffix=='.pt':return TorchDetector(path,threads,imgsz)
    raise ValueError('검증된 배포 형식은 .onnx 또는 .pt입니다.')
