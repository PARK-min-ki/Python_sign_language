import importlib
from pathlib import Path
import numpy as np
from ksl.common import FEATURE_DIM, read_json


def interpreter_class():
    errors=[]
    for module in ('ai_edge_litert.interpreter','tflite_runtime.interpreter','tensorflow.lite'):
        try:
            if module=='tensorflow.lite':
                import tensorflow as tf
                return tf.lite.Interpreter
            return importlib.import_module(module).Interpreter
        except (ImportError,AttributeError,OSError) as e:
            errors.append(f'{module}: {e}')
    raise RuntimeError('TFLite 실행기를 설치하세요. '+ '; '.join(errors))


class LiteClassifier:
    def __init__(self, directory, threads=4, filename='model.tflite'):
        directory=Path(directory)
        self.meta=read_json(directory/'metadata.json')
        self.names=self.meta['names']
        model_path=directory/filename
        if not model_path.is_file():
            raise FileNotFoundError(f'{model_path}: train_tf.py로 학습한 모델을 복사하세요.')
        self.engine=interpreter_class()(model_path=str(model_path),num_threads=threads)
        self.engine.allocate_tensors()
        self.inputs=self.engine.get_input_details(); self.outputs=self.engine.get_output_details()
        if len(self.outputs)!=1 or self.outputs[0]['shape'][-1]!=len(self.names):
            raise ValueError('모델 출력과 metadata 클래스 개수가 다릅니다.')
        expected_inputs=2 if self.meta['mode']=='fusion' else 1
        if len(self.inputs)!=expected_inputs:
            raise ValueError('모델 입력과 metadata mode가 다릅니다.')

    @staticmethod
    def quantize(x, details):
        dtype=details['dtype']
        if np.issubdtype(dtype,np.integer):
            scale,zero=details['quantization']
            if scale<=0: raise ValueError('잘못된 양자화 scale')
            lim=np.iinfo(dtype)
            return np.clip(np.round(x/scale+zero),lim.min,lim.max).astype(dtype)
        return x.astype(dtype)

    def predict(self, rgb, features=None):
        for detail in self.inputs:
            if len(detail['shape'])==4:
                x=np.asarray(rgb,np.float32)[None]
                preprocessing=self.meta.get('input_preprocessing','raw_0_255')
                if preprocessing=='zero_one':x=x/255.
                elif preprocessing=='minus_one_one':x=x/127.5-1.
                elif preprocessing!='raw_0_255':raise ValueError('지원하지 않는 입력 전처리')
                if self.meta.get('input_layout','NHWC')=='NCHW':x=x.transpose(0,3,1,2)
            elif tuple(detail['shape'])==(1,FEATURE_DIM):
                x=np.zeros((1,FEATURE_DIM),np.float32) if features is None else np.asarray(features,np.float32)[None]
            else:
                raise ValueError(f"Unknown model input shape: {detail['shape']}")
            if tuple(x.shape)!=tuple(detail['shape']):
                raise ValueError(f"Input shape mismatch: {x.shape} vs {detail['shape']}")
            self.engine.set_tensor(detail['index'],self.quantize(x,detail))
        self.engine.invoke()
        out=self.outputs[0]; values=self.engine.get_tensor(out['index'])[0].astype(np.float32)
        if np.issubdtype(out['dtype'],np.integer):
            scale,zero=out['quantization']; values=(values-zero)*scale
        return values
