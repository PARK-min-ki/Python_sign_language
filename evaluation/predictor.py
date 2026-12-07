from pathlib import Path
import numpy as np
from ksl.common import read_json
from ksl.lite import LiteClassifier

class RGBPredictor:
    def __init__(self, model):
        self.path=Path(model)
        if self.path.is_dir(): self.path=self.path/'model.tflite'
        self.meta=read_json(self.path.parent/'metadata.json')
        if self.meta.get('mode')!='rgb':
            raise ValueError('이 시험기는 RGB 분류 모델용입니다. fusion 모델은 관절 입력을 별도로 평가해야 합니다.')
        self.names=self.meta['names']
        if len(self.names)<2 or len(set(self.names))!=len(self.names):
            raise ValueError('metadata.json 클래스 이름이 잘못되었습니다.')
        if self.path.suffix=='.tflite':
            self.model=LiteClassifier(self.path.parent,filename=self.path.name,threads=int(self.meta.get('num_threads',2)))
            self.lite=True
        elif self.path.suffix=='.keras':
            import tensorflow as tf
            for gpu in tf.config.list_physical_devices('GPU'):
                tf.config.experimental.set_memory_growth(gpu,True)
            self.model=tf.keras.models.load_model(self.path,compile=False)
            if self.model.output_shape[-1]!=len(self.names):
                raise ValueError('모델 출력 크기와 metadata.json 클래스 수가 다릅니다.')
            self.lite=False
        else:
            raise ValueError('MODEL_PATH는 .keras 또는 .tflite 파일/모델 폴더를 지정하세요.')

    def predict(self, rgb):
        scores=(self.model.predict(rgb) if self.lite else
                self.model({'image':np.asarray(rgb,np.float32)[None]},training=False).numpy()[0])
        scores=np.asarray(scores,dtype=float)
        if scores.shape!=(len(self.names),) or not np.isfinite(scores).all():
            raise ValueError('모델의 출력 점수 크기/값이 잘못되었습니다.')
        return scores
