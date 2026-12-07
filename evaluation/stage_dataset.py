from pathlib import Path
import argparse
from inputs import stage_data
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print('로컬 테스트 데이터:',stage_data(a.source,a.out),flush=True)
