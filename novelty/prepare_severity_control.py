"""True-label controls: held-out load AND engineered fault diameter.

Source: DE, loads0/1, healthy and OR014/021. Target: loads2/3, healthy
and OR007, measured with DE or FE. Same rig; NOT independent machines.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from scipy.io import loadmat
from bearing_tl.features import extract_features,nonoverlap_windows,FEATURE_NAMES
from study_components import block_partition


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'data/processed/anrs_controls_v1')
    args=p.parse_args()
    if args.out.exists():
        p.error('Fresh output required')
    args.out.mkdir(parents=True)
    manifest=ROOT/'data/raw/cwru/manifest.json'
    entries=json.loads(manifest.read_text())
    source=[]
    targets={'de':[],'fe':[]}
    for e in entries:
        label,load=e['label'],int(e['original_label'].rsplit('_',1)[1])
        small=e['original_label'].startswith('OR007')
        in_source=load in (0,1) and (label==0 or not small)
        in_target=load in (2,3) and (label==0 or small)
        if not (in_source or in_target):
            continue
        path=ROOT/'data/raw/cwru'/e['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==e['sha256']
        mat=loadmat(path)
        for sensor in ('DE','FE'):
            if sensor=='FE' and not in_target:
                continue
            key='X'+path.stem.zfill(3)+'_'+sensor+'_time'
            signals=nonoverlap_windows(mat[key],2000)
            x=extract_features(signals)
            rows=[dict(x=f,y=label,id=f'CWRU/{path.name}/{key}/{i*2000}:{(i+1)*2000}',record=path.name,load=load)
                  for i,f in enumerate(x)]
            if in_source and sensor=='DE':
                source.extend(rows)
            if in_target:
                targets[sensor.lower()].extend(rows)
    for sensor,target in targets.items():
        partition=block_partition(source+target,window=2000,gap=2,calibration_fraction=.1)
        payload={'feature_names':np.asarray(FEATURE_NAMES)}
        for domain in ('source','target'):
            rows=[r for r in partition if r['domain']==domain]
            for name,key in [('x','x'),('y','y'),('ids','id'),('records','record'),('phase','phase')]:
                payload[domain+'_'+name]=np.asarray([r[key] for r in rows])
        srecords=set(payload['source_records'])
        trecords=set(payload['target_records'])
        assert not srecords&trecords
        path=args.out/f'severity_{sensor}.npz'
        np.savez_compressed(path,**payload)
        description=dict(window=2000,target_sensor=sensor.upper(),labels='Official healthy/engineered OR condition; NOT MAD-derived',
                         source='DE, loads0/1, normal and OR014/021',target=f'{sensor.upper()},loads2/3,normal and OR007',
                         limitations=['Same CWRU rig','Engineered smaller fault is not a prospective early-fault label','2000 not paper20000 points'],
                         raw_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                         code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         counts={d:{phase:np.bincount(payload[d+'_y'][payload[d+'_phase']==phase],minlength=2).tolist()
                                    for phase in ('calibration','train','val','test')} for d in ('source','target')})
        path.with_suffix('.json').write_text(json.dumps(description,indent=2))
        print(json.dumps(dict(path=str(path),counts=description['counts']),indent=2))


if __name__=='__main__':
    main()
