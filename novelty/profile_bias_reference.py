"""Fresh-process local RSS/timing; not RaspberryPi or activation-only memory."""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def worker(args):
    from bias_reference_study import (tf,np,model,reset,variables_for,read,write,digest,
        episode,source_healthy,fit_calibration,calibrated,fit_updates,metrics)
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    parent=ROOT/'runs/strong_baseline_novelty_v1';case='ims_strong';seed=711
    data=dict(np.load(ROOT/'data/processed/cwru_ims_paper_v2.npz',allow_pickle=False))
    x,y=data['target_x'],data['target_y']
    split,groups,cal,pick=episode(parent,case,seed,args.budget,data)
    source_z,_=source_healthy(data,case,split)
    kind='aligned' if args.worker=='aligned_bias' else 'healthy' if args.worker.startswith('healthy') else 'target'
    transform=fit_calibration(kind,x[pick],x[cal],source_z)
    train=np.concatenate((pick,cal)) if kind!='target' else pick
    z=calibrated(x[train],transform)
    reset(seed+100);net=model();net.load_weights(parent/case/f'seed_{seed}'/'source.weights.h5')
    strategy='conv_wb' if args.worker.endswith('_wb') else 'conv_bias'
    variables=variables_for(net,strategy)
    lr=.003 if args.worker.endswith('_wb') else .001
    updates=600*int(np.ceil(2*args.budget/128))
    factor=1 if sys.platform=='darwin' else 1024
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*factor
    start=time.perf_counter()
    history,seen,state=fit_updates(net,variables,z,y[train],updates,seed+200,lr)
    seconds=time.perf_counter()-start
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*factor
    test=net(calibrated(x[groups['test']],transform),training=False).numpy()
    payload=dict(method=args.worker,per_class=args.budget,repeat=args.repeat,seed=seed,
        optimizer_updates=updates,examples_seen=seen,learning_rate=lr,fit_seconds=seconds,
        updated_parameters=sum(int(np.prod(v.shape)) for v in variables),state=state,
        process_peak_rss_bytes=int(after),pre_fit_process_highwater_bytes=int(before),
        new_highwater_bytes=int(max(0,after-before)),calibration_float32_bytes=80,
        test=metrics(test.argmax(1),y[groups['test']]),
        scope='Fresh process lifetime RSS peak through training; includes Python/TensorFlow/runtime/model/data/graph; highwater difference is not isolated activation RAM',
        platform=sys.platform)
    write(args.out,payload)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/bias_reference_v1/memory_profile')
    p.add_argument('--worker',choices=('target_wb','target_bias','healthy_wb','healthy_bias','aligned_bias'))
    p.add_argument('--budget',type=int,default=150);p.add_argument('--repeat',type=int,default=0)
    args=p.parse_args()
    if args.worker:
        worker(args);return
    if args.out.exists():p.error('Fresh profile directory required')
    args.out.mkdir(parents=True)
    rows=[]
    for budget in (10,150):
        for repeat in range(3):
            for kind in ('target_wb','target_bias','healthy_wb','healthy_bias','aligned_bias'):
                path=args.out/f'{kind}_n{budget}_repeat{repeat}.json'
                log=args.out/f'{kind}_n{budget}_repeat{repeat}.log'
                with log.open('w') as stream:
                    subprocess.run([sys.executable,str(Path(__file__)),'--worker',kind,
                        '--budget',str(budget),'--repeat',str(repeat),'--out',str(path)],
                        stdout=stream,stderr=subprocess.STDOUT,check=True)
                rows.append(json.loads(path.read_text()))
                print('PROFILED',budget,repeat,kind,flush=True)
    result=dict(date='2026-10-22',measurements=len(rows),rows=rows,
        interpretation='Local fresh-process RSS, includes framework overhead. Three repeat timings on seed711, not accuracy repeats. Not edge-device training RAM or exact paper reimplementation.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
