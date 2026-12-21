"""Separate diagnostic: source optimizer update count, not paper epoch replication.

Paper source train: 800+800 samples, batch128 -> ceil(1600/128)*100=1300
updates. Available source train:6+6 ->100 updates in100 epochs. Extending
to1300 epochs matches update count only; it cannot recover missing observations.
Also logs no-fine-tuning with source versus target-TRAIN normalization.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bearing_tl.experiment import make_splits,seed_all,tensor_pair,metrics
from bearing_tl.model import PaperCNN,configure_updates
from reproduce import preprocessing,adaptation_epochs,STRATEGIES,sha256,scaler_record
from framework_audit import SEEDS,fit,write
from keras_compatibility import KerasAdam,training_loss


def train_checkpoints(net, pair, val, loss_mode):
    x,y=pair
    optimizer=KerasAdam(net.parameters())
    snapshots={}
    history=[]
    for epoch in range(1,1301):
        net.train()
        total=0.
        for batch in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=training_loss(net(x[batch]),y[batch],loss_mode)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite source loss')
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        net.eval()
        with torch.no_grad():
            vl=float(training_loss(net(val[0]),val[1],loss_mode))
        history.append(dict(epoch=epoch,train_loss=total/len(x),val_loss=vl))
        if epoch in (100,1300):
            snapshots[epoch]=dict(state=copy.deepcopy(net.state_dict()),history=history.copy())
    return snapshots


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/processed/cwru_ims_paper_v2.npz')
    p.add_argument('--out',type=Path,default=ROOT/'runs/source_budget_audit_v1')
    args=p.parse_args()
    if args.out.exists():
        p.error('Choose a new output path')
    args.out.mkdir(parents=True)
    data=dict(np.load(args.data,allow_pickle=False))
    write(args.out/'config.json',dict(data_path=str(args.data),data_sha256=sha256(args.data),
          code_sha256=sha256(__file__),seeds=SEEDS,losses=['ce','keras-bce'],optimizer='KerasAdam',
          source_epochs=[100,1300],source_updates=[100,1300],paper_source_updates=1300,
          source_train_counts=[6,6],source_policy='H=1797rpm, balanced',
          target_epochs='W+B100,bias300',normalization='Separate train-only StandardScalers',
          selection='None; every predefined condition reported',
          caveat='1300 source epochs deviates from paper100; equal updates does not replace missing source diversity'))
    rows=[]
    for seed in SEEDS:
        for loss_mode in ('ce','keras-bce'):
            seed_all(seed)
            sx,sy,tx,ty=(data[k] for k in ('source_x','source_y','target_x','target_y'))
            st,sv,se=make_splits(sy,seed,cap=1600)
            tt,tv,te=make_splits(ty,seed+1000,cap=300)
            scs,sct=preprocessing('domain-train',sx[st],tx[tt])
            net=PaperCNN()
            checkpoints=train_checkpoints(net,tensor_pair(scs.transform(sx[st]),sy[st]),
                                          tensor_pair(scs.transform(sx[sv]),sy[sv]),loss_mode)
            for epochs,snapshot in checkpoints.items():
                trial=args.out/f'{loss_mode}__source{epochs}'/f'seed_{seed}'
                trial.mkdir(parents=True)
                torch.save(snapshot['state'],trial/'source.pt')
                split={domain+'_'+name+'_ids':data[domain+'_ids'][indices].tolist()
                       for domain,groups in [('source',(st,sv,se)),('target',(tt,tv,te))]
                       for name,indices in zip(('train','val','test'),groups)}
                split.update(source_scaler=scaler_record(scs),target_scaler=scaler_record(sct),source_history=snapshot['history'])
                write(trial/'splits.json',split)
                for strategy in (*STRATEGIES,'normalization_only'):
                    seed_all(seed+100)
                    model=configure_updates(PaperCNN(),'none' if strategy=='normalization_only' else strategy)
                    model.load_state_dict(snapshot['state'])
                    torch.manual_seed(seed+200)
                    target_epochs=0 if strategy=='normalization_only' else adaptation_epochs(strategy)
                    scaler=scs if strategy=='none' else sct
                    pair=tensor_pair(scaler.transform(tx[tt]),ty[tt])
                    val=tensor_pair(scaler.transform(tx[tv]),ty[tv])
                    hist=fit(model,pair,val,target_epochs,loss_mode,'keras') if target_epochs else []
                    test,probabilities=metrics(model,*tensor_pair(scaler.transform(tx[te]),ty[te]))
                    validation,_=metrics(model,*val)
                    row=dict(seed=seed,loss=loss_mode,source_epochs=epochs,strategy=strategy,epochs=target_epochs,
                             test=test,validation=validation,test_labels=ty[te].tolist(),test_probabilities=probabilities.tolist(),history=hist)
                    write(trial/f'{strategy}.json',row)
                    torch.save(model.state_dict(),trial/f'{strategy}.pt')
                    rows.append(row)
                print(f'{loss_mode} source{epochs} seed={seed}: '+', '.join(
                    f"{r['strategy']}={100*r['test']['accuracy']:.2f}" for r in rows
                    if r['seed']==seed and r['loss']==loss_mode and r['source_epochs']==epochs),flush=True)
            write(args.out/'rows.json',rows)
    summary=[]
    for loss,epochs,strategy in dict.fromkeys((r['loss'],r['source_epochs'],r['strategy']) for r in rows):
        values=np.array([r['test']['accuracy']*100 for r in rows if (r['loss'],r['source_epochs'],r['strategy'])==(loss,epochs,strategy)])
        summary.append(dict(loss=loss,source_epochs=epochs,strategy=strategy,runs=len(values),
                            accuracy_mean=float(values.mean()),accuracy_sd=float(values.std(ddof=1))))
    write(args.out/'summary.json',summary)


if __name__=='__main__':
    main()
