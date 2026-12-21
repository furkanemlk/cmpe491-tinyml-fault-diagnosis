"""Verify every source-budget checkpoint and the repeated100-epoch control."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bearing_tl.model import PaperCNN,configure_updates
from reproduce import sha256,adaptation_epochs
from framework_audit import SEEDS,STRATEGIES,write


def verify(run,control):
    config=json.loads((run/'config.json').read_text())
    assert sha256(config['data_path'])==config['data_sha256']
    assert sha256(ROOT/'baseline/source_budget_audit.py')==config['code_sha256']
    data=dict(np.load(config['data_path'],allow_pickle=False))
    maps={d:{v:i for i,v in enumerate(data[d+'_ids'])} for d in ('source','target')}
    verified=0
    repeated=0
    for seed in SEEDS:
        for loss in ('ce','keras-bce'):
            reference=control/f'{loss}__keras'/f'seed_{seed}'
            for epochs in (100,1300):
                trial=run/f'{loss}__source{epochs}'/f'seed_{seed}'
                split=json.loads((trial/'splits.json').read_text())
                assert len(split['source_history'])==epochs
                for domain in ('source','target'):
                    groups=[split[domain+'_'+n+'_ids'] for n in ('train','val','test')]
                    flat=sum(groups,[])
                    assert len(flat)==len(set(flat))
                    train=[maps[domain][v] for v in groups[0]]
                    scaler=StandardScaler().fit(data[domain+'_x'][train])
                    assert split[domain+'_scaler']['n_fit']==len(train)
                    np.testing.assert_allclose(scaler.mean_,split[domain+'_scaler']['mean'],rtol=0,atol=0)
                    np.testing.assert_allclose(scaler.scale_,split[domain+'_scaler']['scale'],rtol=0,atol=0)
                state=torch.load(trial/'source.pt',weights_only=True)
                if epochs==100:
                    previous=torch.load(reference/'source.pt',weights_only=True)
                    assert all(torch.equal(v,previous[n]) for n,v in state.items())
                test=[maps['target'][v] for v in split['target_test_ids']]
                y=data['target_y'][test]
                for strategy in (*STRATEGIES,'normalization_only'):
                    row=json.loads((trial/f'{strategy}.json').read_text())
                    model=configure_updates(PaperCNN(),'none' if strategy=='normalization_only' else strategy)
                    model.load_state_dict(torch.load(trial/f'{strategy}.pt',weights_only=True))
                    model.eval()
                    scaler=split['source_scaler' if strategy=='none' else 'target_scaler']
                    x=(data['target_x'][test]-np.array(scaler['mean']))/np.array(scaler['scale'])
                    with torch.no_grad():
                        probabilities=model(torch.tensor(x,dtype=torch.float32)).softmax(1).numpy()
                    np.testing.assert_allclose(probabilities,row['test_probabilities'],atol=1e-6,rtol=0)
                    assert row['test_labels']==y.tolist()
                    assert np.isclose(np.mean(probabilities.argmax(1)==y),row['test']['accuracy'])
                    expected=0 if strategy=='normalization_only' else adaptation_epochs(strategy)
                    assert len(row['history'])==row['epochs']==expected
                    for name,parameter in model.named_parameters():
                        if not parameter.requires_grad:
                            assert torch.equal(parameter,state[name])
                    if epochs==100 and strategy!='normalization_only':
                        prior=torch.load(reference/f'{strategy}.pt',weights_only=True)
                        assert all(torch.equal(v,prior[n]) for n,v in model.state_dict().items())
                        repeated+=1
                    verified+=1
    result=dict(verified_models=verified,bitwise_repeated_control_models=repeated,
                checks=['Data/script hashes','Disjoint splits','Train-only scalers','Frozen weights',
                        'Saved predictions reproduced','100 epoch controls match previous run bitwise'],
                exact_paper_replication=False)
    write(run/'verification.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/source_budget_audit_v1')
    p.add_argument('--control',type=Path,default=ROOT/'runs/framework_audit_v1')
    args=p.parse_args()
    print(json.dumps(verify(args.run,args.control),indent=2))
