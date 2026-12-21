"""Small NumPy training backend for the public 2498-parameter architecture.

Explicit independent-logit BCE matches the audited Keras3 BCE metadata path.
Frozen layers still propagate derivatives. Boolean ReLU masks replace floating
activation caches; only Conv-W+B additionally retains kernel-gradient inputs.
This implements a known bias-only memory principle, not a new learning rule.
"""
import numpy as np
from scipy.special import expit,softmax


def conv(x,w,b):
    out=np.zeros((len(x),x.shape[1]-2,w.shape[2]),dtype=np.float32)
    for k in range(3):out+=x[:,k:k+out.shape[1],:]@w[k]
    out+=b
    return out


def forward(x,w,dropout=None,wb=False):
    x=np.asarray(x,dtype=np.float32).reshape(-1,10,1)
    h1=conv(x,w[0],w[1]);m1=h1>0;np.maximum(h1,0,out=h1)
    h2=conv(h1,w[2],w[3]);m2=h2>0;np.maximum(h2,0,out=h2)
    pairs=h2.reshape(-1,3,2,16)
    arg=np.argmax(pairs,axis=2).astype(np.uint8)
    pooled=np.take_along_axis(pairs,arg[:,:,None,:],axis=2)[:,:,0,:]
    if dropout is None:dropout=np.ones((len(x),1,16),np.float32)
    flat=(pooled*dropout).reshape(-1,48)
    hidden=flat@w[4]+w[5];md=hidden>0;np.maximum(hidden,0,out=hidden)
    logits=hidden@w[6]+w[7]
    cache=dict(m1=m1,m2=m2,md=md,arg=arg,dropout=dropout)
    if wb:cache.update(x=x,h1=h1)
    return logits,cache


def loss_grad(x,y,w,dropout=None,wb=False,sample_weight=None):
    logits,c=forward(x,w,dropout,wb)
    onehot=np.eye(2,dtype=np.float32)[y]
    sw=np.ones(len(y),np.float32) if sample_weight is None else np.asarray(sample_weight,np.float32)
    loss=float(np.mean((np.maximum(logits,0)-logits*onehot+np.log1p(np.exp(-np.abs(logits)))).mean(1)*sw))
    d=(expit(logits)-onehot)*(sw[:,None]/np.float32(len(y)*2))
    d=d@w[6].T;d*=c['md']
    d=(d@w[4].T).reshape(-1,3,16);d*=c['dropout']
    d2=np.zeros((len(y),3,2,16),np.float32)
    np.put_along_axis(d2,c['arg'][:,:,None,:],d[:,:,None,:],axis=2)
    d2=d2.reshape(-1,6,16);d2*=c['m2']
    gb2=d2.sum(axis=(0,1))
    gw2=np.empty_like(w[2]) if wb else None
    d1=np.zeros((len(y),8,32),np.float32)
    for k in range(3):
        if wb:gw2[k]=np.einsum('bli,blo->io',c['h1'][:,k:k+6,:],d2,optimize=False)
        d1[:,k:k+6,:]+=d2@w[2][k].T
    d1*=c['m1'];gb1=d1.sum(axis=(0,1))
    if wb:
        gw1=np.stack([np.einsum('bli,blo->io',c['x'][:,k:k+8,:],d1,optimize=False) for k in range(3)])
        gradients={0:gw1,1:gb1,2:gw2,3:gb2}
    else:gradients={1:gb1,3:gb2}
    return loss,gradients


class MaskedAdam:
    def __init__(self,weights,wb=False,lr=.001):
        self.weights=[np.array(v,dtype=np.float32,copy=True) for v in weights]
        self.wb=wb;self.lr=np.float32(lr);self.t=0
        indices=(0,1,2,3) if wb else (1,3)
        self.m={i:np.zeros_like(self.weights[i]) for i in indices}
        self.v={i:np.zeros_like(self.weights[i]) for i in indices}

    def step(self,x,y,dropout=None,sample_weight=None,microbatch=None):
        if microbatch is None or microbatch>=len(y):
            loss,grads=loss_grad(x,y,self.weights,dropout,self.wb,sample_weight)
        else:
            if microbatch<1:raise ValueError('Positive microbatch required')
            grads={i:np.zeros_like(v) for i,v in self.m.items()};loss=0.
            for start in range(0,len(y),microbatch):
                end=min(len(y),start+microbatch);part=slice(start,end)
                value,gradient=loss_grad(x[part],y[part],self.weights,
                    None if dropout is None else dropout[part],self.wb,
                    None if sample_weight is None else sample_weight[part])
                factor=np.float32((end-start)/len(y));loss+=value*float(factor)
                for i,g in gradient.items():grads[i]+=factor*g
        self.t+=1
        a=self.lr*np.sqrt(np.float32(1)-np.float32(.999)**np.float32(self.t))/(np.float32(1)-np.float32(.9)**np.float32(self.t))
        for i,g in grads.items():
            self.m[i]+=(g-self.m[i])*np.float32(.1)
            self.v[i]+=(g*g-self.v[i])*np.float32(.001)
            self.weights[i]-=a*self.m[i]/(np.sqrt(self.v[i])+np.float32(1e-7))
        return loss

    def predict(self,x):
        return softmax(forward(x,self.weights)[0],axis=1)
