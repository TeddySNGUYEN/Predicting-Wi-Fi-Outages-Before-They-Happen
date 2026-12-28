"""Small CPU GRU on identical causal 10-bin history, no future measurements."""
import numpy as np
from config import *
from data import scaled
from models import sample
def zseq(x,sc):
    o,c,_=scaled(x,sc);return np.c_[np.nan_to_num(o,nan=0.),np.isnan(o[:,[3,1,6]]),c].astype("float32")
def windows(z):
    return np.lib.stride_tricks.sliding_window_view(z,WINDOW,axis=0).transpose(0,2,1)
def gru_class(torch):
    class GRU(torch.nn.Module):
        def __init__(self,d):
            super().__init__();self.r=torch.nn.GRU(d,16,batch_first=True);self.fc=torch.nn.Linear(16,1)
        def forward(self,x):return self.fc(self.r(x)[0][:,-1]).squeeze(-1)
    return GRU
def fit_gru(xs,sc):
    try:import torch
    except ImportError:
        if SMOKE:return None
        raise RuntimeError("Install CPU PyTorch before formal baseline fitting")
    torch.manual_seed(SEED);torch.set_num_threads(1)
    ix,y=sample(xs); boundaries=np.r_[0,np.cumsum([len(x.raw) for x in xs])]
    a=[];b=[]
    for i,x in enumerate(xs):
        j=ix[(ix>=boundaries[i])&(ix<boundaries[i+1])]-boundaries[i]
        a.append(windows(zseq(x,sc))[j-WINDOW+1]);b.append(x.target[j])
    X=torch.from_numpy(np.concatenate(a).copy()); Y=torch.from_numpy(np.concatenate(b).astype("float32"))
    m=gru_class(torch)(X.shape[-1]);opt=torch.optim.Adam(m.parameters(),lr=.001)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((Y==0).sum()/(Y==1).sum())))
    for ep in range(1 if SMOKE else 8):
        for j in torch.randperm(len(Y)).split(512):
            opt.zero_grad();loss=criterion(m(X[j]),Y[j]);loss.backward();opt.step()
    return dict(d=X.shape[-1],state={k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
def gru_scores(xs,sc,params):
    if params is None:return {}
    import torch
    torch.set_num_threads(1);m=gru_class(torch)(params["d"]);m.load_state_dict({k:torch.from_numpy(v) for k,v in params["state"].items()});m.eval()
    result=[]
    with torch.no_grad():
        for x in xs:
            z=windows(zseq(x,sc));j=np.flatnonzero(x.elig);s=np.full(len(x.raw),np.nan)
            for k in np.array_split(j,max(1,(len(j)+2047)//2048)):
                s[k]=torch.sigmoid(m(torch.from_numpy(z[k-WINDOW+1].copy()))).numpy()
            result.append(s)
    return {"GRU":result}
