"""Both classifiers are implemented in NumPy, without sklearn's SVM/NN optimizers."""
import numpy as np
from sklearn.metrics import f1_score
from time import perf_counter

SEED=42
def weights_for(y):
    y=np.asarray(y,dtype=int)
    counts=np.bincount(y,minlength=2)
    return len(y)/(2*np.maximum(counts[y],1))

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))

class ScratchSVM:
    """minimize λ/2 ||w||² + mean_i a_i max(0, 1-y_i(w·x_i+b))."""
    def __init__(self,lr=.01,epochs=40,lam=.01,batch=64,seed=SEED):
        self.lr,self.epochs,self.lam,self.batch,self.seed=lr,epochs,lam,batch,seed
    def decision_function(self,X): return X@self.w+self.b
    def predict(self,X): return (self.decision_function(X)>=0).astype(int)
    def loss(self,X,y,weights=None):
        weights=weights_for(y) if weights is None else weights
        margins=(2*y-1)*self.decision_function(X)
        return float(self.lam/2*(self.w@self.w)+np.mean(weights*np.maximum(0,1-margins)))
    def fit(self,X,y,Xv=None,yv=None):
        X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=int)
        rng=np.random.default_rng(self.seed); self.w=np.zeros(X.shape[1]); self.b=0.
        a=weights_for(y); signed=2*y-1; self.history=[]
        start=perf_counter()
        for ep in range(self.epochs):
            idx=rng.permutation(len(y))
            for ix in np.array_split(idx,np.ceil(len(y)/self.batch).astype(int)):
                xb=X[ix]; sy=signed[ix]
                active=sy*(xb@self.w+self.b)<1
                v=a[ix]*sy*active
                dw=self.lam*self.w-(xb.T@v)/len(ix)
                db=-v.mean()
                self.w-=self.lr*dw; self.b-=self.lr*db
                if not np.isfinite(self.w).all(): break
            row={'epoch':ep+1,'train_loss':self.loss(X,y,a),'train_f1':f1_score(y,self.predict(X),average='macro',zero_division=0)}
            if Xv is not None:
                row.update(val_loss=self.loss(Xv,yv),val_f1=f1_score(yv,self.predict(Xv),average='macro',zero_division=0))
            self.history.append(row)
        self.seconds=perf_counter()-start; return self

class ScratchNN:
    """Two-layer ReLU classifier, weighted binary cross-entropy, Adam updates."""
    def __init__(self,hidden=48,lr=.003,epochs=40,lam=.001,batch=64,seed=SEED):
        self.hidden,self.lr,self.epochs,self.lam,self.batch,self.seed=hidden,lr,epochs,lam,batch,seed
    def forward(self,X):
        z=X@self.W1+self.b1; h=np.maximum(z,0); logits=h@self.W2+self.b2
        return z,h,logits[:,0]
    def decision_function(self,X): return self.forward(X)[2]
    def predict_proba(self,X):
        p=sigmoid(self.decision_function(X)); return np.column_stack([1-p,p])
    def predict(self,X): return (self.decision_function(X)>=0).astype(int)
    def loss(self,X,y,a=None):
        a=weights_for(y) if a is None else a; z=self.decision_function(X)
        return float(np.mean(a*(np.logaddexp(0,z)-y*z))+self.lam/2*(np.sum(self.W1**2)+np.sum(self.W2**2)))
    def fit(self,X,y,Xv=None,yv=None):
        X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=int)
        rng=np.random.default_rng(self.seed); d=X.shape[1]
        self.W1=rng.normal(0,np.sqrt(2/d),(d,self.hidden)); self.b1=np.zeros(self.hidden)
        self.W2=rng.normal(0,np.sqrt(1/self.hidden),(self.hidden,1)); self.b2=np.zeros(1)
        params=[self.W1,self.b1,self.W2,self.b2]; m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
        step=0; a=weights_for(y); self.history=[]; start=perf_counter()
        for ep in range(self.epochs):
            ids=rng.permutation(len(y))
            for idx in np.array_split(ids,np.ceil(len(y)/self.batch).astype(int)):
                xb=X[idx]; z,h,logits=self.forward(xb)
                dz2=(a[idx]*(sigmoid(logits)-y[idx])/len(idx))[:,None]
                dw2=h.T@dz2+self.lam*self.W2; db2=dz2.sum(axis=0)
                dz1=(dz2@self.W2.T)*(z>0)
                dw1=xb.T@dz1+self.lam*self.W1; db1=dz1.sum(axis=0)
                step+=1
                for i,(p,g) in enumerate(zip(params,[dw1,db1,dw2,db2])):
                    m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
                    p-=self.lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
            row={'epoch':ep+1,'train_loss':self.loss(X,y,a),'train_f1':f1_score(y,self.predict(X),average='macro',zero_division=0)}
            if Xv is not None: row.update(val_loss=self.loss(Xv,yv),val_f1=f1_score(yv,self.predict(Xv),average='macro',zero_division=0))
            self.history.append(row)
        self.seconds=perf_counter()-start; return self
