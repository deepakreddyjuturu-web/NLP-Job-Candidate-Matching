"""Ranking evaluation and JD/CV pair-feature assembly."""
import numpy as np
from sklearn.metrics import average_precision_score, ndcg_score
from nlp import skill_features

def metrics(rel, scores, k=10):
    order=np.argsort(-np.asarray(scores),kind='stable')
    r=np.asarray(rel,dtype=int)[order]; total=r.sum()
    hits=r[:k].sum()
    precision_at=np.cumsum(r)/np.arange(1,len(r)+1)
    first=np.flatnonzero(r)
    dcg=np.sum(r[:10]/np.log2(np.arange(2,min(10,len(r))+2)))
    ideal=np.sum(np.ones(min(10,total))/np.log2(np.arange(2,min(10,total)+2)))
    return {'P@5':float(r[:5].sum()/min(5,len(r))), 'R@5':float(r[:5].sum()/max(1,total)),
            'P@10':float(hits/min(k,len(r))), 'R@10':float(hits/max(1,total)),
            'MAP':float((precision_at*r).sum()/max(1,total)),
            'NDCG@10':float(dcg/ideal) if ideal else 0.,'MRR':float(1/(first[0]+1)) if len(first) else 0.}

def evaluate(labels,scores,ids):
    rows=[metrics(labels[:,j][ids],scores[:,j][ids]) for j in range(labels.shape[1])]
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}

def skills_matrices(cv_skills,jd_skills):
    return np.asarray([[skill_features(c,j) for j in jd_skills] for c in cv_skills],dtype=np.float32)

def feature_matrix(cv_vec,jd_vec,tf_scores,w_scores,skill,cv_lengths,jd_lengths,cv_cov,jd_cov,cids=None):
    if cids is None: cids=np.arange(len(cv_vec))
    cj=len(jd_vec)
    cv=np.repeat(cv_vec[cids],cj,axis=0); jd=np.tile(jd_vec,(len(cids),1))
    numeric=np.column_stack([
        tf_scores[cids].ravel(),w_scores[cids].ravel(),skill[cids].reshape(-1,3),
        np.log1p(np.repeat(cv_lengths[cids],cj))/10,
        np.log1p(np.tile(jd_lengths,len(cids)))/10,
        np.repeat(cv_cov[cids],cj),np.tile(jd_cov,len(cids)),
    ])
    return np.column_stack([cv,jd,np.abs(cv-jd),cv*jd,numeric]).astype(np.float64)
