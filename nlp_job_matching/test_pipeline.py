"""Small deterministic tests: run after training. No pytest dependency."""
import numpy as np
import pandas as pd
import joblib
from nlp import ROOT,skill_compare,extract_skills,raw_tokens,SAFE,lemma
from models import ScratchSVM,ScratchNN
from ranking import metrics
from rank import rank
D=ROOT/'data'; R=ROOT/'results'
cv=pd.read_csv(D/'cvs.csv').fillna(''); jobs=pd.read_csv(D/'jobs.csv'); feedback=pd.read_csv(D/'feedback.csv')
assert len(cv)==916 and cv.category.nunique()==8 and cv.candidate_id.is_unique
assert cv.text.is_unique and all(cv.text.str.split().str.len()>=15)
for text in cv.text:
    assert all(t in SAFE or lemma(t) in SAFE for t in raw_tokens(text))
assert len(jobs)==8 and jobs.text.str.split().str.len().between(200,400).all()
assert len(feedback)==400 and feedback.label.value_counts().to_dict()=={0:200,1:200}
split=pd.read_csv(R/'candidate_splits.csv')
assert split.groupby('candidate_id').split.nunique().max()==1
pairs=pd.read_csv(R/'labelled_pairs.csv')
assert pairs.groupby('candidate_id').size().eq(8).all() and pairs.groupby('candidate_id').label.sum().eq(1).all()
assert pairs.groupby('candidate_id').split.nunique().max()==1
fs=pd.read_csv(R/'feedback_splits.csv'); assert fs.groupby('template_group').split.nunique().max()==1
assert skill_compare('Java','JavaScript')[0]==0 and skill_compare('SQL','MySQL')[0]==0 and skill_compare('Python','Python3')[0]==1
assert 'java' not in extract_skills('javascript') and 'sql' not in extract_skills('mysql database')
m=metrics(np.array([1,0,1]),np.array([.9,.8,.7]));assert abs(m['MAP']-((1+2/3)/2))<1e-10
X=np.array([[-3,-1],[-1,-1],[1,1],[3,1]],dtype=float);y=np.array([0,0,1,1])
for model in (ScratchSVM(lr=.03,epochs=80,lam=.01,batch=4),ScratchNN(hidden=8,lr=.01,epochs=100,batch=4)):
    model.fit(X,y,X,y); assert (model.predict(X)==y).all()
a=joblib.load(R/'ranker.joblib'); assert 0<a['skill_weight']<1
df,_,_=rank(jobs.iloc[0].text,a,10); expected=pd.read_csv(R/'all_candidate_rankings.csv')
expected=expected[expected.jd_id=='JD01'].sort_values('rank').head(10)
assert df.candidate_id.tolist()==expected.candidate_id.tolist()
assert np.allclose(df.ranking_score,expected.final_ranking_score,atol=1e-6)
print('PASS: dataset, anonymisation allowlist, labels, splits, distinct skills, ranking metrics, toy model learning, and saved inference.')
