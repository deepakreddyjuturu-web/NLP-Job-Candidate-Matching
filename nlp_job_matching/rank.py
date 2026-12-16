"""Ranking demo: python rank.py --jd-file data/example_jd.txt --top 10."""
from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import argparse
import joblib
import numpy as np
import pandas as pd
from nlp import ROOT,tokenize,tfidf_transform,pool,extract_skills
from ranking import feature_matrix,skills_matrices
RESULTS=ROOT/'results'

def rank(text,artifact,top=10):
    tokens=[tokenize(text)]
    if not tokens[0]:raise ValueError('Enter a nonempty job description with meaningful words.')
    tf=tfidf_transform(artifact['tfidf'],tokens)
    jt=tfidf_transform(artifact['tfidf'],tokens)
    tfs=(artifact['cv_tfidf']@jt.T).toarray()
    w=artifact['word2vec']; idf=artifact['idf'] if artifact['pooling']=='tfidf-weighted' else None
    jv,jcov=pool(w,tokens,idf);cv=artifact['cv_vectors'];ws=cv@jv.T
    jskills=[extract_skills(text)];cs=artifact['cv_skills'];sk=skills_matrices(cs,jskills)
    sem=(tfs+np.clip((ws+1)/2,0,1))/2; alpha=artifact['skill_weight']; final=(1-alpha)*sem+alpha*sk[:,:,0]
    X=feature_matrix(cv,jv,tfs,ws,sk,artifact['cv_lengths'],np.array([len(tokens[0])]),artifact['cv_coverage'],jcov)
    X=artifact['scaler'].transform(X);decision=artifact['svm'].decision_function(X)
    p=artifact['calibrator'].predict_proba(decision.reshape(-1,1))[:,1]
    nn=artifact['nn'].predict_proba(X)[:,1]
    if jcov[0]==0:print('Warning: all JD words are outside the Word2Vec vocabulary; semantic score uses a zero vector.')
    ids=np.argsort(-final[:,0],kind='stable')
    result=[]
    for r,i in enumerate(ids[:top],1):
        m=cs[i]&jskills[0]
        result.append({'rank':r,'candidate_id':artifact['candidate_ids'][i],
        'tfidf_cosine':float(tfs[i,0]),'word2vec_cosine':float(ws[i,0]),'semantic_similarity':float(sem[i,0]),
        'skill_match_score':float(sk[i,0,0]),'classifier_probability':float(p[i]),'nn_probability_uncalibrated':float(nn[i]),
        'shortlist_svm':int(decision[i]>=0),'ranking_score':float(final[i,0]),
        'matched_skills':', '.join(sorted(m)),'missing_skills':', '.join(sorted(jskills[0]-cs[i]))})
    return pd.DataFrame(result),sorted(jskills[0]),float(jcov[0])
def main():
    parser=argparse.ArgumentParser(description='Anonymised JD-CV matching demo (research only)')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--jd-file',type=Path,help='Path to a text job description')
    group.add_argument('--jd',help='Job description entered directly inside quotes')
    parser.add_argument('--top',type=int,default=10)
    parser.add_argument('--output',type=Path,default=RESULTS/'demo_shortlist.csv')
    args=parser.parse_args()
    if args.top<1:parser.error('--top must be positive')
    if not (RESULTS/'ranker.joblib').exists():parser.error('Run python train.py first.')
    text=args.jd if args.jd is not None else (args.jd_file or ROOT/'data/example_jd.txt').read_text(encoding='utf-8')
    artifact=joblib.load(RESULTS/'ranker.joblib')
    df,skills,coverage=rank(text,artifact,args.top)
    print('\nJD skills:', ', '.join(skills) or '(none detected)')
    print(f'Word2Vec vocabulary coverage: {coverage:.1%}')
    cols=['rank','candidate_id','semantic_similarity','skill_match_score','classifier_probability','ranking_score']
    print(df[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nMatched skills by candidate:')
    for _,r in df.iterrows(): print(f"  {r.candidate_id}: {r.matched_skills or '(none)'}")
    args.output.parent.mkdir(exist_ok=True,parents=True);df.to_csv(args.output,index=False)
    print('\nSaved:',args.output)
    print('Research proxy only. Score is not a verified suitability or hiring decision.')
if __name__=='__main__': main()
