"""Run C1-C8 end-to-end. Produces CSV/JSON evidence, figures, and the ranker artifact."""
from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[v]='1'
import json, random, time, itertools
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from nlp import *
from models import ScratchSVM,ScratchNN
from ranking import evaluate,metrics,skills_matrices,feature_matrix
DATA=ROOT/'data'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
random.seed(SEED); np.random.seed(SEED)

def save_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
def split_stratified(ids,labels):
    tr,rest=train_test_split(ids,test_size=.4,random_state=SEED,stratify=labels)
    va,te=train_test_split(rest,test_size=.5,random_state=SEED,stratify=np.asarray(labels)[rest] if np.array_equal(ids,np.arange(len(ids))) else None)
    return np.sort(tr),np.sort(va),np.sort(te)
def classification(model,X,y):
    p=model.predict(X)
    return {'accuracy':float(accuracy_score(y,p)), 'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)), 'seconds':float(getattr(model,'seconds',0.)), 'confusion':confusion_matrix(y,p,labels=[0,1]).tolist()}
def curves_plot(histories,filename,title):
    fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    for label,history in histories.items():
        h=pd.DataFrame(history); ax[0].plot(h.epoch,h.train_loss,label=label+' train'); ax[0].plot(h.epoch,h.val_loss,linestyle='--',label=label+' dev')
        ax[1].plot(h.epoch,h.train_f1,label=label+' train'); ax[1].plot(h.epoch,h.val_f1,linestyle='--',label=label+' dev')
    ax[0].set_ylabel('Objective loss'); ax[1].set_ylabel('Macro-F1')
    for a in ax: a.set_xlabel('Epoch'); a.legend(fontsize=7); a.grid(alpha=.22)
    fig.suptitle(title,fontsize=12,fontweight='bold'); fig.tight_layout(); fig.savefig(OUT/filename,dpi=150); plt.close(fig)
def plot_diagnostics(histories):
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    for name,h in histories.items():
        d=pd.DataFrame(h); ax[0].plot(d.epoch,d.train_loss,label=name); ax[1].plot(d.epoch,d.val_f1,label=name)
    ax[0].set_yscale('symlog',linthresh=.01)
    ax[0].set_title('Weighted hinge objective'); ax[1].set_title('Dev macro-F1')
    for a in ax: a.set_xlabel('Epoch'); a.legend(fontsize=7);a.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT/'svm_diagnostics.png',dpi=150);plt.close(fig)

def classify_sentiment():
    df=pd.read_csv(DATA/'feedback.csv'); groups=df.groupby('template_group',sort=True).label.first().reset_index()
    gi=np.arange(len(groups)); tr,va,te=split_stratified(gi,groups.label.to_numpy())
    rows={s:np.flatnonzero(df.template_group.isin(groups.iloc[ix].template_group)) for s,ix in [('train',tr),('dev',va),('test',te)]}
    df['split']=''
    for s,ix in rows.items():df.loc[ix,'split']=s
    df.to_csv(OUT/'feedback_splits.csv',index=False)
    tokens=[tokenize(t,negation=True) for t in df.text]; y=df.label.to_numpy()
    tf=tfidf_fit([tokens[i] for i in rows['train']],max_features=1000)
    mx=tfidf_transform(tf,tokens).toarray()
    w=word2vec_fit([tokens[i] for i in rows['train']],sg=1,dim=40,window=3,epochs=25)
    wv,coverage=pool(w,tokens)
    res=[]; histories={}; models={}
    for name,X in [('TF-IDF',mx),('Word2Vec',wv)]:
        sc=StandardScaler().fit(X[rows['train']]); X=sc.transform(X)
        a,b,c=(rows[s] for s in ('train','dev','test'))
        for mname,cls,grid in [('SVM',ScratchSVM,[{'lr':.01,'lam':.01,'epochs':30},{'lr':.03,'lam':.03,'epochs':50},{'lr':.005,'lam':.001,'epochs':50}]),('NN',ScratchNN,[{'lr':.003,'hidden':24,'epochs':35},{'lr':.001,'hidden':24,'epochs':50}])]:
            fitted=[]
            for opt in grid:
                m=cls(**opt).fit(X[a],y[a],X[b],y[b]); fitted.append((classification(m,X[b],y[b])['macro_f1'],opt,m))
            val,opt,m=max(fitted,key=lambda x:x[0])
            r=classification(m,X[c],y[c]); res.append({'features':name,'model':mname,'dev_macro_f1':val,**r,'params':opt})
            histories[name+' '+mname]=m.history; models[name+' '+mname]=(sc,m)
    save_json('sentiment_metrics.json',res)
    pd.DataFrame([{**r,'confusion':str(r['confusion']),'params':str(r['params'])} for r in res]).to_csv(OUT/'sentiment_metrics.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(7.8,6.6))
    for a,r in zip(axes.ravel(),res):
        matrix=np.array(r['confusion']); a.imshow(matrix,cmap='Blues',vmin=0,vmax=max(1,matrix.max()))
        for i,j in itertools.product(range(2),repeat=2): a.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>.6*matrix.max() else 'black',fontsize=12)
        a.set_xticks([0,1],['Neg','Pos']); a.set_yticks([0,1],['Neg','Pos']); a.set_title(f"{r['features']} / {r['model']} | F1 {r['macro_f1']:.3f}",fontsize=10);a.set_xlabel('Predicted');a.set_ylabel('True')
    fig.tight_layout();fig.savefig(OUT/'sentiment_confusion.png',dpi=150);plt.close(fig)
    curves_plot(histories,'sentiment_learning_curves.png','Feedback classification: template-disjoint split')
    joblib.dump({'tfidf':tf,'word2vec':w,'models':models},OUT/'sentiment_model.joblib',compress=3)
    return {'counts':{k:len(v) for k,v in rows.items()},'groups':{k:df.iloc[v].template_group.nunique() for k,v in rows.items()},'word2vec_test_coverage':float(coverage[rows['test']].mean())}

def main():
    cvs=pd.read_csv(DATA/'cvs.csv').fillna(''); jobs=pd.read_csv(DATA/'jobs.csv').fillna('')
    print('C1: candidate-disjoint preparation',flush=True)
    ct=[tokenize(t) for t in cvs.text]; jt=[tokenize(t) for t in jobs.text]
    ids=np.arange(len(cvs)); tr,va,te=split_stratified(ids,cvs.category.to_numpy())
    assert len(set(tr)&set(va)|set(tr)&set(te)|set(va)&set(te))==0
    labels=(cvs.category.to_numpy()[:,None]==jobs.category.to_numpy()[None,:]).astype(int)
    cvs['split']=''
    for split,i in [('train',tr),('dev',va),('test',te)]:cvs.loc[i,'split']=split
    cvs[['candidate_id','category','split']].to_csv(OUT/'candidate_splits.csv',index=False)
    pair_rows=[]
    for i,c in cvs.iterrows():
        for j,jd in jobs.iterrows():pair_rows.append({'candidate_id':c.candidate_id,'jd_id':jd.jd_id,'split':c.split,'label':labels[i,j]})
    pd.DataFrame(pair_rows).to_csv(OUT/'labelled_pairs.csv',index=False)
    tf=tfidf_fit([ct[i] for i in tr]); ctf=tfidf_transform(tf,ct); jtf=tfidf_transform(tf,jt)
    tfs=(ctf@jtf.T).toarray()
    idf=dict(zip(tf.get_feature_names_out(),tf.idf_))
    stats={'seed':SEED,'cv_count':len(cvs),'job_count':len(jobs),'cv_categories':cvs.category.value_counts().to_dict(),
           'cv_token_mean':float(np.mean([len(x) for x in ct])),'cv_token_median':float(np.median([len(x) for x in ct])),
           'train_vocab':len(set(w for i in tr for w in ct[i])),'tfidf_vocab':len(tf.vocabulary_),
           'section_nonempty':{k:int(cvs[k].str.strip().ne('').sum()) for k in ('skills','experience','education','free_text')},
           'jd_min_words':int(jobs.text.str.split().str.len().min()),'jd_max_words':int(jobs.text.str.split().str.len().max()),
           'splits':{s:{'candidates':len(i),'pairs':int(labels[i].size),'positive':int(labels[i].sum()),'negative':int(labels[i].size-labels[i].sum())} for s,i in [('train',tr),('dev',va),('test',te)]}}
    print('C2: eight Word2Vec experiments, with two pooling strategies each',flush=True)
    records=[]; best_score=-1; chosen=None; nearest={}
    for sg,dim,win in itertools.product([0,1],[40,80],[3,7]):
        name=('CBOW' if sg==0 else 'Skip-gram')+f' d{dim} w{win}'
        print('  '+name,flush=True)
        model=word2vec_fit([ct[i] for i in tr],sg=sg,dim=dim,window=win,epochs=10)
        for word in ('python','accounting','patient','java'):
            if word in model.wv:
                nearest[name+' / '+word]=[(w,float(v)) for w,v in model.wv.most_similar(word,topn=5)]
        for pooling in ('mean','tfidf-weighted'):
            weight=idf if pooling=='tfidf-weighted' else None
            cv,cov=pool(model,ct,weight);jv,jcov=pool(model,jt,weight); sim=cv@jv.T
            dev=evaluate(labels,sim,va); test=evaluate(labels,sim,te)
            rec={'architecture':'CBOW' if not sg else 'Skip-gram','dimension':dim,'window':win,'pooling':pooling,'epochs':10,
                  'dev_MAP':dev['MAP'],'test_MAP':test['MAP'],'test_P@10':test['P@10'],'test_NDCG@10':test['NDCG@10'],
                  'vocab':len(model.wv),'test_cv_token_coverage':float(cov[te].mean()),'jd_token_coverage':float(jcov.mean())}
            records.append(rec)
            if dev['MAP']>best_score:
                best_score=dev['MAP'];chosen=(model,pooling,cv,jv,cov,jcov,sim,rec)
    pd.DataFrame(records).to_csv(OUT/'representation_comparison.csv',index=False);save_json('nearest_neighbors.json',nearest)
    w,pooling,cv,jv,cov,jcov,ws,best=chosen;save_json('selected_word2vec.json',best)
    print('C3: skill matcher and independent reference pairs',flush=True)
    sp=pd.read_csv(DATA/'skill_pairs.csv'); values=[skill_compare(a,b) for a,b in zip(sp.skill_a,sp.skill_b)]
    sp[['prediction','levenshtein','trigram_jaccard']]=pd.DataFrame(values,index=sp.index);sp.prediction=sp.prediction.astype(int)
    sp['correct']=sp.label==sp.prediction;sp.to_csv(OUT/'skill_evaluation.csv',index=False)
    sm={'n':len(sp),'precision':float(precision_score(sp.label,sp.prediction)),'recall':float(recall_score(sp.label,sp.prediction)),
        'f1':float(f1_score(sp.label,sp.prediction)),'confusion':confusion_matrix(sp.label,sp.prediction,labels=[0,1]).tolist(),
        'failure_count':int((~sp.correct).sum())}
    save_json('skill_metrics.json',sm)
    cskills=[extract_skills(t) for t in cvs.text]; jskills=[extract_skills(t) for t in jobs.text]
    sk=skills_matrices(cskills,jskills)
    print('C4: fusion tuning and held-out ranking evaluation',flush=True)
    # Convert word2vec cosine from [-1,1] to [0,1]. TF-IDF already lies in [0,1].
    semantic=(tfs+np.clip((ws+1)/2,0,1))/2
    tuning=[]
    for alpha in (0.,.05,.1,.2,.4,.6,.8,1.):
        fused=(1-alpha)*semantic+alpha*sk[:,:,0]; tuning.append({'skill_weight':alpha,**evaluate(labels,fused,va)})
    # C4 requires a genuine two-component fusion, so exclude zero/one from selection.
    alpha=max([r for r in tuning if 0<r['skill_weight']<1],key=lambda x:x['MAP'])['skill_weight']; final=(1-alpha)*semantic+alpha*sk[:,:,0]
    pd.DataFrame(tuning).to_csv(OUT/'fusion_tuning.csv',index=False)
    ranking=[]
    for name,scores in [('TF-IDF only',tfs),('Word2Vec only',ws),('Skill only',sk[:,:,0]),('Fused',final)]:
        ranking.append({'configuration':name,**evaluate(labels,scores,te)})
    pd.DataFrame(ranking).to_csv(OUT/'ranking_metrics.csv',index=False)
    per_jd=[]
    for j,row in jobs.iterrows():
        for name,scores in [('TF-IDF only',tfs),('Word2Vec only',ws),('Skill only',sk[:,:,0]),('Fused',final)]:
            per_jd.append({'jd_id':row.jd_id,'category':row.category,'configuration':name,**metrics(labels[te,j],scores[te,j])})
    pd.DataFrame(per_jd).to_csv(OUT/'ranking_per_jd.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,3.8)); r=pd.DataFrame(ranking).set_index('configuration')
    r[['P@10','MAP','NDCG@10','MRR']].plot.bar(ax=ax,rot=12);ax.set_ylim(0,1.04);ax.set_ylabel('Test metric');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'ranking_comparison.png',dpi=150);plt.close(fig)
    # Two JDs selected in advance: JD01 (IT) and JD02 (engineering).
    errors=[]
    for j in [0,1]:
        ranked=te[np.argsort(-final[te,j],kind='stable')[:10]]
        relevant=te[labels[te,j]==1]; semantic_cut=float(np.median(semantic[relevant,j])); skill_cut=float(np.median(sk[relevant,j,0]))
        for pos,i in enumerate(ranked,1):
            good=bool(labels[i,j])
            if good: cause='Proxy true positive'
            elif semantic[i,j]>=semantic_cut and sk[i,j,0]>=skill_cut: cause='Both components reward transferable/shared terms; possible proxy-label noise.'
            elif semantic[i,j]>=semantic_cut: cause='Semantic similarity high despite different job family (shared context).'
            elif sk[i,j,0]>=skill_cut: cause='Skill coverage high despite different job family (generic/transferable skills).'
            else: cause='Competitive fusion rank although both scores below relevant medians; weak overall separation.'
            sr=int(np.flatnonzero(te[np.argsort(-semantic[te,j],kind='stable')]==i)[0]+1)
            kr=int(np.flatnonzero(te[np.argsort(-sk[te,j,0],kind='stable')]==i)[0]+1)
            if not good: cause+=f' Semantic rank {sr}; skill-only rank {kr}; fused rank {pos}.'
            errors.append({'jd_id':jobs.iloc[j].jd_id,'job_family':jobs.iloc[j].category,'rank':pos,'candidate_id':cvs.iloc[i].candidate_id,
                          'cv_family':cvs.iloc[i].category,'label':int(good),'tfidf':float(tfs[i,j]),'word2vec':float(ws[i,j]),
                          'semantic_rank':sr,'skill_only_rank':kr,'semantic':float(semantic[i,j]),'skill_coverage':float(sk[i,j,0]),'fused':float(final[i,j]),
                          'matched_skills':', '.join(sorted(cskills[i]&jskills[j])),'missing_skills':', '.join(sorted(jskills[j]-cskills[i])),'diagnosis':cause})
    pd.DataFrame(errors).to_csv(OUT/'top10_error_analysis.csv',index=False)
    print('C5-C6: same pair features, scaled vs unscaled',flush=True)
    X=feature_matrix(cv,jv,tfs,ws,sk,np.array([len(t) for t in ct]),np.array([len(t) for t in jt]),cov,jcov)
    y=labels.ravel(); pi=lambda i:(i[:,None]*len(jobs)+np.arange(len(jobs))[None,:]).ravel()
    ti,vi,ei=map(pi,(tr,va,te))
    sc=StandardScaler().fit(X[ti]); xs=sc.transform(X)
    Xt,Xv,Xe=xs[ti],xs[vi],xs[ei];yt,yv,ye=y[ti],y[vi],y[ei]
    trials=[]; svm_candidates=[]
    for lr,epoch,lam in itertools.product([.003,.03],[15,45],[.001,.03]):
        opts={'lr':lr,'epochs':epoch,'lam':lam}
        model=ScratchSVM(**opts).fit(Xt,yt,Xv,yv); val=classification(model,Xv,yv)
        trials.append({**opts,'dev_macro_f1':val['macro_f1'],'dev_accuracy':val['accuracy'],'seconds':val['seconds']});svm_candidates.append((val['macro_f1'],opts,model))
    bestsv,svopts,sv=max(svm_candidates,key=lambda a:a[0]);pd.DataFrame(trials).to_csv(OUT/'svm_tuning.csv',index=False)
    dia={'selected':sv.history}; dia_records=[]
    for name,change in [('too high LR',{'lr':1.}),('too low LR',{'lr':.00001}),('lambda=0',{'lam':0}),('large lambda',{'lam':1.0})]:
        opts={**svopts,**change};m=ScratchSVM(**opts).fit(Xt,yt,Xv,yv);dia[name]=m.history
        dia_records.append({'run':name,**opts,'start_loss':m.history[0]['train_loss'],'final_loss':m.history[-1]['train_loss'],'dev_f1':m.history[-1]['val_f1'],'weight_norm':float(np.linalg.norm(m.w))})
    dia_records.insert(0,{'run':'selected',**svopts,'start_loss':sv.history[0]['train_loss'],'final_loss':sv.history[-1]['train_loss'],'dev_f1':sv.history[-1]['val_f1'],'weight_norm':float(np.linalg.norm(sv.w))})
    pd.DataFrame(dia_records).to_csv(OUT/'svm_diagnostics.csv',index=False)
    save_json('svm_diagnostic_curves.json',dia);plot_diagnostics(dia)
    nn_candidates=[]; ntrials=[]
    for lr,hidden,epoch in [(0.003,32,25),(.001,48,45),(.003,48,45),(.001,64,70)]:
        opts={'lr':lr,'hidden':hidden,'epochs':epoch,'lam':.001};m=ScratchNN(**opts).fit(Xt,yt,Xv,yv);v=classification(m,Xv,yv)
        ntrials.append({**opts,'dev_macro_f1':v['macro_f1'],'dev_accuracy':v['accuracy'],'seconds':v['seconds']});nn_candidates.append((v['macro_f1'],opts,m))
    bestnn,nnopts,nn=max(nn_candidates,key=lambda a:a[0]);pd.DataFrame(ntrials).to_csv(OUT/'nn_tuning.csv',index=False)
    cls_results=[]
    for name,m,opts in [('Scratch SVM / scaled',sv,svopts),('Scratch NN / scaled',nn,nnopts)]:
        cls_results.append({'model':name,'params':opts,'dev_macro_f1':classification(m,Xv,yv)['macro_f1'],**classification(m,Xe,ye)})
    for name,cls,opts in [('Scratch SVM / unscaled',ScratchSVM,svopts),('Scratch NN / unscaled',ScratchNN,nnopts)]:
        m=cls(**opts).fit(X[ti],yt,X[vi],yv)
        cls_results.append({'model':name,'params':opts,'dev_macro_f1':classification(m,X[vi],yv)['macro_f1'],**classification(m,X[ei],ye)})
    C=1/(len(yt)*svopts['lam'])
    for name,kw in [('LinearSVC L2',{'penalty':'l2','loss':'hinge','dual':True}),('LinearSVC L1',{'penalty':'l1','loss':'squared_hinge','dual':False})]:
        m=LinearSVC(C=C,class_weight='balanced',max_iter=15000,random_state=SEED,**kw);start=time.perf_counter();m.fit(Xt,yt);m.seconds=time.perf_counter()-start
        cls_results.append({'model':name,'params':{'C':C,**kw},'dev_macro_f1':classification(m,Xv,yv)['macro_f1'],**classification(m,Xe,ye),'nonzero_weights':int(np.count_nonzero(m.coef_))})
    save_json('classifier_metrics.json',cls_results);pd.DataFrame(cls_results).to_csv(OUT/'classifier_metrics.csv',index=False)
    save_json('learning_curves.json',{'SVM':sv.history,'NN':nn.history})
    curves_plot({'SVM':sv.history,'NN':nn.history},'classifier_learning_curves.png','Shortlist model learning curves')
    # Platt scaling on held-out development decisions; weight-free to reflect natural prior.
    cal=LogisticRegression(random_state=SEED).fit(sv.decision_function(Xv).reshape(-1,1),yv)
    probabilities=cal.predict_proba(sv.decision_function(xs).reshape(-1,1))[:,1].reshape(labels.shape)
    all_rows=[]
    for j,jd in jobs.iterrows():
        for rank,i in enumerate(np.argsort(-final[:,j],kind='stable'),1):
            all_rows.append({'jd_id':jd.jd_id,'rank':rank,'candidate_id':cvs.iloc[i].candidate_id,'category':cvs.iloc[i].category,'split':cvs.iloc[i].split,
                             'label_proxy':labels[i,j],'tfidf_cosine':tfs[i,j],'word2vec_cosine':ws[i,j],'semantic_similarity':semantic[i,j],
                             'skill_match_score':sk[i,j,0],'classifier_probability':probabilities[i,j],'final_ranking_score':final[i,j],
                             'matched_skills':', '.join(sorted(cskills[i]&jskills[j]))})
    pd.DataFrame(all_rows).to_csv(OUT/'all_candidate_rankings.csv',index=False)
    joblib.dump({'tfidf':tf,'word2vec':w,'pooling':pooling,'idf':idf,'cv_tokens':ct,'cv_vectors':cv,'cv_tfidf':ctf,'cv_coverage':cov,'cv_skills':cskills,
                 'cv_lengths':np.array([len(t) for t in ct]),'scaler':sc,'svm':sv,'nn':nn,'calibrator':cal,'skill_weight':alpha,
                 'candidate_ids':cvs.candidate_id.tolist(),'categories':cvs.category.tolist()},OUT/'ranker.joblib',compress=3)
    print('C7: sentiment evaluation on group-disjoint templates',flush=True)
    stats['feedback']=classify_sentiment();stats['fusion_skill_weight']=alpha;stats['selected_svm']=svopts;stats['selected_nn']=nnopts
    save_json('corpus_statistics.json',stats)
    print('Done. Measured outputs are in results/.',flush=True)
if __name__=='__main__':main()
