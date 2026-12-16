"""Generate the five-page report + appendix directly from the measured result files."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'
def J(f):return json.loads((OUT/f).read_text())
def C(f):return pd.read_csv(OUT/f)
stats=J('corpus_statistics.json'); chosen=J('selected_word2vec.json'); sr=J('skill_metrics.json'); cls=J('classifier_metrics.json'); sentiment=J('sentiment_metrics.json')
ranks=C('ranking_metrics.csv'); rep=C('representation_comparison.csv'); skill=C('skill_evaluation.csv'); errors=C('top10_error_analysis.csv'); diag=C('svm_diagnostics.csv'); tune=C('fusion_tuning.csv'); neighbours=J('nearest_neighbors.json')
curves=J('learning_curves.json'); alpha=stats['fusion_skill_weight']
navy='#173448'; teal='#087A75'; pale='#E7F3F0'; grey='#536771'; rule='#D8E3E5'
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitle',fontName='Helvetica-Bold',fontSize=22,leading=24,textColor=colors.HexColor(navy),spaceAfter=9))
styles.add(ParagraphStyle(name='PageTitle',fontName='Helvetica-Bold',fontSize=18,leading=21,textColor=colors.HexColor(navy),spaceAfter=10))
styles.add(ParagraphStyle(name='Section',fontName='Helvetica-Bold',fontSize=11,leading=13,textColor=colors.HexColor(teal),spaceBefore=7,spaceAfter=4))
styles.add(ParagraphStyle(name='BodyCustom',fontName='Helvetica',fontSize=9.4,leading=12.8,textColor=colors.HexColor(navy),spaceAfter=6))
styles.add(ParagraphStyle(name='SmallCustom',fontName='Helvetica',fontSize=8,leading=10.4,textColor=colors.HexColor(grey),spaceAfter=4))
styles.add(ParagraphStyle(name='TableText',fontName='Helvetica',fontSize=8.2,leading=10.4,textColor=colors.HexColor(navy)))
styles.add(ParagraphStyle(name='TableHead',fontName='Helvetica-Bold',fontSize=8.2,leading=10.4,textColor=colors.white))
story=[]
def p(s,kind='BodyCustom'):story.append(Paragraph(s,styles[kind]))
def h(s):p(s,'Section')
def title(s,sub=None,first=False):
    p(s,'CoverTitle' if first else 'PageTitle')
    if sub:p(sub,'SmallCustom')
def tab(headers,rows,widths):
    body=[[Paragraph(escape(str(x)),styles['TableHead']) for x in headers]]
    body.extend([[Paragraph(escape(str(x)),styles['TableText']) for x in row] for row in rows])
    t=Table(body,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(navy)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F2F7F7')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor(teal)),('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor(rule))]))
    story.append(t); story.append(Spacer(1,7))
def plot(name,w=500,h=None):
    f=OUT/name
    img=Image(str(f)); height=h or w*img.imageHeight/img.imageWidth
    img.drawWidth=w;img.drawHeight=height
    story.append(img);story.append(Spacer(1,5))
def page():story.append(PageBreak())
def f(x):return f'{float(x):.3f}'
def num(x):return f'{int(x):,}'
def cat(s):return str(s).replace('INFORMATION-TECHNOLOGY','IT').replace('ACCOUNTANT','Accounting').title()
def get_rank(name):return ranks[ranks.configuration==name].iloc[0]
def get_cls(name):return next(r for r in cls if r['model']==name)
def conf(c):return f"{c[0][0]} / {c[0][1]} / {c[1][0]} / {c[1][1]}"
def draw_footer(canvas,doc):
    W,H=A4;canvas.setStrokeColor(colors.HexColor(rule));canvas.line(44,H-35,W-44,H-35)
    canvas.setFont('Helvetica-Bold',8);canvas.setFillColor(colors.HexColor(teal));canvas.drawString(44,H-27,'NLP PRACTICAL ASSESSMENT')
    canvas.setStrokeColor(colors.HexColor(rule));canvas.line(44,37,W-44,37)
    canvas.setFillColor(colors.HexColor(grey));canvas.setFont('Helvetica',8);canvas.drawString(44,24,'Research prototype | Fixed seed 42 | 16 December 2026')
    canvas.drawRightString(W-44,24,('Report' if doc.page<=5 else 'Appendix')+f'  /  {doc.page}')

# MAIN 1
title('Job-Candidate Matching Engine','Practical NLP assessment  |  Reproducible, candidate-disjoint evaluation',True)
h('Problem and proposed pipeline')
p('Recruiters need an initial ranked CV shortlist for a given job description (JD), with transparent evidence, and a way to flag negative candidate feedback. The system combines lexical and distributional document representations, explicit skill matching, and separately trained shortlist classifiers. A feedback classifier flags possible negative experiences. All scores are research proxies, not hiring decisions.')
tab(['Stage','Output'],[['C1-C2: clean text, TF-IDF and Word2Vec','Sparse and dense document vectors'],['C3-C4: aliases, fuzzy skills and cosine fusion','Ranked candidates and matched/missing skills'],['C5-C6: weighted scratch linear SVM and NN','Shortlist decision, calibrated SVM score'],['C7-C8: feedback classifiers and command-line demo','Negative-experience flag and reproducible export']],[205,300])
h('Data, privacy and labelling (C1)')
p('Source: Snehaan Bhawal, <i>Resume Dataset</i>, Kaggle, accessed 16 Dec 2026 (2,484 records, 24 source categories). We selected eight job families and retained '+num(stats['cv_count'])+' unique projected CVs after removing exact duplicates. The first candidate dataset considered contained extensive duplication, so it was replaced. Raw personal text, contact details, source IDs, employer and education institution identifiers are not shipped. The allowlist keeps generic work/skill vocabulary only; this deliberately loses context and may reduce generalisation.')
categories=list(stats['cv_categories'].items()); rows=[]
for i in range(0,len(categories),2):rows.append([cat(categories[i][0]),categories[i][1],cat(categories[i+1][0]),categories[i+1][1]])
tab(['Job family','CVs','Job family','CVs'],rows,[175,65,200,65])
p(f"Eight anonymous, independently authored realistic JD briefs ({stats['jd_min_words']}-{stats['jd_max_words']} words) align with the same categories. 400 synthetic feedback texts are balanced positive/negative, and 130 skill pairs have explicitly authored reference labels. The shortlist label is 1 iff JD and CV categories agree; this is noisy metadata, not human suitability.")
h('Candidate split and corpus statistics')
tab(['Split','Candidates','Pairs','Positive','Negative'],[[s.title(),a['candidates'],a['pairs'],a['positive'],a['negative']] for s,a in stats['splits'].items()],[110,90,100,100,105])
p(f"Stratified 60/20/20 by candidate ID (seed 42); pairs constructed after partitioning. Training-only vocabulary: {stats['train_vocab']} unique lemmatised tokens; TF-IDF features: {stats['tfidf_vocab']}. Mean/median CV length: {stats['cv_token_mean']:.1f}/{stats['cv_token_median']:.0f} tokens. Positive prevalence 12.5%; weighted classifiers compensate for this 1:7 ratio. Section nonempty counts (skills/experience/education/free text): "+'/'.join(str(stats['section_nonempty'][k]) for k in ('skills','experience','education','free_text'))+'.')
p('Normalisation uses Unicode NFKC, lowercasing, URL/contact filtering, tokenisation, English stopword removal (preserving negators), and WordNet noun/verb lemmatisation. CV sections use heuristic headings; structured and free-text content are retained in separate columns, then combined for representation. JDs use explicit headings.','SmallCustom')

# MAIN 2
page();title('Text representations and skill matching','C2-C3  |  Train-only embeddings and labelled fuzzy-match evaluation')
h('TF-IDF versus Word2Vec')
p('TF-IDF uses sublinear term frequency, smoothed IDF, L2 normalisation, min_df=2 and up to 6,000 features. Sparse document cosine is the baseline. Gensim Word2Vec is trained on train CV tokens only: CBOW (predict centre from context) and skip-gram (predict context from centre); dimensions 40/80 and windows 3/7 give eight independent configurations. Each uses min_count=2, 10 epochs, seed 42, one worker and a stable hash. Small dimensions suit the restricted vocabulary; short/long windows test local versus broader context.')
p('Mean pooling averages in-vocabulary vectors; weighted pooling uses train TF-IDF IDF weights, normalising the resulting document vector. OOV tokens are skipped, all-OOV documents are zero vectors, and zero weighted mass falls back to mean. Validation MAP selects the configuration and pooling, without using test to choose it.')
best_rows=[]
for arch in ['CBOW','Skip-gram']:
    for pooling in ['mean','tfidf-weighted']:
        z=rep[(rep.architecture==arch)&(rep.pooling==pooling)].sort_values('dev_MAP',ascending=False).iloc[0]
        best_rows.append([arch,pooling,f"{z.dimension}/{z.window}",f(z.dev_MAP),f(z.test_MAP)])
tab(['Architecture','Pooling','Dim / win','Dev MAP','Test MAP'],best_rows,[105,135,90,85,90])
p(f"Selected: <b>{chosen['architecture']}, d={chosen['dimension']}, window={chosen['window']}, {chosen['pooling']}</b>. Dev MAP {f(chosen['dev_MAP'])}; test MAP {f(chosen['test_MAP'])}. Mean test CV token coverage {chosen['test_cv_token_coverage']:.1%}, JD coverage {chosen['jd_token_coverage']:.1%}. TF-IDF test MAP {f(get_rank('TF-IDF only').MAP)}. The appendix contains all runs and nearest neighbours.")
key=f"{chosen['architecture']} d{chosen['dimension']} w{chosen['window']} / python"
near=neighbours.get(key,[])
p('Sanity check for <b>python</b>: '+(', '.join(f'{escape(w)} ({v:.2f})' for w,v in near) if near else 'not in the selected vocabulary')+'. Similarity reflects CV co-occurrence, not synonymy; a privacy-restricted corpus may mix unrelated terms from shared work contexts.')
h('Skill variants and two similarity measures')
p('Canonical aliases handle Python/Python3/Py, scikit-learn/sklearn and common acronyms. SQL (language) and MySQL (platform) are distinct despite overlap; Java and JavaScript are distinct. Exact alias matches take priority, then normalised Levenshtein ratio 1 - edit_distance/max_length, and padded character trigram Jaccard |A intersection B|/|A union B|. A fuzzy pair requires both >= 0.78 and >= 0.40, respectively; distinct recognised canonical skills are blocked. Text extraction uses phrase boundaries plus fuzzy single-word search. JD coverage = |CV skills intersection JD skills|/|JD skills| (0 if none).')
tab(['Reference pairs','Precision','Recall','F1','TN / FP / FN / TP'],[[sr['n'],f(sr['precision']),f(sr['recall']),f(sr['f1']),conf(sr['confusion'])]],[92,92,92,85,144])
fails=skill[~skill.correct].copy()
show=pd.concat([fails[fails.label==1].head(2),fails[fails.label==0].head(2)])
tab(['Failure pair','Actual / Pred.','Why'],[[f'{z.skill_a} / {z.skill_b}',f'{z.label} / {z.prediction}',('Abbreviation or synonym not recognised; edit similarity too low.' if z.label else 'Overlapping characters trigger a false semantic equivalence.')] for _,z in show.iterrows()],[215,80,210])
p('The sample labels are manually specified for this experiment, not externally annotated; they should be reviewed independently. Some lexical equivalences are context-dependent (e.g. CAD and AutoCAD).','SmallCustom')

# MAIN 3
page();title('Document ranking','C4  |  Held-out candidates; mean metrics over eight JDs')
h('Cosine and fusion')
p('For normalised document vectors, cosine is the dot product. Semantic score S = (TF-IDF cosine + (Word2Vec cosine + 1)/2)/2. Skill coverage K is bounded in [0,1]. Final score F = (1 - a)S + aK. The validation grid includes zero and one as diagnostic baselines; the required genuine fusion is selected only among 0 &lt; a &lt; 1.')
pure=tune[tune.skill_weight==0].iloc[0]; selected=tune[tune.skill_weight==alpha].iloc[0]
p(f"Selected a = <b>{alpha:.2f}</b> (dev MAP {f(selected.MAP)}); zero-skill diagnostic dev MAP {f(pure.MAP)}. The nonzero weight preserves explicit skill contribution while acknowledging weaker generic skill matches; the semantic-only alternative could be preferable operationally. No test tuning.")
tab(['Configuration','P@5','R@5','P@10','R@10','MAP','NDCG@10','MRR'],[[z.configuration]+[f(z[k]) for k in ('P@5','R@5','P@10','R@10','MAP','NDCG@10','MRR')] for _,z in ranks.iterrows()],[115,53,53,55,55,54,67,53])
p('P@k = relevant hits/k; R@k = hits/all relevant candidates; AP = average precision at relevant ranks (normalised by total relevant); MAP = mean AP. NDCG@10 discounts relevant items by log2(rank+1) and divides by ideal DCG; MRR = mean inverse rank of first relevant item. All metrics are macro-averaged over the eight JDs on held-out candidates only.')
plot('ranking_comparison.png',w=485)
h('Top-10 error analysis (preselected JD01/JD02)')
bad=errors[errors.label==0]
if len(bad):
    tab(['JD / rank / ID','Proxy family','Semantic / skill / fused','Attribution'],[[f"{z.jd_id} / {z['rank']} / {z.candidate_id}",cat(z.cv_family),f"{f(z.semantic)} / {f(z.skill_coverage)} / {f(z.fused)}",z.diagnosis] for _,z in bad.iterrows()],[110,94,105,196])
else:p('No false positives under the proxy label in these twenty positions. Full audit is in the appendix.')
p('Comparative rank and shared skills show which score elevated a proxy-negative candidate. Exact causality cannot be proven from category labels: genuine transferable skills may make a cross-category applicant relevant. Full 20-row audit includes true positives and matched/missing skills in the CSV.','SmallCustom')

# MAIN 4
page();title('Shortlist classifiers from scratch','C5-C6  |  Identical pair features, split and weighting')
p('Features: selected CV and JD embeddings, absolute difference, element-wise product, TF-IDF and Word2Vec cosine, skill coverage/Jaccard/count, log token lengths and OOV coverage. Train-fitted StandardScaler; label weight a_i = n/(2n_class). Neither candidate category nor job-category metadata enters the feature vectors.')
h('C5  Linear support vector machine')
p('<b>Objective:</b> L(w,b) = (lambda/2)||w||<super>2</super> + (1/m)sum a_i max(0, 1 - y_i(w^T x_i + b)), with y_i in {-1,+1}. For mini-batch B set I_i = 1 if y_i(w^T x_i+b) &lt; 1, else 0 (choose zero hinge subgradient at equality). <b>Subgradients:</b> g_w = lambda*w - (1/|B|)sum a_i y_i x_i I_i; g_b = -(1/|B|)sum a_i y_i I_i. Updates w := w - eta*g_w, b := b - eta*g_b. Bias unregularised. Mini-batches of 64, fixed random permutation each epoch; class weights computed from training labels.')
sv=stats['selected_svm'];nn=stats['selected_nn'];dhi=diag[diag.run=='too high LR'].iloc[0];dlo=diag[diag.run=='too low LR'].iloc[0];d0=diag[diag.run=='lambda=0'].iloc[0];dl=diag[diag.run=='large lambda'].iloc[0]
p(f"Grid: learning rate .003/.03; epochs 15/45; lambda .001/.03, dev macro-F1. Selected eta={sv['lr']}, epochs={sv['epochs']}, lambda={sv['lam']}. Too-high eta (1) ends loss {f(dhi.final_loss)}; low eta (1e-5) ends {f(dlo.final_loss)}. Lambda 0 vs 1 gives weight norms {f(d0.weight_norm)} vs {f(dl.weight_norm)}; stronger L2 shrinks weights. Appendix shows curves.")
h('C6  Two-layer neural network and chain rule')
p('X -> Z1=XW1+b1 -> H=ReLU(Z1) -> Z2=HW2+b2 -> P=sigmoid(Z2). L = mean[-a(y log P + (1-y)log(1-P))] + lambda/2 (||W1||<super>2</super>+||W2||<super>2</super>). For a batch of size m, dZ2 = (a/m)(P-y) (sigmoid derivative P(1-P) cancels with BCE chain derivative). dW2=H^T dZ2 + lambda W2; db2=sum(dZ2). dH=dZ2 W2^T; dZ1=dH times 1[Z1&gt;0] by the ReLU derivative. dW1=X^T dZ1 + lambda W1; db1=sum(dZ1). Biases are not regularised. Adam updates parameters using first/second gradient moments; NumPy implementation, He initialization, mini-batches 64.')
p(f"Selected NN: hidden={nn['hidden']}, eta={nn['lr']}, epochs={nn['epochs']}, lambda={nn['lam']}. The grid varies hidden width, rate and epochs; same dev macro-F1 criterion.")
tab(['Classifier','Test accuracy','Test macro-F1','Fit seconds'],[[z['model'],f(z['accuracy']),f(z['macro_f1']),f(z['seconds'])] for z in cls],[210,98,105,92])
svr=get_cls('Scratch SVM / scaled');nnr=get_cls('Scratch NN / scaled');svu=get_cls('Scratch SVM / unscaled');nnu=get_cls('Scratch NN / unscaled');l1=get_cls('LinearSVC L1');l2=get_cls('LinearSVC L2')
p(f"Scaling changes scratch SVM F1 from {f(svu['macro_f1'])} to {f(svr['macro_f1'])}; NN from {f(nnu['macro_f1'])} to {f(nnr['macro_f1'])}. NN train/dev F1 at final epoch {f(curves['NN'][-1]['train_f1'])}/{f(curves['NN'][-1]['val_f1'])}; SVM {f(curves['SVM'][-1]['train_f1'])}/{f(curves['SVM'][-1]['val_f1'])}. NN is more expressive but costs time and may overfit. LinearSVC L2 hinge sanity check uses C=1/(n*lambda); L1 squared-hinge yields {l1['nonzero_weights']} nonzero weights versus {l2['nonzero_weights']} L2. This contrast confounds penalty and hinge form due to solver support; it illustrates sparsity, not a pure controlled penalty experiment. Training times are environment-dependent.",'SmallCustom')

# MAIN 5
page(); title('Feedback, integration and reflection','C7-C9  |  Synthetic feedback; reproducibility; limitations')
h('Sentiment classification')
p('400 AI-authored short feedback sentences (200 positive and 200 negative) use 40 base template groups, ten variants each. Split by group: 24/8/8 groups (240/80/80 texts). Both classifier implementations are retrained on this task, with train-only TF-IDF or skip-gram Word2Vec (d=40, window=3, 25 epochs), using dev macro-F1 tuning. Tokenisation retains no/not/never/without and marks the next three content words with not_ to capture polarity reversal.')
tab(['Features','Classifier','Accuracy','Macro-F1','TN / FP / FN / TP'],[[z['features'],z['model'],f(z['accuracy']),f(z['macro_f1']),conf(z['confusion'])] for z in sentiment],[100,80,85,85,155])
p(f"Word2Vec mean test token coverage {stats['feedback']['word2vec_test_coverage']:.1%}; short-text sparsity and unfamiliar words can lead to zero or poorly informative vectors. Class balance is artificial, unlike most real feedback streams. Scope-based negation can fail across punctuation or complex clauses. Templates share designed polarity vocabulary, so even a group-disjoint score can overestimate performance on spontaneous text. The initial template version had low dev F1; subsequent variants were enriched with explicit sentiment vocabulary. Treat this as a test of the pipeline, not evidence of real-world performance.")
h('Integration and reproducibility')
p('Run rank.py with a JD file or string. It ranks the entire corpus and exports candidate IDs, TF-IDF/Word2Vec cosines, combined semantic score, skill coverage, matched/missing skills, and classifier probability. SVM scores are calibrated by logistic regression on development decisions; the NN probability is shown uncalibrated. Neither alters the ranking rule. Train.py recreates every final metric and figure from packaged data; requirements.txt pins Python dependencies, WordNet is bundled, seeds are fixed. Timing varies by machine.')
h('Limitations and risk')
p('Metadata labels can favour candidates by broad category rather than actual fit; there are no recruiter judgments, fairness annotations, or external test JDs. Candidate-wise splits avoid exact CV leakage, but near-duplicates and repeated language may remain. Privacy projection removes useful employer, experience duration and education information; sections are heuristic. The eight JDs are independently authored examples rather than verified external vacancies. Fuzzy matching can miss abbreviations and overmatch shared strings; lexicon is incomplete. Feedback is synthetic and cannot establish generalisation to real applicants. Use human review, never automated exclusion; evaluate accessibility, bias and real-label calibration before deployment.')
h('Reflection and model choice')
p(f"The best semantic representation is not necessarily the best skill-sensitive ranking. The scaled scratch SVM is the simpler, faster, interpretable baseline ({f(svr['macro_f1'])} test macro-F1), while the scaled NN achieved {f(nnr['macro_f1'])} using richer nonlinear interactions. Select by validation, not optimistic test inspection; spend effort on higher-quality recruiting labels, a larger vocabulary, and a truly unseen-JD evaluation rather than claiming real-world hiring performance. The separate decision log records the development changes and observed failures.")
h('Sources and implementation references')
p('Snehaan Bhawal, Resume Dataset, Kaggle: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset (downloaded 2026-12-16). WordNet, Princeton University: https://wordnet.princeton.edu/. Gensim Word2Vec: https://radimrehurek.com/gensim/models/word2vec.html. scikit-learn: https://scikit-learn.org/. Course brief: NLP Practical Assessment: Building a Job-Candidate Matching Engine.','SmallCustom')

# APPENDIX 1
page();title('Appendix A | Word2Vec experiments','All experiment configurations; development selection performed before held-out comparison')
tab(['Architecture','Dim','Win','Pooling','Dev MAP','Test MAP','Test P@10','NDCG@10'],[[z.architecture,z.dimension,z.window,z.pooling,f(z.dev_MAP),f(z.test_MAP),f(z['test_P@10']),f(z['test_NDCG@10'])] for _,z in rep.iterrows()],[83,38,38,111,58,58,60,59])
h('Selected embedding nearest-neighbour sanity checks')
prefix=f"{chosen['architecture']} d{chosen['dimension']} w{chosen['window']}"
for word in ['python','java','accounting','patient']:
    found=neighbours.get(prefix+' / '+word,[])
    p(f'<b>{word}:</b> '+(', '.join(f'{escape(w)} ({v:.2f})' for w,v in found) if found else 'OOV')+'.')
p('Neighbour checks are context associations, not proof of semantic equivalence. The complete JSON includes other settings and their neighbour lists. OOV handling and training-only corpus are described on page 2.','SmallCustom')

# APPENDIX 2
page();title('Appendix B | SVM convergence and regularisation','Learning-rate and regularisation diagnostic runs on the same features and development split')
tab(['Run','LR','Lambda','Start loss','Final loss','Dev F1','Weight norm'],[[z.run,f'{z.lr:g}',f'{z.lam:g}',f(z.start_loss),f(z.final_loss),f(z.dev_f1),f(z.weight_norm)] for _,z in diag.iterrows()],[125,60,60,65,65,65,65])
plot('svm_diagnostics.png',w=500)
p('High learning rate can oscillate or overshoot; extremely low rate changes weights too slowly. Comparing lambda=0 and large lambda reveals weight shrinkage and objective trade-offs. Objective values include the chosen regulariser and are not directly comparable across different lambda settings.')
h('Scratch shortlist learning curves')
plot('classifier_learning_curves.png',w=500)
p('Train versus development macro-F1 and objective loss reveal convergence and generalisation gap. Curves are logged per epoch in learning_curves.json. No test information is used to stop or tune training.','SmallCustom')

# APPENDIX 3
page();title('Appendix C | Feedback confusion matrices','Test set: 80 texts in eight held-out template groups')
plot('sentiment_confusion.png',w=430,h=365)
p('Confusion matrices use label order negative=0, positive=1. Rows are true classes; columns are predicted classes. Negative-to-positive errors are missed candidate complaints; positive-to-negative errors create unnecessary follow-up.')
h('Feedback learning curves')
plot('sentiment_learning_curves.png',w=500)
p('Synthetic template-based development curves are not a substitute for an externally sourced, independently labelled test.','SmallCustom')

# APPENDIX 4
page();title('Appendix D | Audited top-10 rankings','Held-out CV candidates for JD01 (IT) and JD02 (Engineering)')
for jd in ('JD01','JD02'):
    h(jd)
    e=errors[errors.jd_id==jd]
    tab(['Rank','ID','CV family','Proxy','Semantic','Skill','Fused','Sem rank','Skill rank'],[[z['rank'],z.candidate_id,cat(z.cv_family),z.label,f(z.semantic),f(z.skill_coverage),f(z.fused),z.semantic_rank,z.skill_only_rank] for _,z in e.iterrows()],[40,62,81,40,61,55,57,55,54])
p('Semantic and skill-only ranks are diagnostic counterfactual positions within the held-out candidate subset. A false positive is defined solely by the job-family proxy. Full matched/missing skill fields and diagnostics: results/top10_error_analysis.csv. Full-corpus scores (not a test set): results/all_candidate_rankings.csv.')
h('Artifact map')
p('candidate_splits.csv | labelled_pairs.csv | representation_comparison.csv | nearest_neighbors.json | skill_evaluation.csv | ranking_per_jd.csv | fusion_tuning.csv | svm_tuning.csv | nn_tuning.csv | classifier_metrics.json | sentiment_metrics.json | all_candidate_rankings.csv. The separate working Decision_Log.md is not included in this report.')
doc=SimpleDocTemplate(str(ROOT/'Report.pdf'),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=49,bottomMargin=48,title='Job-Candidate Matching Engine | NLP Practical Assessment',author='NLP assessment project',pageCompression=1)
doc.build(story,onFirstPage=draw_footer,onLaterPages=draw_footer)
print('Wrote',ROOT/'Report.pdf')
