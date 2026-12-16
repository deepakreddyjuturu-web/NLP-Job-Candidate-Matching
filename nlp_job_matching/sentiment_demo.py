"""Predict feedback sentiment and flag potential negative experiences."""
from pathlib import Path
import argparse, joblib
import numpy as np
from nlp import ROOT,tokenize,tfidf_transform,pool
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('text',nargs='?',default='I received no response after the interview.')
args=parser.parse_args()
a=joblib.load(ROOT/'results/sentiment_model.joblib'); tokens=[tokenize(args.text,negation=True)]
tf=tfidf_transform(a['tfidf'],tokens).toarray();w,cov=pool(a['word2vec'],tokens)
for name,(sc,m) in a['models'].items():
    x=sc.transform(tf if name.startswith('TF-IDF') else w)
    p=int(m.predict(x)[0])
    print(f'{name:17s}: {"positive" if p else "NEGATIVE - follow up"}')
print('Synthetic-feedback demo only; review text before taking action.')
