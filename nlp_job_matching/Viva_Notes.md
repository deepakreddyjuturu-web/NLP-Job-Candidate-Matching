# 10-minute viva preparation

This guide is for review and learning, not a substitute for running and understanding the project. Open the source files in VS Code and practise explaining each decision in your own words.

## 1. One-minute overview
The business problem is to rank candidate CVs for a specific job description and flag negative feedback. I represented text using TF-IDF and Word2Vec, recognised explicit skills with lexical matching, then combined semantic and skill scores. I trained a linear SVM and a small neural network from scratch for binary shortlist decisions and retrained both for sentiment. Job-family labels are convenient but imperfect proxies.

## 2. Data and leakage
- **Where did the data come from?** Kaggle Snehaan Bhawal Resume Dataset, 2,484 original rows. The final corpus has 916 anonymised projected CVs from eight families. The 8 job descriptions were written as realistic anonymous briefs; 400 feedback texts and 130 skill pairs were explicitly authored.
- **Why split by candidate, not by pair?** Each candidate creates eight pairs. Random pair splitting can let the same CV into train and test and falsely inflate results. The fixed stratified candidate split is 549 train, 183 development, 184 test.
- **What does the label mean?** Same job-family category = 1, otherwise = 0. It is NOT actual recruiter suitability. Example: an IT professional with engineering experience can be a good engineering applicant even when proxy label says 0.
- **Why remove or mask personal data?** To avoid retaining names/contact details and identifiers in the submission. Broad skill vocabulary intentionally loses some context.

## 3. TF-IDF versus Word2Vec
- TF-IDF = term frequency × inverse document frequency. A common word across all documents is less informative. Cosine measures the angle between normalised vectors, not raw length.
- CBOW predicts a centre word from neighbouring words. Skip-gram predicts neighbours from the centre word. The pipeline trains both using Gensim on training CVs only, two sizes and two windows; dev MAP picked Skip-gram, 80 dimensions, window 7, mean pooling.
- Mean pooling averages word vectors. TF-IDF-weighted mean repeats each token with its training IDF weight, giving term-frequency × IDF. OOV tokens are skipped; if none recognised, use a zero vector.
- Nearest neighbours are associations learned from CV context, not necessarily synonyms. See results/nearest_neighbors.json.

## 4. Skill matching and ranking
- Lexicon maps aliases such as Python3 → Python and sklearn → scikit learn. Java and JavaScript are separate, as are SQL (language) and MySQL (DBMS).
- Levenshtein ratio captures edit differences; trigram Jaccard compares common character triples. Exact aliases are matched first. Both thresholds must pass for fuzzy matching.
- Skill coverage = matched JD skills ÷ known JD skills. The 130-pair reference test yielded precision 96.6%, recall 86.2%. False positives can arise from similar spellings; unseen abbreviations cause false negatives.
- Final ranking score = 0.95 × semantic similarity + 0.05 × skill coverage. Semantic = average of TF-IDF cosine and shifted Word2Vec cosine. Validation chose 0.05 among genuine nonzero fusion choices; zero-skill was better on dev, so acknowledge explicit skills are weak.
- Precision@10 counts relevant hits in the top 10 / 10. Recall@10 counts those hits / all relevant held-out CVs. MAP averages AP; NDCG rewards higher relevant ranks; MRR rewards first relevant rank.
- Check results/top10_error_analysis.csv: ID CV0758 in JD01 is engineering but shares IT vocabulary, and ID CV0148 in JD02 is IT with engineering-related overlapping skills. Job-family proxy may be wrong.

## 5. Scratch SVM: explain models.py
For label y ∈ {-1,+1}, SVM decision = w·x+b.
Loss = λ/2 ||w||² + mean(weight × max(0,1-y score)).
For an active margin (y score < 1), hinge contribution gradient w.r.t. w is -weight*y*x and w.r.t. b is -weight*y; otherwise zero. Add λw to the weight gradient. Take the average across the mini-batch and subtract learning rate times the gradient. L2 shrinks weights, large λ can underfit. L1 can drive weights exactly to zero; the sklearn L1 comparison uses squared hinge and is not a pure controlled comparison.
- Too-large learning rate can overshoot; too-small learning rate moves too slowly.
- SVM score is not a probability; separate logistic calibration on development predictions produces the demo probability.

## 6. Scratch neural network: explain backpropagation
1. z1 = XW1+b1
2. h = ReLU(z1) = max(0,z1)
3. z2 = hW2+b2
4. p = sigmoid(z2), then weighted binary cross-entropy.
5. The BCE derivative and sigmoid derivative cancel to give dz2 = weight*(p-y)/batch_size.
6. dW2 = h.T @ dz2 + lambda*W2; db2 = sum(dz2)
7. dz1 = (dz2 @ W2.T) * (z1>0) by the chain rule.
8. dW1 = X.T @ dz1 + lambda*W1; db1 = sum(dz1).
9. Adam uses moving averages of gradients and squared gradients to update parameters.
NN can model nonlinear relationships, but is slower and can overfit. Compare the learning curves and scaling experiments before claiming one is better.

## 7. Feedback sentiment
The same SVM and NN training classes are reused for sentiment with separate fitted TF-IDF and Word2Vec representations. 400 synthetic texts, 200/class; split by the 40 template groups rather than random text variants. Negation handling retains no/not/never/without and prefixes the next three content words with not_. This is heuristic. The initial text generation had low development F1; revised shared sentiment vocabulary supports learning. Synthetic test performance does NOT prove real candidate performance; real text may have sarcasm, rare wording, imbalance and different domains.

## 8. Know these files
prepare_data.py: dataset creation, privacy projection; nlp.py: clean/tokenise/lemmatise, skill matching, TF-IDF/Word2Vec; models.py: scratch math; ranking.py: metrics and shared features; train.py: experimental runs; rank.py: CLI shortlist; sentiment_demo.py: feedback flags; make_report.py: results-driven report generator; results/: outputs.

## 9. Try answering without looking
1. Why can a candidate-disjoint evaluation still be biased?
2. Why should IDF and embedding vocabulary use only train data?
3. What is cosine similarity and why normalise?
4. Explain OOV handling and why weighted pooling might help.
5. Derive hinge loss subgradient and explain the margin indicator.
6. Derive the hidden-layer gradient using the chain rule.
7. Why use macro-F1 with imbalance?
8. Why is the skill weight small, and why is classifier probability not final rank?
9. Explain two actual failure cases using the score breakdown.
10. What would you do before deploying this in a real hiring process?

Suggested improvement: obtain independent recruiter judgments, blind new JDs and applicants, then test fairness, calibration and performance on real anonymised feedback.
