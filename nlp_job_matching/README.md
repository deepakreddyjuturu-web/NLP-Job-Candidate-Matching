# Job–Candidate Matching Engine
NLP practical assessment — reproducible Python project (C1–C9).

## Open and run in Visual Studio Code (Windows)

1. Extract the ZIP. Open the **nlp_job_matching** folder in VS Code (File → Open Folder).
2. Install **Python 3.12 (64-bit)** and the official Microsoft Python extension if needed.
3. Terminal → New Terminal. Run these commands from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe rank.py --jd-file data/example_jd.txt --top 10
```

The packaged model is already trained, so the first demo needs no training or Kaggle login after installation. The terminal prints the top 10 and saves `results/demo_shortlist.csv` with matched/missing skills.

**Reproduce everything from the packaged data:**

```powershell
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe make_report.py
.\.venv\Scripts\python.exe rank.py --jd-file data/example_jd.txt --top 10
```

Linux/macOS: use `python3.12 -m venv .venv`, then replace the Windows executable path with `.venv/bin/python`. Training may take several minutes. Timings are hardware dependent; the seed, split, vocabulary and hyperparameters are fixed. The code sets CPU BLAS threads to one for repeatability. Do not edit the test split or use it for tuning.

### Try a new job description
Create a file called `my_jd.txt` in the project folder and paste the job description into it. Then run:

```powershell
.\.venv\Scripts\python.exe rank.py --jd-file my_jd.txt --top 5
.\.venv\Scripts\python.exe sentiment_demo.py "I did not receive any update after the interview."
```

Alternatively use `--jd "Seeking a systems specialist with Linux, SQL and networking experience"`. For all 916 ranked candidates, use `--top 916 --output results/custom_ranking.csv`.

### Data provenance
- **CVs:** Kaggle [Resume Dataset (Snehaan Bhawal)](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset), downloaded 2026-12-16. Source CSV contains 2,484 records in 24 categories. Selected eight relevant categories; 916 unique CVs after exact deduplication and privacy projection. The original source SHA-256 and retrieval URL are in `data/provenance.json`.
- Privacy: raw source resumes can contain personal details. Raw records are deliberately **not included**. `prepare_data.py` removes URLs/email and projects text onto an allowlist of generic professional words and skill tokens, dropping unique names, organisation/site identifiers, numbers and contact information. Candidate IDs are newly assigned. Section parsing is heuristic and some meaningful information is lost. No initials, names, original IDs, contact details or source full-text are used as model fields. Anonymisation is conservative text minimisation, not a proof of irreversible anonymisation.
- **JDs:** eight independently authored, realistic anonymous job briefs, 200–400 words, one per selected category; these are not copied from LinkedIn. They illustrate typical duties, skills, experience and education. Relevant role metadata forms a proxy label. They are not verified employer vacancies.
- **Feedback:** 400 AI-authored positive/negative sentences, 40 distinct base templates × 10 situational variants, with shared polarity adjectives in balanced sentence frames. Group-disjoint split avoids repeating the same stem across splits; labels reflect intended sentiment, not real applicant sentiment.
- **Skill pairs:** 130 explicitly authored reference labels, covering canonical variants, misspellings, related-but-distinct skills and hard negatives. SQL the language and MySQL the platform are treated as different skills; Java and JavaScript are different. Some related tools are grouped as role-specific equivalences; this policy is subjective. Review the labels as the individual assessor may use a different definition.
- To rebuild the packaged anonymous CV dataset from source, download the dataset via Kaggle, extract `Resume/Resume.csv` into a temporary directory outside the project, then run `python prepare_data.py --kaggle-csv "path/to/Resume.csv"`. Never submit the original raw CSV/PDFs. The included projected data avoids any need to redownload the original.

### Project map
| File / folder | Contents |
| --- | --- |
| `data/cvs.csv` | anonymised Kaggle-derived text, structured sections + independent category |
| `data/jobs.csv` | eight labelled JD briefs and parsed sections |
| `data/feedback.csv`, `skill_pairs.csv` | synthetic feedback and explicitly labelled skill evaluation set |
| `data/nltk_data/` | bundled WordNet for offline lemmatisation (license inside archive) |
| `prepare_data.py`, `nlp.py` | C1 privacy projection, data generation, cleaning, tokenisation, WordNet lemmatisation; C2 representations; C3 skills |
| `ranking.py`, `train.py` | C4 ranking metrics, fusion, model experiments C1–C7 |
| `models.py` | scratch linear SVM and two-layer neural network (NumPy) |
| `rank.py`, `sentiment_demo.py` | C8 inference demos |
| `results/` | measured CSV/JSON outputs, figures, trusted locally generated model artifacts |
| `make_report.py`, `Report.pdf` | C9 dynamically built report, 5 pages plus appendix |
| `Decision_Log.md` | separate dated development/decision log |
| `Viva_Notes.md` | study guide to explain code, maths and limitations |

### Experimental protocol
60/20/20 stratified candidate split (seed 42), before forming eight JD pairs per candidate; no CV candidate crosses partitions. Each job family matches a positive label, others negative. Train-only vocabulary/IDF and word2vec. Validation chooses Word2Vec settings, a genuine nonzero fusion weight, SVM/NN hyperparameters; test used for reported comparisons. All eight JDs are shared across candidate splits, so this is not evaluation on unseen jobs. Repeated raw resumes were removed before splitting. Near duplicates are not fully eliminated. Feedback uses the same fixed seed and splits by template group. No pretrained embeddings, transformers or LLM APIs are used.

### What the scores mean
- TF-IDF cosine and Word2Vec cosine are calculated separately.
- Semantic similarity: mean of TF-IDF cosine and shifted Word2Vec cosine (mapped to 0–1).
- Skill match score: matched JD skills / number of recognised JD skills; zero if none recognised.
- Final ranking score: validation-tuned mixture of semantic and skill scores; see `fusion_tuning.csv`.
- Classifier probability: SVM decision calibrated with logistic regression using the development labels. The benchmark labels reflect job-family metadata rather than true recruiter suitability. Probabilities are not externally validated; the NN probability is uncalibrated. Neither probability is used to change the ranking rule.
- The model is research/educational only. It must not be used to automatically accept or reject real candidates.

### Reproducibility and references
- Python 3.12; dependencies pinned in requirements.txt; seeds fixed to 42; Word2Vec single worker and deterministic stable hash; test only for evaluation. Models are local Joblib files; do not load untrusted substituted artifacts.
- Kaggle: Snehaan Bhawal, Resume Dataset (https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset).
- Gensim Word2Vec: https://radimrehurek.com/gensim/models/word2vec.html
- WordNet (Princeton University), bundled NLTK corpus: https://wordnet.princeton.edu/
- scikit-learn TF-IDF/LinearSVC metrics: https://scikit-learn.org/
- Assessment PDF: NLP Practical Assessment: Building a Job–Candidate Matching Engine (provided brief).

### Exploratory version
The final data uses feedback style v2. The exploratory run (v1 feedback stems plus contexts) struggled on unseen template groups and is archived under results/exploratory/. To reproduce v1, run python prepare_data.py --feedback-style v1 then python train.py; this overwrites the active outputs, so do it in a separate project copy. Run python prepare_data.py and python train.py to restore v2. V1 fusion grid includes the pure semantic baseline; final grid adds .05 and .10, with the selected weight constrained to be nonzero. V1 test measurements were observed during exploration, so v2 remains an internal, iterated synthetic test rather than a pristine external evaluation.

### Quick verification
Run python test_pipeline.py to validate dataset counts, group isolation, metric calculations, model learning on a toy problem, and inference consistency with the saved all-candidate rankings.
