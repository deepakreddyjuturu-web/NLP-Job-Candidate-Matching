# Decision log (working record)
**Date:** 16 December 2026  
This log records the development work performed for the supplied assessment. It is separate from the report. It should be reviewed and extended with the student's own verification and reflection before submission.

| Date | Tried / observation | Decision / changed |
|---|---|---|
| 16 Dec 2026 | Read the assessment: nine components, individual viva, no pretrained transformer embeddings, no real personal data. | Use a classic NLP pipeline, local Python scripts, reproducible CSV/JSON evidence, separate report and decision log. |
| 16 Dec 2026 | Kaggle JillaniSoftech Updated Resume Dataset downloaded: 962 rows but only 166 unique resume texts. Repeated entries would distort evaluation and potentially leak if split by pair. | Rejected as the primary dataset. Retrieved Snehaan Bhawal Resume Dataset instead (2,484 records). Selected eight coherent job families, exact-deduped, projected text to professional vocabulary and assigned new IDs. 916 CVs retained. |
| 16 Dec 2026 | Real source CVs contain private-identifying details and flattened headings. Full-text redistribution was inappropriate for the brief. | Exclude raw file/IDs. Use conservative allowlist projection with no source numbers, contact or names; parse four sections heuristically. Trade-off: privacy vs rich text and experience details. |
| 16 Dec 2026 | Eight standardised role briefs needed; actual postings can contain company-specific details. | Authored 8 anonymous realistic 200–400 word briefs with skills/experience/education headings. These are not verified employer posts; disclose in report. |
| 16 Dec 2026 | WordNet NLTK automatic downloader was refused by the environment's proxy security configuration. | Retrieved the known public WordNet corpus archive directly and bundled it, avoiding runtime download. Fixed all random seeds (42), Word2Vec single worker and stable hash. |
| 16 Dec 2026 | Candidate category labels yield one positive and seven negative pairs per CV; random pair split would leak candidates. | Stratified 60/20/20 candidate split before constructing model features. Train-only representations and StandardScaler. Weighted training objectives; macro-F1 as dev selection score. |
| 16 Dec 2026 | Ran 8 CBOW/skip-gram combinations and compared two pooling strategies per model. Validation selected skip-gram d=80/window=7/mean pooling. | Keep every run, neighbour check and OOV coverage. Word2Vec does not reliably equate synonyms in restricted corpus. |
| 16 Dec 2026 | Skill matcher initial evaluation (130 explicit labels) had 63 TN, 2 FP, 9 FN, 56 TP. Examples: “acct payable” and “fin reporting” were missed; “medical terminology” and “technical terminology” wrongly matched. | Preserve failures rather than tuning on reference test pairs. Canonical alias and guard policy explicitly distinguishes SQL/MySQL and Java/JavaScript. Recognise that reference equivalences need human review. |
| 16 Dec 2026 | First fusion grid selected skill weight zero by dev MAP; removing skill contribution violates C4's fusion requirement. | Added finer 0.05 and 0.10 grid points and selected the best genuine fusion (0<a<1). Final a=0.05; report zero-weight baseline honestly. Store initial grid in results/exploratory/. |
| 16 Dec 2026 | First synthetic feedback version used 40 base stems × 10 contexts; unseen template stems produced weak dev macro-F1 (about .18–.27). | Add shared polarity adjectives in balanced sentence frames to make short texts lexically learnable, with same class-balanced group split. Record v1 results and reproducible generation option. V2 is an iterated synthetic internal benchmark, not external confirmation. |
| 16 Dec 2026 | Scratch SVM high LR oscillated; very low LR optimised slowly; large lambda reduced weight norm. Standardisation helped both SVM and NN. | Compare tuned scratch SVM to LinearSVC, plus L1 squared hinge comparison; keep diagnostics and losses. NN uses manual ReLU/sigmoid backprop with Adam; no sklearn NN core. |
| 16 Dec 2026 | Final ranking evaluation shows fusion does not beat every baseline on every metric. Some top matches cross job families despite shared skills. | Keep TF-IDF, Word2Vec, skill-only, and fused metrics; analyse all top-10 ranks of two preselected JDs. Explain proxy-label limitations. |
| 16 Dec 2026 | Run the final pipeline, export trained artifacts, validate inference and build PDF from results. | Package privacy-projected data, scripts, evidence, offline lemmatisation corpus, report (5 main pages plus appendix), README and this log. |

## Student verification / add your entry after running
- Date and machine:
- What commands I ran:
- What output matched/differed:
- Which code/decision I can explain in the viva:
- What I would improve:
