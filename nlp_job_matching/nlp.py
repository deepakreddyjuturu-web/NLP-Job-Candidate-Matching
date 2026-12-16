"""Text processing, privacy-safe projection, skill matching and representations."""
from pathlib import Path
from functools import lru_cache
import os, re, unicodedata, hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from gensim.models import Word2Vec
import nltk
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parent
SEED = 42
nltk.data.path.insert(0, str(ROOT / 'data/nltk_data'))
LEM = WordNetLemmatizer()
# Domain lexicon: products, technologies and work activities (not people or organisations).
LEXICON = {
'python':['python3','python 3','py'], 'scikit learn':['scikit-learn','sklearn','scikit learn'],
'sql':['structured query language'], 'mysql':['my sql'], 'postgresql':['postgres','postgre sql'],
'java':['java se','java programming'], 'javascript':['java script','js','ecmascript'],
'c++':['cpp'], 'c#':['c sharp'], 'html':['html5'], 'css':['css3'],
'linux':['unix'], 'aws':['amazon web services'], 'azure':['microsoft azure'],
'network security':['cybersecurity','cyber security'], 'technical support':['tech support','it support'],
'troubleshooting':['trouble shooting'], 'active directory':['ad administration'],
'git':['version control'], 'docker':['containerization'], 'excel':['ms excel','microsoft excel'],
'data analysis':['data analytics'], 'financial analysis':['financial modelling','financial modeling'],
'accounting':['accountancy'], 'bookkeeping':['book keeping'], 'payroll':['pay roll'],
'accounts payable':['ap processing'], 'accounts receivable':['ar processing'], 'reconciliation':['reconcile accounts'],
'general ledger':['gl accounting'], 'tax compliance':['taxation'], 'auditing':['audit'],
'budgeting':['budget management'], 'forecasting':['financial forecast'], 'risk management':['risk assessment'],
'financial reporting':['financial statements'], 'investment analysis':['investment research'],
'customer service':['customer support'], 'sales':['selling'], 'negotiation':['negotiating'],
'crm':['customer relationship management','salesforce'], 'lead generation':['prospecting'],
'market research':['market analysis'], 'account management':['client management'],
'presentation':['public speaking'], 'recruitment':['talent acquisition','hiring'], 'onboarding':['on boarding'],
'employee relations':['staff relations'], 'hris':['human resources information system'],
'performance management':['performance review'], 'training':['staff development'],
'benefits administration':['employee benefits'], 'employment law':['labor law','labour law'],
'patient care':['clinical care'], 'medical records':['health records','ehr','emr'],
'vital signs':['vitals'], 'infection control':['infection prevention'],
'clinical documentation':['clinical records'], 'patient safety':['healthcare safety'],
'medical terminology':['clinical terminology'], 'care planning':['care plan'],
'lesson planning':['lesson plan'], 'classroom management':['class management'],
'curriculum development':['curriculum design'], 'student assessment':['student evaluation'],
'differentiated instruction':['differentiation'], 'instructional technology':['educational technology','edtech'],
'communication':['interpersonal communication'], 'special education':['special needs education'],
'cad':['computer aided design','autocad'], 'solidworks':['solid works'], 'project management':['project planning'],
'quality control':['quality assurance','qc','qa'], 'manufacturing':['production engineering'],
'root cause analysis':['rca'], 'process improvement':['continuous improvement','lean'],
'technical drawing':['engineering drawing'], 'safety compliance':['workplace safety'],
'mechanical design':['mechanical engineering'], 'testing':['test execution'], 'documentation':['document control'],
'statistics':['statistical analysis'], 'machine learning':['ml'], 'teamwork':['team work'],
'problem solving':['problem-solving'], 'report writing':['reporting'], 'scheduling':['schedule management'],
}
ALIAS = {a: c for c, aa in LEXICON.items() for a in [c] + aa}
# Only generic work-related tokens survive CV projection. This removes names, locations,
# contacts, dates/IDs, employer and school names rather than attempting to retain them.
GENERIC = '''
ability accuracy accurate achieve achievement action activity actual additional administration
administrative administrator advanced advice advisor analysis analyst analytical application applied
apply approach appropriate area arrange assess assessment assist assistance assistant associate
attention audit authorized automated automation available bachelor basic benefit business budget build
building calculation calendar candidate capacity case certificate certification charge check client
clinical close coach collaboration collection college commercial commitment communicate communication
company compile complete compliance computer conduct configuration configure conflict coordinate
coordination cost counseling creative critical current curriculum customer daily dashboard database
degree deliver delivery department design detail develop development device diagnostic digital diploma
direct direction director distribution document documentation drive duty educate education effective
effectiveness efficiency efficient electronic employee employment engineer engineering enhance ensure
enterprise equipment error evaluate evaluation event evidence excellent execute executive experience
expert expertise facility finance financial follow forecast form framework function general generate
goal graduate group guidance handle health healthcare help high history human identify implement
implementation improve improvement incident individual information infrastructure initiative
inspection install installation institution instruction instructor insurance inventory investigate issue
job knowledge lead leader leadership learning level license maintain maintenance manage management
manager manual market marketing master material measure measurement medical meeting member method
metric monitor monthly motivate network new note objective office operate operation operational
organization organizational outcome output oversee participant partner patient payment people plan
planning policy position prepare preparation present presentation prevent procedure process
processing product professional profile program programming project promote provide purchase
qualification quality record recruit recruitment reduce regulatory relationship relevant reliable
requirement research resolve resource responsibility result review risk role routine safe safety
schedule school science service session setting skill solution software standard statement
strategy strong student study subject submit success support system task teach teacher teaching
team technical technician technology test testing time tool track train training transaction
transfer troubleshoot university update user utilize value vendor verify visit weekly work worker
workflow workplace written year month day hour accounting account accountant payable receivable
bank banking investment portfolio ledger reconciliation reconcile tax payment invoice billing
bookkeeping financial balance cash expense revenue profit loss credit debit payroll budget
fund equity asset liability statement spreadsheet excel analysis reporting forecast forecasting
sales retail prospect prospecting pipeline revenue quota target lead conversion negotiation
customer satisfaction retention relationship territory account selling sale advertising campaign
product demonstration market competitor contract proposal order renewal
employee personnel staffing recruit recruiter hiring hire interview candidate applicant onboarding
orientation employee benefit compensation talent acquisition retention engagement discipline
grievance labor labour legal employment performance appraisal diversity inclusion training coaching
nurse nursing healthcare patient clinical care examination treatment medication diagnosis physician
hospital clinic emergency therapy therapeutic infection prevention hygiene monitoring referral
medical medicine vital sign rehabilitation procedure ethical consent confidentiality
lesson classroom education educational pedagogy curriculum literacy numeracy mathematics
assessment grade grading learning instruction instructional differentiating differentiated pupil
student parent academic attendance behavior behaviour teaching classroom science reading writing
history english classroom tutor tutoring teacher tutoring
engineer engineering mechanical electrical civil drawing diagram schematic prototype assembly
manufacturing production material machine machining equipment maintenance fabrication inspection
design modeling modelling simulation process plant industrial quality tolerance validation
technical specification testing reliability mechanical improvement lean safety root cause
network server system hardware software database operating installation desktop security
access incident ticket support troubleshooting backup recovery cloud virtualization configuration
deployment scripting programming code algorithm web application firewall router switch
protocol connectivity wireless windows linux infrastructure patch remote helpdesk
data science numerical statistics statistic statistical regression classification model modeling
machine learning algorithm visualization prediction experiment metric sample feature dataset
analysis analyse analyze analyst quantitative graph chart label segment customer data
accountable achievements responsibilities accomplishments qualification qualifications summary
not no never without familiar proficient experienced skilled trained knowledge use using
worked working project projects skills experience education professional
'''.split()
SAFE = set(GENERIC) | {t for a in ALIAS for t in re.findall(r'[a-z][a-z0-9+#]*', a)}
# No source IDs, employer names, full names, phone/email or locations are retained.
TOKEN_RE = re.compile(r"[a-z][a-z0-9+#]*(?:'[a-z]+)?")
STOP = set(ENGLISH_STOP_WORDS) - {'not','no','never','without'}
KEEP_EXACT = {t for a in ALIAS for t in TOKEN_RE.findall(a)}
@lru_cache(maxsize=60000)
def lemma(t):
    if t in KEEP_EXACT or t in {'not','no','never','without'}: return t
    # Prefer plausible noun inflections and then verb inflections.
    n=LEM.lemmatize(t,'n')
    if n!=t: return n
    if t.endswith(('ing','ed','ies','es','s')): return LEM.lemmatize(t,'v')
    return t

def raw_tokens(txt):
    txt=unicodedata.normalize('NFKC',str(txt)).lower().replace('’',"'")
    txt=re.sub(r"\b(\w+)n't\b",r'\1 not',txt)
    txt=re.sub(r'https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-z]+',' ',txt)
    return TOKEN_RE.findall(txt)

def tokenize(txt, negation=False):
    tokens=[lemma(t) for t in raw_tokens(txt)]
    if not negation: return [t for t in tokens if t not in STOP and len(t)>1]
    result=[]; remaining=0
    for t in tokens:
        if t in {'not','no','never','without'}:
            result.append(t); remaining=3
        elif t not in STOP and len(t)>1:
            result.append('not_'+t if remaining else t)
            if remaining: remaining-=1
    return result

def project_text(txt):
    return ' '.join(t for t in raw_tokens(txt) if t in SAFE or lemma(t) in SAFE)

HEADINGS=re.compile(r'(?i)\b(professional summary|career summary|summary|highlights|skills|skill set|technical skills|professional experience|work experience|experience|employment history|education and training|education|certifications|accomplishments)\b')
def section_cv(txt):
    # Source text is flattened. Heading matches are heuristic, not definitive.
    parts=HEADINGS.split(str(txt)); out={'free_text':[], 'skills':[], 'experience':[], 'education':[]}
    out['free_text'].append(parts[0])
    for h, p in zip(parts[1::2],parts[2::2]):
        h=h.lower()
        k='skills' if 'skill' in h or h=='highlights' else 'experience' if 'experience' in h or 'employment' in h else 'education' if 'education' in h or 'certification' in h else 'free_text'
        out[k].append(p)
    return {k:project_text(' '.join(v)) for k,v in out.items()}

def section_jd(txt):
    """Recognize the explicit headings in our job briefs (custom JDs may be free text)."""
    out={k:[] for k in ('free_text','skills','experience','education')}; key='free_text'
    for line in txt.splitlines():
        heading,sep,rest=line.partition(':')
        if sep and heading.lower().strip() in out:
            key=heading.lower().strip(); out[key].append(rest)
        else: out[key].append(line)
    return {k:' '.join(v) for k,v in out.items()}

def norm_skill(t):
    t=re.sub(r'[^a-z0-9+# ]',' ',str(t).lower())
    return ' '.join(t.split())

def lev_ratio(a,b):
    # Normalized edit similarity (insert/delete/substitute costs all 1).
    if not a or not b: return float(a==b)
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1): curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=curr
    return 1-prev[-1]/max(len(a),len(b))
def trigram_jaccard(a,b):
    a='  '+a+'  '; b='  '+b+'  '
    x={a[i:i+3] for i in range(len(a)-2)}; y={b[i:i+3] for i in range(len(b)-2)}
    return len(x&y)/len(x|y) if x|y else 0.
CANON={norm_skill(a):c for a,c in ALIAS.items()}
# Do not link programming languages or database platforms just because strings overlap.
DISTINCT=[{'java','javascript'},{'sql','mysql'},{'sql','postgresql'},{'mysql','postgresql'},{'c++','c#'}]
def skill_compare(a,b):
    a,b=norm_skill(a),norm_skill(b)
    ca,cb=CANON.get(a,a),CANON.get(b,b)
    l,j=lev_ratio(ca,cb),trigram_jaccard(ca,cb)
    if ca==cb: return 1,l,j
    if any({ca,cb}<=x for x in DISTINCT): return 0,l,j
    if a in CANON and b in CANON: return 0,l,j
    return int(l>=.78 and j>=.40),l,j

PATTERNS={c:re.compile(r'(?<![a-z0-9+#])(?:'+'|'.join(re.escape(norm_skill(a)) for a in sorted([c]+v,key=len,reverse=True))+r')(?![a-z0-9+#])') for c,v in LEXICON.items()}
SINGLE=[(a,c) for a,c in CANON.items() if ' ' not in a and len(a)>=5]
@lru_cache(maxsize=60000)
def fuzzy_word(w):
    if w in CANON: return CANON[w]
    scores=[]
    for a,c in SINGLE:
        if abs(len(w)-len(a))<=2 and w[0]==a[0]:
            pred,l,j=skill_compare(w,a)
            if pred: scores.append((l+j,c))
    return max(scores)[1] if scores else None

@lru_cache(maxsize=4096)
def extract_skills(text):
    t=norm_skill(text)
    found={c for c,p in PATTERNS.items() if p.search(t)}
    # Single-token fuzzy scan; multiword phrases use exact aliases.
    for w in set(t.split()):
        if len(w)>=5:
            c=fuzzy_word(w)
            if c: found.add(c)
    return frozenset(found)

def skill_features(cv,jd):
    matched=cv&jd
    return len(matched)/max(1,len(jd)),len(matched)/max(1,len(cv|jd)),len(matched)

def stable_hash(s): return int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)
def tfidf_fit(token_lists, max_features=6000):
    v=TfidfVectorizer(analyzer=str.split,min_df=2,max_features=max_features,sublinear_tf=True)
    return v.fit([' '.join(t) for t in token_lists])
def tfidf_transform(v, token_lists): return v.transform([' '.join(t) for t in token_lists])
def word2vec_fit(tokens, sg=0, dim=60, window=5, epochs=10):
    return Word2Vec(sentences=tokens,vector_size=dim,window=window,sg=sg,min_count=2,workers=1,epochs=epochs,seed=SEED,hashfxn=stable_hash)
def pool(model,tokens,idf=None):
    vectors=[]; counts=[]
    for ts in tokens:
        words=[w for w in ts if w in model.wv]
        counts.append(len(words)/max(1,len(ts)))
        if not words: vectors.append(np.zeros(model.vector_size,dtype=np.float32)); continue
        ww=np.array([idf.get(w,0.) if idf else 1. for w in words])
        if not ww.any(): ww=np.ones(len(words))
        vectors.append(np.average(model.wv[words],axis=0,weights=ww))
    return normalize(np.asarray(vectors,dtype=np.float32)),np.asarray(counts)
