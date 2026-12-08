import numpy as np
from pathlib import Path
import json, re
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
ROOT=Path(__file__).resolve().parent

def load_data():
    raw=pd.read_csv(ROOT/'data/spam.csv',encoding='latin1')
    df=raw[['v1','v2']].rename(columns={'v1':'label','v2':'text'}).dropna()
    df['text']=df.text.str.strip()
    df=df[df.text.ne('') & df.label.isin(['ham','spam'])].copy()
    df['key']=df.text.str.lower().str.replace(r'\s+',' ',regex=True)
    df=df[~df.key.isin(df.groupby('key').label.nunique().loc[lambda x:x>1].index)].drop_duplicates('key')
    return raw,df

def train():
    raw,df=load_data()
    X_dev,X_test,y_dev,y_test=train_test_split(df.text,df.label,test_size=.2,random_state=42,stratify=df.label)
    X_train,X_val,y_train,y_val=train_test_split(X_dev,y_dev,test_size=.25,random_state=42,stratify=y_dev)
    algorithms={'Naive Bayes':MultinomialNB(),'Logistic Regression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),'Linear SVM':LinearSVC(class_weight='balanced',random_state=42)}
    def metrics(y,p):
        return dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,pos_label='spam',zero_division=0),recall=recall_score(y,p,pos_label='spam',zero_division=0),f1=f1_score(y,p,pos_label='spam',zero_division=0),matrix=confusion_matrix(y,p,labels=['ham','spam']).tolist())
    results={}; pipes={}
    for name,algo in algorithms.items():
        pipe=Pipeline([('tfidf',TfidfVectorizer(lowercase=True,strip_accents='unicode',token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2),min_df=2,sublinear_tf=True)),('classifier',algo)])
        pipe.fit(X_train,y_train); pipes[name]=pipe; results[name]=metrics(y_val,pipe.predict(X_val))
    best=max(results,key=lambda n:results[n]['f1']); model=pipes[best]; model.fit(X_dev,y_dev); pred=model.predict(X_test); test=metrics(y_test,pred)
    joblib.dump(model,ROOT/'models/spam_model.joblib',compress=3)
    errors=pd.DataFrame({'text':X_test,'actual':y_test,'predicted':pred}); errors=errors[errors.actual!=errors.predicted]; errors.to_csv(ROOT/'reports/errors.csv',index=False)
    info=dict(raw=len(raw),clean=len(df),counts=df.label.value_counts().to_dict(),train=len(X_train),validation=len(X_val),test_size=len(X_test),validation_metrics=results,best=best,test_metrics=test)
    (ROOT/'reports/metrics.json').write_text(json.dumps(info,indent=2))
    pd.DataFrame(results).T[['accuracy','precision','recall','f1']].astype(float).plot.bar(rot=0,ylim=(0,1.05)); plt.ylabel('Score'); plt.tight_layout(); plt.savefig(ROOT/'reports/model_comparison.png'); plt.close()
    ConfusionMatrixDisplay(confusion_matrix=np.array(test['matrix']),display_labels=['Ham','Spam']).plot(cmap='Blues'); plt.tight_layout(); plt.savefig(ROOT/'reports/confusion_matrix.png'); plt.close()
    df.label.value_counts().plot.bar(rot=0); plt.ylabel('Messages'); plt.tight_layout(); plt.savefig(ROOT/'reports/class_distribution.png'); plt.close()
    print(json.dumps(info,indent=2)); print(errors.head(10).to_string(index=False))
if __name__=='__main__': train()
