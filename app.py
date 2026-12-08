from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='SMS Spam Detection',page_icon='📩',layout='wide')
@st.cache_resource
def load_model(): return joblib.load(ROOT/'models/spam_model.joblib')
info=json.loads((ROOT/'reports/metrics.json').read_text())
st.title('Intelligent SMS Spam Detection')
st.caption('Tech4Youth ML/AI Capstone • Natural Language Processing')
page=st.sidebar.radio('Navigate',['Message classifier','Dataset overview','Model performance'])
if page=='Message classifier':
    st.subheader('Check an SMS message')
    example=st.selectbox('Try an example',['Custom message','Spam example','Ham example'])
    samples={'Custom message':'','Spam example':'Congratulations! You have won a free prize. Call now to claim your reward.','Ham example':'Hi, are we still meeting for lunch tomorrow?'}
    msg=st.text_area('Message',value=samples[example],key=example,height=150,max_chars=10000)
    if st.button('Analyse message',type='primary'):
        if not msg.strip(): st.warning('Please enter a message.')
        else:
            label=load_model().predict([msg])[0]
            if label=='spam': st.error('SPAM — potentially unwanted message')
            else: st.success('HAM — predicted legitimate message')
    st.info('Predictions are not guarantees of safety. Do not rely on this model alone to assess suspicious messages.')
elif page=='Dataset overview':
    a,b,c=st.columns(3); a.metric('Original messages',info['raw']); b.metric('Clean messages',info['clean']); c.metric('Spam messages',info['counts']['spam'])
    st.image(str(ROOT/'reports/class_distribution.png'))
    st.write('Blank messages, duplicate normalized texts and conflicting labels were excluded. The data is imbalanced, with more legitimate messages than spam.')
else:
    st.subheader('Validation model comparison')
    st.dataframe(pd.DataFrame(info['validation_metrics']).T[['accuracy','precision','recall','f1']].astype(float).style.format('{:.2%}'))
    st.image(str(ROOT/'reports/model_comparison.png'))
    st.subheader('Held-out test results: '+info['best'])
    for col,(name,val) in zip(st.columns(4),[(k,v) for k,v in info['test_metrics'].items() if k!='matrix']): col.metric(name.title(),f'{val:.2%}')
    st.image(str(ROOT/'reports/confusion_matrix.png'))
    st.write('False positives: 2; false negatives: 10. Missed spam includes conversational messages and unusual promotional wording.')
