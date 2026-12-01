import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Should We Email This Customer?", layout="centered")

CSV = "hillstrom.csv"   # <-- make sure your CSV is named this (or change it here)
FEATURES = ['recency','history','mens','womens','newbie','zip_code','channel','history_segment']

@st.cache_resource          # trains once, then stays fast
def load_and_train():
    df = pd.read_csv(CSV)
    train = df[df['segment'].isin(['Mens E-Mail','No E-Mail'])].copy()
    train['treatment'] = (train['segment'] == 'Mens E-Mail').astype(int)
    Xtr = pd.get_dummies(train[FEATURES])

    # the two advisors
    m_email = RandomForestClassifier(n_estimators=200, random_state=42).fit(
        Xtr[train.treatment==1], train['visit'][train.treatment==1])
    m_not = RandomForestClassifier(n_estimators=200, random_state=42).fit(
        Xtr[train.treatment==0], train['visit'][train.treatment==0])

    # score every customer in the file
    df = df.reset_index(drop=True)
    Xall = pd.get_dummies(df[FEATURES]).reindex(columns=Xtr.columns, fill_value=0)
    df['p_email'] = m_email.predict_proba(Xall)[:, 1]
    df['p_not']   = m_not.predict_proba(Xall)[:, 1]
    df['uplift']  = df['p_email'] - df['p_not']
    cutoff = df['uplift'].quantile(0.60)   # top 40% = worth emailing
    return df, cutoff

df, cutoff = load_and_train()

st.title("Should We Email This Customer?")
st.caption("Pick a customer ID for whom the decision needs to be taken.")

cid = st.number_input("Customer ID", 0, len(df)-1, value=0, step=1)
cust = df.loc[cid]

st.subheader("Customer details")
st.write(cust[['recency','history','mens','womens','newbie','zip_code','channel']])

col1, col2, col3 = st.columns(3)
col1.metric("If emailed, visits", f"{cust['p_email']:.0%}")
col2.metric("If NOT emailed", f"{cust['p_not']:.0%}")
col3.metric("Uplift (the gap)", f"{cust['uplift']:+.1%}")

if cust['uplift'] >= cutoff:
    st.success("Persuadable. Hence, email this customer — The email should move them.")
else:
    st.warning("SKIP — low or uncertain impact. The email won't reliably change this customer.")