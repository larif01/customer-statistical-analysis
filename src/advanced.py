"""Advanced exploratory statistics and RFM scoring."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from src.analysis import customers

def rfm(c):
    out = c.copy()
    for col, label, ascending in [('recency','R',False),('orders','F',True),('spend','M',True)]:
        out[label] = np.ceil(out[col].rank(method='average',pct=True,ascending=ascending)*5).clip(1,5).astype(int)
    out['rfm_score'] = out[['R','F','M']].sum(axis=1)
    out['rfm_segment'] = np.select([(out.R>=4)&(out.F>=4)&(out.M>=4),(out.R<=2)&(out.F>=3),out.R>=4],['Champions','At risk','Recent'],default='Other')
    return out

def group_tests(c):
    groups = [g.ticket.to_numpy() for _,g in c.groupby('segment') if len(g)>=2]
    if len(groups)<2:
        raise ValueError('At least two groups required')
    f=stats.f_oneway(*groups)
    k=stats.kruskal(*groups)
    l=stats.levene(*groups,center='median')
    return {'anova_f':float(f.statistic),'anova_p':float(f.pvalue),'kruskal_h':float(k.statistic),'kruskal_p':float(k.pvalue),'levene_p':float(l.pvalue),'groups':len(groups)}

def residuals(df):
    cutoff=df.InvoiceDate.min()+(df.InvoiceDate.max()-df.InvoiceDate.min())/2
    past=customers(df[df.InvoiceDate<cutoff])
    future=df[df.InvoiceDate>=cutoff].groupby('CustomerID').Revenue.sum()
    X=past[['spend','orders','ticket','recency']]
    y=future.reindex(X.index,fill_value=0)
    a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42)
    pred=LinearRegression().fit(a,c).predict(b)
    return pd.DataFrame({'predicted':pred,'actual':d.to_numpy(),'residual':d.to_numpy()-pred})
