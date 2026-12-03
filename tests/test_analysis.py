import pandas as pd
from src.analysis import clean, customers, inference

def test_clean_and_aggregate():
    raw=pd.DataFrame({'CustomerID':[1,1,2,2], 'InvoiceNo':['A','B','C1','D'],'InvoiceDate':['2011-01-01']*4,'Quantity':[2,1,-1,1],'UnitPrice':[3,4,3,5]})
    c=customers(clean(raw))
    assert c.loc[1,'spend']==10
    assert c.loc[1,'orders']==2
    assert c.loc[2,'ticket']==5

def test_inference():
    c=pd.DataFrame({'orders':[1,1,2,3], 'ticket':[10,20,30,40]})
    r=inference(c)
    assert r['mean_ticket_difference']==20
    assert r['rank_biserial']==1
    assert 0<=r['mann_whitney_p']<=1
