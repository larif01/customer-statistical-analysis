import pandas as pd
from src.advanced import rfm, group_tests

def test_rfm_direction():
    c=pd.DataFrame({'recency':[1,10,20,30,40],'orders':[5,4,3,2,1],'spend':[50,40,30,20,10]})
    out=rfm(c)
    assert out.iloc[0].rfm_score==15
    assert out.iloc[-1].rfm_score==3

def test_group_tests():
    c=pd.DataFrame({'segment':['A']*3+['B']*3,'ticket':[1,2,3,5,6,7]})
    result=group_tests(c)
    assert result['groups']==2
    assert 0<=result['kruskal_p']<=1
