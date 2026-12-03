"""Customer-level statistical analysis."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

URL = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'

def load_data(path=None):
    if path:
        return pd.read_excel(path)
    from urllib.request import urlopen
    from zipfile import ZipFile
    from io import BytesIO
    with urlopen(URL, timeout=120) as response:
        with ZipFile(BytesIO(response.read())) as archive:
            name = next(n for n in archive.namelist() if n.lower().endswith('.xlsx'))
            return pd.read_excel(BytesIO(archive.read(name)))

def clean(raw):
    df = raw.dropna(subset=['CustomerID','InvoiceNo','InvoiceDate','Quantity','UnitPrice']).copy()
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df = df[(df.Quantity > 0) & (df.UnitPrice > 0) & ~df.InvoiceNo.astype(str).str.upper().str.startswith('C')].copy()
    df['Revenue'] = df.Quantity * df.UnitPrice
    return df

def customers(df):
    c = df.groupby('CustomerID').agg(spend=('Revenue','sum'), orders=('InvoiceNo','nunique'), last=('InvoiceDate','max'))
    c['ticket'] = c.spend / c.orders
    c['recency'] = (df.InvoiceDate.max().normalize() - c['last'].dt.normalize()).dt.days
    c['segment'] = np.select([c.orders.eq(1), c.orders.ge(5)], ['One-time','Frequent'], default='Returning')
    return c

def inference(c):
    a = c.loc[c.orders.eq(1),'ticket'].to_numpy()
    b = c.loc[c.orders.gt(1),'ticket'].to_numpy()
    if min(len(a),len(b)) < 2:
        raise ValueError('At least two customers per group required')
    u = stats.mannwhitneyu(b,a,alternative='two-sided')
    rho = stats.spearmanr(c.orders,c.ticket)
    rng = np.random.default_rng(42)
    diffs = [rng.choice(b,len(b)).mean()-rng.choice(a,len(a)).mean() for _ in range(2000)]
    return {'one_time_n':len(a),'returning_n':len(b),'mean_ticket_difference':float(b.mean()-a.mean()),'ci_low':float(np.quantile(diffs,.025)),'ci_high':float(np.quantile(diffs,.975)),'mann_whitney_p':float(u.pvalue),'rank_biserial':float(2*u.statistic/(len(a)*len(b))-1),'spearman_rho':float(rho.statistic),'spearman_p':float(rho.pvalue)}

def forecast(df):
    cutoff = df.InvoiceDate.min() + (df.InvoiceDate.max()-df.InvoiceDate.min())/2
    past = customers(df[df.InvoiceDate < cutoff])
    future = df[df.InvoiceDate >= cutoff].groupby('CustomerID').Revenue.sum()
    X = past[['spend','orders','ticket','recency']]
    y = future.reindex(X.index,fill_value=0)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,random_state=42)
    model = LinearRegression().fit(Xtr,ytr)
    pred = np.maximum(0,model.predict(Xte))
    return {'mae':float(mean_absolute_error(yte,pred)), 'baseline_mae':float(mean_absolute_error(yte,np.full(len(yte),ytr.median()))),'r2':float(r2_score(yte,pred)), 'test_customers':len(yte)}
