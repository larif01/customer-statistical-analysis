import streamlit as st
import plotly.express as px
from src.analysis import load_data, clean, customers, inference, forecast
st.set_page_config(page_title='Customer Intelligence',layout='wide')
st.title('Customer Intelligence | Statistical Analysis')
st.caption('UCI Online Retail · Positive purchases by identified customers · GBP')
@st.cache_data
def get_data():
    return clean(load_data())
try:
    df = get_data()
except Exception as exc:
    st.error(f'Dataset unavailable: {exc}')
    st.stop()
c = customers(df)
a,b,d = st.columns(3)
a.metric('Customers',f'{len(c):,}')
b.metric('Gross purchase value',f'£{c.spend.sum():,.0f}')
d.metric('Repeat customers',f'{c.orders.gt(1).mean():.1%}')
st.plotly_chart(px.histogram(c,x='ticket',nbins=80,log_y=True,title='Customer average order value'))
st.plotly_chart(px.box(c,x='segment',y='ticket',log_y=True,title='Order value by frequency segment'))
monthly=df.groupby(df.InvoiceDate.dt.to_period('M')).Revenue.sum().reset_index()
monthly.InvoiceDate=monthly.InvoiceDate.astype(str)
st.plotly_chart(px.line(monthly,x='InvoiceDate',y='Revenue',title='Monthly gross purchases (boundary months may be partial)'))
st.subheader('Statistical inference')
st.json(inference(c))
st.caption('Mann–Whitney compares ranks, not means. Bootstrap CI estimates mean difference. Associations are observational, not causal.')
st.subheader('Future spending model')
st.json(forecast(df))
st.caption('Earlier transactions predict later spending; held-out customers are disjoint from training customers.')

from src.advanced import rfm, group_tests, residuals
st.subheader('RFM customer segmentation')
scored=rfm(c)
segments=scored.groupby('rfm_segment').agg(customers=('spend','size'),purchase_value=('spend','sum')).reset_index()
st.plotly_chart(px.bar(segments,x='rfm_segment',y='customers',color='rfm_segment',title='Customer segments'))
st.dataframe(segments,hide_index=True)
st.caption('RFM scores use percentile ranks; ties may produce unequal group sizes.')
st.subheader('Multi-group comparison')
st.json(group_tests(c))
st.caption('Classical ANOVA assumes equal variances and approximately normal errors. Levene and Kruskal–Wallis provide complementary exploratory evidence.')
st.subheader('OLS regression diagnostics')
diag=residuals(df)
fig=px.scatter(diag,x='predicted',y='residual',opacity=.5,title='Held-out residuals vs fitted values (unclipped OLS)')
fig.add_hline(y=0,line_dash='dash')
st.plotly_chart(fig)
st.plotly_chart(px.histogram(diag,x='residual',nbins=60,title='Held-out residual distribution'))
