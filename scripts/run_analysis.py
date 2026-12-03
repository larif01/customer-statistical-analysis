"""Generate reproducible aggregate results: python -m scripts.run_analysis."""
import json
from pathlib import Path
from src.analysis import load_data,clean,customers,inference,forecast
from src.advanced import rfm,group_tests

def main():
    raw=load_data()
    df=clean(raw)
    c=customers(df)
    scored=rfm(c)
    result={'raw_rows':len(raw),'clean_rows':len(df),'customers':len(c),'gross_purchase_value':float(c.spend.sum()),'repeat_share':float(c.orders.gt(1).mean()),'inference':inference(c),'group_tests':group_tests(c),'model':forecast(df),'rfm_segments':scored.rfm_segment.value_counts().to_dict()}
    path=Path('reports')
    path.mkdir(exist_ok=True)
    (path/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()
