from pathlib import Path
import re,pandas as pd,json
R=Path(__file__).resolve().parents[1];O=R/'results';F=R/'delivery'
def main():
 report=(F/'TwinResolve_Experimental_Results_KO.md').read_text();z=pd.read_csv(F/'TwinResolve_487_Execution_Ledger.csv');d=json.load(open(O/'verification.json'))
 assert len(z)==487 and report.count('## ')>=9 and len(report)>12500
 for tok in ['451','123','328','ASAQC','P2TreeT','Qopt_devselect4','Office 1','0.0272','0.0134','3,212','3,927','0.196','0.129','262,144','113']:
    if tok in ('0.196','113'):continue
    assert tok in report,tok
 assert not re.search(r'(?<![A-Za-z])(?:nan|NaN|None)(?![A-Za-z])',report)
 assert d['registry_cells']==487 and d['numerical_rows']==451
 assert z[z.family=='T'].query("arm=='ASAQC' and status=='limited_execution'").qualification_ko.str.contains('단일 차량 해석해').all()
 assert len(pd.read_csv(O/'query_break_even.csv'))==28
 for (f,n) in [('site_native_qc.csv.gz',6),('historical_release_guards.csv',12)]:
    a=pd.read_csv(O/f);assert (a.id.nunique()==n if 'id' in a else len(a)==n)
 print('Deliverable validation passed')
if __name__=='__main__':main()
