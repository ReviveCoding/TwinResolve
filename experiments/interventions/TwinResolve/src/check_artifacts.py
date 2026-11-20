"""Read internal numeric cells and binary structures; no file preview or renderer is opened."""
import collections,json,re,zipfile
from xml.etree import ElementTree as ET
from pathlib import Path
from setup_kernel import ROOT
D=ROOT/'deliver'
def main():
    spreadsheet=D/'TwinResolve_Results.xlsx'
    with zipfile.ZipFile(spreadsheet) as w:
        assert w.testzip() is None
        N={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        wb=ET.fromstring(w.read('xl/workbook.xml'))
        sheets=[t.get('name') for t in wb.findall('m:sheets/m:sheet',N)]
        assert len(sheets)==15 and len(set(sheets))==15
        sheet=ET.fromstring(w.read('xl/worksheets/sheet1.xml'))
        cells={c.attrib['r']:c for c in sheet.findall('.//m:c',N)}
        form=[c for c in cells.values() if c.find('m:f',N) is not None]
        assert len(form)==16,len(form)
        passed=[c for c in form if c.findtext('m:v',default='',namespaces=N)=='통과']
        # Check the persisted, evaluated decisions (stage 4 and stage 5 against uniform).
        assert len(passed)==2,[(c.attrib['r'],c.findtext('m:v',default='',namespaces=N)) for c in form]
        assert abs(float(cells['E5'].findtext('m:v',namespaces=N))-.021249)<1e-5
        assert not any(c.get('t')=='e' for c in cells.values())
    spreadsheet.with_name(spreadsheet.name+'.inspect.ndjson').unlink(missing_ok=True)
    design=(D/'TwinResolve_Final_Experiment_Design_KO.md').read_text()
    result=(D/'TwinResolve_Executed_Results_KO.md').read_text()
    for n in ['118,784','73,728','Qwen3-4B','0.10','World Mechanics']:assert n in design
    for n in ['0.1139','0.0399','0.1503','0.0283','0.0036','151,936','McNemar','NREL','vLLM','0.267']:
        if n not in result:raise ValueError('Missing report reference '+n)
    for name,value in [('design',design),('report',result)]:
        if re.search(r'\{(?:[A-Za-z_]+\[|[A-Za-z_]+\.[:A-Za-z])',value):raise ValueError('Unresolved placeholder '+name)
    (ROOT/'logs/artifact_audit.json').write_text(json.dumps({'sheets':sheets,'policy_formula_rows':len(form),'base_policy_pass_cells':len(passed),'design_chars':len(design),'report_chars':len(result)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
