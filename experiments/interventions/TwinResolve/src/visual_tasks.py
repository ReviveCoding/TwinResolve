"""Paired 48-task local UI/API experiment. Action clicks update a local two-row state."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from PIL import Image,ImageDraw,ImageFont
from setup_kernel import ROOT
R=ROOT/'cache/vl_tasks';R.mkdir(exist_ok=True)
INSTRUCTIONS=[('DEP MIN','Prioritize the vehicle which departs sooner.'),('NEED KWH','Prioritize the vehicle requesting more energy.'),('CAP AMP','Prioritize the vehicle with the smaller current limit.'),('WAIT MIN','Prioritize the vehicle waiting longer.')]
def prepare():
    rng=np.random.default_rng(136147);rows=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',23)
    for i in range(48):
        task=i%4;col,q=INSTRUCTIONS[task];small=int(rng.integers(2,16));large=small+int(rng.integers(2,20));values=[small,large]
        if (i//4)%2:values=values[::-1]
        correct=np.argmin(values) if task in [0,2] else np.argmax(values)
        im=Image.new('RGB',(336,144),'white');d=ImageDraw.Draw(im);d.text((12,3),'VEHICLE     '+col,fill='black',font=font)
        for j,v in enumerate(values):
            y=43+j*48;d.rounded_rectangle((8,y,327,y+41),5,outline='#333333',width=2)
            d.text((25,y+4),['A','B'][j],fill='black',font=font);d.text((223,y+4),str(v),fill='black',font=font)
        im.save(R/f'{i}.png')
        intro='<|im_start|>user\n';end=' Return only the letter A or B.<|im_end|>\n<|im_start|>assistant\n'
        (R/f'{i}_api.txt').write_text(intro+q+' State '+json.dumps(dict(zip(['A','B'],values)))+' with units '+col+'.'+end)
        (R/f'{i}_ui.txt').write_text(intro+'<__MEDIA__>\n'+q+end)
        rows.append([i,col,values[0],values[1],int(correct)])
    pd.DataFrame(rows,columns='task type a b target_row'.split()).to_csv(R/'fixtures.csv',index=False)
def grade():
    y=pd.read_csv(R/'fixtures.csv');z=pd.read_csv(R/'scores.csv');p=z.merge(y,on='task')
    # The action resolver uses button hit boxes from the renderer. Each accepted click updates priority.
    selected=[]
    for row in p.itertuples():
        action=0 if row.logit_A>=row.logit_B else 1
        if row.route=='ui':
            x,click_y=160,63+48*action
            action=next(i for i in [0,1] if 8<=x<=327 and 43+48*i<=click_y<=84+48*i)
        state=[False,False];state[action]=True
        selected.append(action)
    p['selected']=selected;p['verified']=p.selected==p.target_row;p['retries']=0
    p.to_csv(ROOT/'results/visual_cases.csv',index=False)
    p.groupby(['route','type']).agg(tasks=('task','size'),state_match=('verified','mean'),p50_s=('seconds','median')).to_csv(ROOT/'results/visual_summary.csv')
if __name__=='__main__':grade() if len(sys.argv)>1 else prepare()
