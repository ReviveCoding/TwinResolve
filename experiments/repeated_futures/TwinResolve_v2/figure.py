from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
effects=pd.read_csv(root/'results/paired_effects.csv')
other=json.loads((root/'results/alternative_checks.json').read_text())['paired_contrasts']
row=effects.query("score_fleets=='original' and baseline=='joint_v1' and method=='v1'").iloc[0]
values=[(row.unmet_gain,row.gain_ci_low,row.gain_ci_high),other['joint_advantage_A'],other['joint_advantage_B']]
fig,ax=plt.subplots(figsize=(7.3,2.08))
for y,(point,lo,hi),c in zip([2,1,0],values,['#5c6b79','#007869','#007869']):
    ax.plot([lo,hi],[y,y],linewidth=3,color=c,solid_capstyle='round')
    ax.scatter(point,y,s=50,color=c,edgecolor='white',linewidth=.9,zorder=3)
    ax.text(hi+.002,y,f'{point:.4f}',fontsize=8.5,va='center',color=c)
ax.axvline(0,color='#76807c',linewidth=.9)
ax.axvline(.10,color='#a05f24',linestyle=(0,(3,2)),linewidth=1.3)
ax.text(.10,2.55,'0.10 target',ha='center',color='#91551b',fontsize=8.5)
ax.set_yticks([2,1,0],['Original, one fleet','Independent set A, 32 fleets','Independent set B, 32 fleets'])
ax.set_xticks(np.arange(0,.101,.02))
ax.set_xlim(-.005,.11);ax.set_ylim(-.40,2.91)
ax.set_xlabel('Unmet energy reduction vs. matched joint repair (kWh/session)',fontsize=9)
ax.grid(axis='x',color='#e1e7e4',linewidth=.65);ax.set_axisbelow(True)
for s in ax.spines.values():s.set_visible(False)
ax.tick_params(axis='both',length=0,pad=6,labelsize=8.5,labelcolor='#334343')
fig.subplots_adjust(left=.29,right=.97,bottom=.28,top=.94)
dest=root/'figures';dest.mkdir(exist_ok=True);fig.savefig(dest/'repeated_days.png',dpi=190,facecolor='white');plt.close(fig)
