"""Forest plot of three pre-specified contexts from held-panel output."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

root=Path(__file__).resolve().parents[1]
main=json.loads((root/'results/sim_primary.json').read_text())
ref=json.loads((root/'results/acn_official.json').read_text())
values=[main['ood_1.0']['unmet_delta'],ref['delta'],main['id_1.0']['unmet_delta']]
styles=['#156558','#237b70','#687879']
fig,ax=plt.subplots(figsize=(7.4,2.18))
for i,((val,low,high),color) in enumerate(zip(values,styles)):
    y=2-i
    ax.plot([low,high],[y,y],color=color,lw=2.6,solid_capstyle='round')
    ax.scatter(val,y,s=45,facecolor=color,edgecolor='white',linewidth=.9,zorder=3)
ax.axvline(0,c='#71817c',lw=.85)
ax.axvline(.1,c='#9b5a20',lw=1.2,ls=(0,(3,2)))
ax.text(.1,2.50,'0.10 target',ha='center',va='bottom',color='#854515',fontsize=8)
ax.set_yticks([2,1,0],['Held-out combinations','ACN-Sim battery replay','Familiar combinations'])
ax.set_xlim(-.042,.116);ax.set_xticks([-.025,0,.025,.05,.075,.10]);ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
ax.set_ylim(-.42,2.87);ax.set_xlabel('Reduction in unmet energy, kWh per session (95% paired interval)',fontsize=9)
ax.tick_params(axis='both',labelsize=8.2,length=0,pad=6,labelcolor='#334343')
ax.grid(axis='x',color='#e3e9e6',alpha=.9,lw=.6);ax.set_axisbelow(True)
for name in ax.spines:ax.spines[name].set_visible(False)
fig.subplots_adjust(left=.26,right=.96,bottom=.29,top=.96)
dest=root/'report_assets/repair_effect.png';dest.parent.mkdir(exist_ok=True)
fig.savefig(dest,dpi=200,facecolor='white');plt.close(fig)
