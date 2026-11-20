from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from common import ROOT,OUT
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
p=pd.read_csv(OUT/'T8_contrasts.csv')
p=p[(p.split=='confirmation')&(p.days=='mean')]
pairs=[('selective','uniform_joint','선택적 수정 대 단순 공동 수정'),('selective','matched_joint','선택적 수정 대 동일 예산 공동 수정'),('matched_joint','matched_old_joint','새 모델 대 기존 모델의 공동 수정'),('same_shrinkage_selective','matched_joint','잔차 반영 강도를 맞춘 선택적 수정')]
fig,ax=plt.subplots(figsize=(8.1,2.45));fig.subplots_adjust(left=.345,right=.975,top=.88,bottom=.26)
for y,(m,b,name) in enumerate(pairs[::-1]):
 t=p[(p.method==m)&(p.baseline==b)].iloc[0]
 ax.errorbar(t.gain,y,xerr=[[t.gain-t.lo],[t.hi-t.gain]],fmt='o',ms=5,color='#12655e',capsize=3,lw=1.5)
ax.set_yticks(range(4),labels=[k[2] for k in pairs[::-1]],fontproperties=font,fontsize=9)
ax.axvline(0,color='#76837f',lw=.7);ax.axvline(.1,color='#8d462a',ls='--',lw=1.35)
ax.text(.099,3.48,'사전 채택 기준',ha='right',fontproperties=font,color='#8d462a',fontsize=8.5)
ax.set_xlim(-.009,.111);ax.set_ylim(-.4,3.7);ax.set_xticks([0,.025,.05,.075,.10],labels=['0.000','0.025','0.050','0.075','0.100'],fontsize=8)
ax.set_xlabel('세션당 미충족 에너지 감소량 (kWh), 짝지은 95% 구간',fontproperties=font,fontsize=9)
for side in ['top','right','left']:ax.spines[side].set_visible(False)
ax.tick_params(axis='y',length=0);ax.spines['bottom'].set_color('#b0b9b5')
ax.grid(axis='x',alpha=.10)
fig.savefig(ROOT/'figures/heldout_effects.png',dpi=200,bbox_inches=None)
