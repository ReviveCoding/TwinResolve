from pathlib import Path
import argparse
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

def make(out,target):
    a=pd.read_csv(out/'vehicle_slices.csv').query("dimension=='arrival x other'")
    fig,axs=plt.subplots(2,2,figsize=(8.0,6.4),layout='constrained')
    norm=TwoSlopeNorm(vmin=-.4,vcenter=0.,vmax=.4);cmap=plt.get_cmap('RdBu')
    hours=['before10','10to15','15to16','16to21','after21'];crowd=['0to1','2to3','ge4']
    for iy,reg in enumerate(['normal','stress']):
        for ix,ref in enumerate(['H0735','costmix']):
            ax=axs[iy,ix];sub=a[(a.regime==reg)&(a.reference==ref)].set_index('level');mat=np.zeros((5,3))
            for yy,hr in enumerate(hours):
                for xx,cr in enumerate(crowd):
                    row=sub.loc[hr+' / '+cr];good=row.sessions>=100 and row.panels_with_slice>=40;val=row.gain_kWh;mat[yy,xx]=val if good else np.nan
                    if good:ax.text(xx,yy,f'{val:+.3f}',ha='center',va='center',fontsize=9.7,color=('white' if abs(val)>.24 else '#172d39'),weight='medium')
                    else:ax.text(xx,yy,f'n = {int(row.sessions)}',ha='center',va='center',fontsize=8,color='#41515b');ax.add_patch(Rectangle((xx-.5,yy-.5),1,1,facecolor='#e7e9e9',edgecolor='#b8c2c1',zorder=-.1))
            img=ax.imshow(mat,norm=norm,cmap=cmap,aspect='auto',zorder=-1)
            ax.set_title(('Normal' if not iy else 'Stress')+'   |   '+('vs fixed H' if not ix else 'vs cost mix'),loc='left',fontsize=10.5,weight='bold',color='#193b47')
            ax.set_yticks(range(5),['Before 10','10 to <15','15 to <16','16 to <21','21 or later']);ax.set_xticks(range(3),['0 or 1','2 or 3','4 or more'])
            ax.tick_params(axis='both',length=0,labelsize=9);ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',color='white',lw=1.2);ax.tick_params(which='minor',length=0)
            for sp in ax.spines.values():sp.set_visible(False)
            if iy:ax.set_xlabel('Other vehicles connected at arrival',fontsize=9)
    cbar=fig.colorbar(img,ax=axs,location='bottom',shrink=.72,aspect=42,pad=.035);cbar.set_label('Reduction in unmet energy, kWh per session  (positive favors FULL)',fontsize=9);cbar.ax.tick_params(labelsize=8)
    fig.savefig(target,dpi=190,bbox_inches='tight',facecolor='white');plt.close(fig)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--image',type=Path,required=True);z=a.parse_args();make(z.out,z.image)
