from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
import argparse
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--out',type=Path)
a=p.parse_args(); r=a.root/'outputs'; o=a.out or r/'figures_final_v2'
s=pd.read_csv(r/'statistical_analysis/descriptive_statistics.csv').sort_values('method')
c=pd.read_csv(r/'component_analysis/component_summary.csv')
t=pd.read_csv(r/'statistical_analysis/stress_analysis.csv')
q=pd.read_csv(r/'public_retrieval_only/e1341cdfe473aa86/retrieval_summary.csv')
b=pd.read_csv(r/'statistical_analysis/paired_comparisons.csv')
assert list(s.method)==[f'M{i}' for i in range(1,7)] and (s.n==50).all()
assert len(q)==12 and (q.scored==88).all()
assert set(t['mode'])=={'S1','S2','S3'}
# Older statistical reports omit initial faithfulness; recover from raw stress runs.
if 'initial_faithfulness' not in t:
 import json
 raw=json.loads((r/'benchmark/stress_results_v2.json').read_text())
 frame=pd.DataFrame(raw)
 t=t.merge(frame.groupby('mode',as_index=False).initial_faithfulness.mean(),on='mode',validate='one_to_one')
o.mkdir(parents=True,exist_ok=True)
from matplotlib.ticker import MaxNLocator
from matplotlib.font_manager import fontManager
from matplotlib.patches import FancyArrowPatch
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.axisbelow':True})
navy,teal,slate='#243B53','#16847A','#8996A5'
def save(fig,name):
 fig.tight_layout(); fig.savefig(o/(name+'.png'),dpi=600,bbox_inches='tight'); fig.savefig(o/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
def grid(ax): ax.grid(axis='y',color='#DCE2E8',linewidth=.6)
def bars(name,cols,labels):
 fig,ax=plt.subplots(figsize=(6.1,3.1)); x=np.arange(len(s)); w=.74/len(cols)
 for i,(col,label) in enumerate(zip(cols,labels)):
  v=s[col]*100; colors=[slate]*5+[teal] if len(cols)==1 else [navy,teal,slate][i]
  z=ax.bar(x+(i-(len(cols)-1)/2)*w,v,w*.94,label=label,color=colors,hatch=['','//','..'][i],edgecolor='white',linewidth=.5)
  ax.bar_label(z,fmt='%.2f' if len(cols)==1 else '%.0f',fontsize=8 if len(cols)==1 else 7,padding=3)
 ax.set_xticks(x,s.method); ax.set_ylim(0,110); ax.set_yticks(range(0,101,20)); ax.set_ylabel(labels[0]+' (%)' if len(cols)==1 else 'Rate (%)'); grid(ax)
 if len(cols)>1: ax.legend(loc='lower center',bbox_to_anchor=(.5,-.26),ncol=3,frameon=False,fontsize=8)
 save(fig,name)
fig,ax=plt.subplots(figsize=(6.1,6.4)); ax.set_xlim(0,12); ax.set_ylim(0,13); ax.axis('off')
def box(x,y,w,h,label,fill='#EFF4F8'):
 ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.02,rounding_size=.12',facecolor=fill,edgecolor=navy,linewidth=1)); ax.text(x,y,label,ha='center',va='center',fontsize=9)
def path(points):
 for i,(a,b) in enumerate(zip(points,points[1:])):
  if i==len(points)-2: ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color=navy,linewidth=1,shrinkA=0,shrinkB=0))
  else: ax.plot([a[0],b[0]],[a[1],b[1]],color=navy,lw=1)
for y,label in [(12,'Question'),(10.5,'Hybrid retrieval + graph traversal'),(9,'Match quotations; recover source text'),(7.5,'Draft answer with source citations'),(6,'Text-only claim verification\n+ citation availability check')]: box(6,y,6.4,1,label)
for y in [12,10.5,9,7.5]: path([(6,y-.5),(6,y-1)])
box(3,3.9,3.5,1,'Release answer','#DDEFEA'); box(8.8,3.9,3.5,1,'Retry budget left?'); box(8.8,1.9,4.3,1.1,'Targeted retrieval +\nsource recovery (max. 2)'); box(3,.65,3.5,.9,'Abstain','#F1F2F4')
path([(4.4,5.5),(4.4,4.85),(3,4.85),(3,4.4)]); ax.text(3.65,5.05,'Pass',fontsize=8)
path([(7.6,5.5),(7.6,4.85),(8.8,4.85),(8.8,4.4)]); ax.text(8.1,5.05,'Fail',fontsize=8)
path([(8.8,3.4),(8.8,2.45)]); ax.text(9,2.95,'Yes',fontsize=8)
path([(7.05,3.9),(5.6,3.9),(5.6,.65),(4.75,.65)]); ax.text(5.75,3.55,'No',fontsize=8)
path([(2.8,7.5),(.45,7.5),(.45,.65),(1.25,.65)]); ax.text(.18,5.8,'Explicit abstention',rotation=90,va='center',fontsize=8)
path([(10.95,1.9),(11.65,1.9),(11.65,7.5),(9.2,7.5)]); ax.text(11.85,5.2,'Redraft',rotation=90,va='center',fontsize=8)
save(fig,'01_architecture')
bars('02_external_faithfulness',['faithfulness'],['External faithfulness']); s['coverage']=s.answered/s.n; bars('03_success_coverage',['overall_success','strict_success','coverage'],['Overall success','Strict success','Coverage']); bars('04_citation_accuracy',['citation_accuracy'],['External citation accuracy'])
fig,ax=plt.subplots(figsize=(5.6,3.3)); t=t.sort_values('mode'); x=np.arange(len(t))
for i,col in enumerate(['initial_faithfulness','final_faithfulness']):
 z=ax.bar(x+(i-.5)*.34,t[col]*100,.32,label=['Initial','Final'][i],color=[slate,teal][i],hatch=['//',''][i]); ax.bar_label(z,fmt='%.0f',padding=3,fontsize=9)
ax.set_xticks(x,['S1\nNo correction','S2\nSame evidence','S3\nTargeted expansion']); ax.set_ylabel('Internal faithfulness (%)'); ax.set_ylim(0,115); ax.legend(frameon=False,loc='upper left'); grid(ax); save(fig,'05_stress_test')
fig,ax=plt.subplots(figsize=(5.8,3.5))
for i,(name,g) in enumerate(q.groupby('method',sort=False)):
 g=g.sort_values('k'); ax.plot(g.k,g.fact_recall*100,marker=['o','s','^'][i],linestyle=['-','--','-.'][i],color=[navy,teal,slate][i],label=name)
ax.set_xticks([3,5,10,20]); ax.set_ylim(0,100); ax.set_xlabel('Retrieval depth (k)'); ax.set_ylabel('Reference fact recall (%)'); ax.legend(frameon=False); grid(ax); save(fig,'06_public_retrieval')
fig,ax=plt.subplots(figsize=(5.8,3.3)); g=c[c.method.isin(['M5','M6'])].sort_values('method'); x=np.arange(2)
for i,(v,label) in enumerate([(g.graph_sources_missing_text,'Missing graph source text'),(g.citations-g.citations_in_text,'Unavailable citations')]):
 z=ax.bar(x+(i-.5)*.32,v,.29,label=label,color=[navy,teal][i],hatch=['','//'][i]); ax.bar_label(z,fmt='%.0f',padding=3)
ax.set_xticks(x,g.method); ax.set_ylabel('Observed count'); ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.set_ylim(0,max(g.graph_sources_missing_text.max(),(g.citations-g.citations_in_text).max())*1.3+1); ax.legend(frameon=False,fontsize=8); grid(ax); save(fig,'07_component_analysis')
fig,ax=plt.subplots(figsize=(6,3.4)); g=b[b.metric=='strict_success'].sort_values('baseline'); y=np.arange(len(g)); ax.errorbar(g.difference*100,y,xerr=[(g.difference-g.ci_low)*100,(g.ci_high-g.difference)*100],fmt='o',capsize=3,color=navy); ax.axvline(0,linestyle='--',color=slate); ax.set_yticks(y,g.baseline); ax.invert_yaxis(); ax.set_xlabel('Strict success difference (percentage points)'); ax.set_title('M6 vs. baselines: paired 95% bootstrap intervals',fontsize=10); ax.set_xlim(min(-4,g.ci_low.min()*100-2),g.ci_high.max()*100+4)
for j,(_,row) in enumerate(g.iterrows()): ax.text(row.ci_high*100+.5,j,f'{row.difference*100:+.0f}',va='center',fontsize=8)
save(fig,'08_paired_intervals')
s.to_csv(o/'enterprise_table.csv',index=False); q.to_csv(o/'public_retrieval_table.csv',index=False); c.to_csv(o/'component_table.csv',index=False); t.to_csv(o/'stress_table.csv',index=False)
print(f'Generated 8 figures in PDF and PNG plus 4 CSV tables: {o}')
