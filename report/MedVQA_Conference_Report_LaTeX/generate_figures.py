from pathlib import Path
import json,sys,shutil
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path.cwd();dest=root/'report/final';figdir=dest/'figures';r=root/'runs/11_remaining/eight_hour_run/outputs/runs'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','pdf.fonttype':42})
colors=['#174C70','#D88438','#3F8D84','#83639D']
frames={k:pd.read_csv(r/(k+'_annotations.csv'),keep_default_na=False) for k in ['slake_train','slake_validation','slake_test','rad_train','rad_test']}
stats={}
for k,f in frames.items():
 counts=f.answer_normalized.value_counts();stats[k]={'n':len(f),'images':f.img_name.nunique(),'answers':len(counts),'open':int(f.answer_type.eq('OPEN').sum()),'closed':int(f.answer_type.eq('CLOSED').sum()),'yesno':int(f.answer_normalized.isin(['yes','no']).sum()),'singleton_classes':int((counts==1).sum()),'question_words_mean':float(f.question.str.split().str.len().mean()),'top_answers':counts.head(8).to_dict()}
(dest/'dataset_statistics.json').write_text(json.dumps(stats,indent=2))
fig,axs=plt.subplots(2,2,figsize=(10,6))
for j,ds in enumerate(['slake','rad']):
 f=frames[ds+'_train'];c=f.answer_normalized.value_counts().head(8).iloc[::-1]
 axs[0,j].barh(c.index,c.values,color=colors[j]);axs[0,j].set(title=ds.upper()+' training: frequent answers',xlabel='Questions')
 lengths=f.question.str.split().str.len();axs[1,0].hist(lengths,bins=np.arange(0,42,2),alpha=.55,label=ds.upper(),color=colors[j])
 counts=f.answer_normalized.value_counts().values;axs[1,1].plot(np.arange(1,len(counts)+1),counts,label=ds.upper(),color=colors[j])
axs[1,0].set(xlabel='Question length (whitespace words)',ylabel='Questions');axs[1,0].legend()
axs[1,1].set(xlabel='Answer rank',ylabel='Training frequency',yscale='log',xscale='log');axs[1,1].legend()
fig.tight_layout();fig.savefig(figdir/'dataset.pdf');plt.close(fig)
# category distribution and category accuracy: average seeds per question category
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
f=frames['slake_train'];c=f.content_type.value_counts().iloc[::-1];axs[0].barh(c.index,c.values,color=colors[0]);axs[0].set(title='SLAKE training categories',xlabel='Questions')
catrows=[]
for seed in [42,43,44]:
 for method,label in [('bert','BERT question-only'),('concat','Image + question')]:
  p=pd.read_csv(r/f'benchmarks/slake/seed{seed}/{method}/selection/test_predictions.csv',keep_default_na=False)
  catrows.extend([{'seed':seed,'model':label,'category':k,'accuracy':v} for k,v in p.groupby('content_type').correct.mean().items()])
c=pd.DataFrame(catrows).groupby(['category','model']).accuracy.mean().unstack()*100
c.plot.barh(ax=axs[1],color=colors[:2]);axs[1].set(title='SLAKE test accuracy by category',xlabel='Accuracy (%)',ylabel='');axs[1].legend(fontsize=7)
fig.tight_layout();fig.savefig(figdir/'categories.pdf');plt.close(fig);c.to_csv(dest/'category_summary.csv')
# CV distribution
fig,axs=plt.subplots(1,2,figsize=(10,3.6))
for ax,ds in zip(axs,['slake','rad']):
 data=pd.read_csv(root/f'runs/11_remaining/eight_hour_run/{ds}_verified_cv_summary.csv').set_index('method');order=['bert','clip_question','image_only','concat','token_lambda0','token_lambda0.1'];data=data.loc[order]
 ax.barh(np.arange(6),data['mean'],xerr=data['std'],color=[colors[0]]*4+[colors[1],colors[2]],capsize=3);ax.set_yticks(np.arange(6),['BERT text','CLIP text','Image only','Concatenation','Token, lambda=0','Token, lambda=0.1']);ax.invert_yaxis();ax.set(title=ds.upper()+' grouped cross-validation',xlabel='Pooled out-of-fold accuracy (%)',xlim=(0,85 if ds=='slake' else 45))
fig.tight_layout();fig.savefig(figdir/'cv.pdf');plt.close(fig)
# Accuracy versus IoU repeated seed results
fig,axs=plt.subplots(1,2,figsize=(9,3))
axs[0].bar(['Attention\nno masks','Attention\nwith masks','Uniform\ntrained'],[75.5137,75.9284,78.0207],yerr=[1.3534,.8756,.6231],capsize=4,color=colors[:3]);axs[0].set(ylabel='Test accuracy (%)',ylim=(65,82),title='Pooled-query head: five seeds')
axs[1].bar(['No masks','With masks'],[.070798,.369244],yerr=[.04788,.009047],capsize=4,color=colors[:2]);axs[1].axhline(.0727745,ls='--',color='grey',label='Exact chance');axs[1].set(ylabel='Mean top-40 patch IoU',ylim=(0,.43),title='Same 11 test targets');axs[1].legend(fontsize=8)
fig.tight_layout();fig.savefig(figdir/'alignment.pdf');plt.close(fig)
# Fixed example seed42 routed supervised, no cherry-picking among seeds
folder=r/'token09_evaluation/seed42/routing1_lambda0.1';cal=json.loads((folder/'calibration.json').read_text());fig,axs=plt.subplots(1,2,figsize=(9,3.6))
axs[0].plot([0,1],[0,1],ls='--',color='grey')
for key,color in [('raw',colors[0]),('validation_temperature',colors[1])]:
 rows=[x for x in cal['results'][key]['bins'] if x['n']];axs[0].plot([x['confidence'] for x in rows],[x['accuracy'] for x in rows],'o-',color=color,label=key.replace('_',' '))
axs[0].set(xlabel='Mean predicted confidence',ylabel='Observed accuracy',title='Routed mask-supervised model, seed 42',xlim=(0,1),ylim=(0,1));axs[0].legend(fontsize=7)
p=pd.read_csv(folder/'test_predictions.csv',keep_default_na=False);p=p[p.answer_type=='CLOSED'];labels=['no','yes'];mat=np.array([[int(((p.answer_normalized==a)&(p.prediction==b)).sum()) for b in labels+['OTHER']] for a in labels])
for i,a in enumerate(labels):mat[i,2]=int(((p.answer_normalized==a)&(~p.prediction.isin(labels))).sum())
axs[1].imshow(mat,cmap='Blues');axs[1].set_xticks([0,1,2],['no','yes','other']);axs[1].set_yticks([0,1],labels);axs[1].set(xlabel='Predicted answer',ylabel='True answer',title='Yes/no subset of CLOSED questions')
for (i,j),v in np.ndenumerate(mat):axs[1].text(j,i,str(v),ha='center',va='center',color='white' if v>mat.max()/2 else 'black')
fig.tight_layout();fig.savefig(figdir/'diagnostics.pdf');plt.close(fig)
for correct,name in [(1,'attention_correct.png'),(0,'attention_incorrect.png')]:
 files=sorted(folder.glob(f'example_correct{correct}_*.png'))
 if files:shutil.copy2(files[0],figdir/name)
# Learning curves for lambda grid14, seed42
fig,ax=plt.subplots(figsize=(6,3.2))
for w,color in zip([0,.1,.5,1],colors):
 h=pd.read_csv(r/f'grid/seed42/grid14_lambda{w:g}/history.csv');ax.plot(h.epoch,h.validation_accuracy*100,label=f'lambda={w:g}',color=color)
ax.set(xlabel='Epoch',ylabel='Validation accuracy (%)',title='14x14 grid, seed 42');ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(figdir/'learning.pdf');plt.close(fig)
# Calibration summaries
calrows=[]
for p in (r/'token09_evaluation').glob('seed*/*/calibration.json'):
 c=json.loads(p.read_text());calrows.append({'method':p.parent.name,'raw':c['results']['raw']['ece'],'scaled':c['results']['validation_temperature']['ece'],'temperature':c['results']['validation_temperature']['temperature']})
cs=pd.DataFrame(calrows).groupby('method').mean();cs.to_csv(dest/'calibration_summary.csv')
print(json.dumps(stats,indent=2));print('calibration',cs.to_string());print('categories',c if False else pd.read_csv(dest/'category_summary.csv').to_string(index=False));print('examplecal',cal['results']['raw']['ece'],cal['results']['validation_temperature']['ece'])
# Detailed benchmark metrics table generated from verified output
b=pd.read_csv(root/'runs/10_completion/benchmarks_three_seeds/outputs/runs/benchmark_results.csv')
def texesc(s):return str(s).replace('_',r'\_').replace('&',r'\&')
lines=[]
for (ds,m),g in b.groupby(['dataset','method']):
 lines.append(f"{ds.upper()} & {texesc(m)} & {g.accuracy.mean()*100:.2f} $\\pm$ {g.accuracy.std()*100:.2f} & {g.open_accuracy.mean()*100:.2f} & {g.closed_accuracy.mean()*100:.2f} & {g.macro_f1.mean():.3f} \\\\")
(dest/'benchmark_rows.tex').write_text('\n'.join(line.rstrip().rstrip(chr(92)) + chr(92)*2 for line in lines)+'\n')
# Param counts
sys.path.insert(0,str(root/'src/medvqa'));from token_routing import TokenRoutingVQA
f=frames['slake_train'];answers=sorted(f.answer_normalized.unique());supports=[[bool(((f.answer_type==kind)&(f.answer_normalized==a)).any()) for a in answers] for kind in ['CLOSED','OPEN']]
for routed in [False,True]:
 m=TokenRoutingVQA(len(answers),f.content_type.nunique(),*supports,routing=routed);print('trainable',routed,sum(x.numel() for x in m.parameters() if x.requires_grad))
