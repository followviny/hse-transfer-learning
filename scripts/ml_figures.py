"""Tables and figures for ML.ipynb, computed from saved experiment results."""
import json
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from ml_core import ROOT, OUT, CONFIG, SmallCNN, augment_batch
import torch

FIG = OUT/'figures'
AUG_NAMES = {'none':'Без аугментаций', 'flip':'Отражение', 'rotation':'Поворот',
             'color':'Цвет', 'crop':'Обрезка', 'all':'Все вместе'}
TEAL, GRAY = '#1F6F5F', '#70706C'


def style():
    plt.rcParams.update({'figure.dpi':110, 'savefig.dpi':160, 'font.family':'DejaVu Sans',
        'font.size':10, 'axes.titlesize':12, 'axes.labelsize':10,
        'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#AAAAA5',
        'axes.labelcolor':'#202020', 'text.color':'#202020', 'legend.frameon':False,
        'figure.facecolor':'white', 'axes.facecolor':'white'})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.savefig(FIG/f'{name}.png', bbox_inches='tight')
    fig.savefig(FIG/f'{name}.svg', bbox_inches='tight')
    if 'agg' != plt.get_backend().lower():
        plt.show()
    plt.close(fig)


def development_table(experiments):
    rows = []
    for r in experiments.itertuples():
        hist = pd.read_csv(OUT/'runs'/r.run_id/'history.csv')
        best = hist[hist.epoch.eq(r.best_epoch)].iloc[0]
        rows.append(dict(run_id=r.run_id, seed=r.seed, fraction=r.fraction, augmentation=r.augmentation,
            learning_rate=r.learning_rate, train_n=r.train_n, best_epoch=r.best_epoch,
            field_dev_macro_f1=r.field_dev_macro_f1, val_common_macro_f1=best.val_common_macro_f1,
            val_all38_macro_f1=best.val_all38_macro_f1, seconds=r.seconds))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'development_results.csv', index=False)
    return result


def mean_std(series):
    return f'{series.mean():.3f} ± {series.std(ddof=1):.3f}' if len(series)>1 else f'{series.iloc[0]:.3f}'


def ablation_table(dev, lr):
    part = dev[dev.fraction.eq(1.) & dev.learning_rate.eq(lr)]
    rows=[]
    for aug in CONFIG['augmentations']:
        a = part[part.augmentation.eq(aug)]
        rows.append({'Аугментация':AUG_NAMES[aug], 'Запусков':len(a),
                     'PlantVillage val':mean_std(a.val_common_macro_f1),
                     'PlantDoc field_dev':mean_std(a.field_dev_macro_f1)})
    return pd.DataFrame(rows)


def augmentation_plot(dev, lr):
    part = dev[dev.fraction.eq(1.) & dev.learning_rate.eq(lr)]
    fig, axes=plt.subplots(1,2,figsize=(10.5,4.2), sharey=True, layout='constrained')
    order=CONFIG['augmentations']; y=np.arange(len(order))
    for ax, metric, title, color in zip(axes,['val_common_macro_f1','field_dev_macro_f1'],
                                      ['PlantVillage val','PlantDoc field_dev'],[GRAY,TEAL]):
        stats=part.groupby('augmentation')[metric].agg(['mean','std']).reindex(order)
        ax.errorbar(stats['mean'],y,xerr=stats['std'],fmt='o',color=color,capsize=3)
        for i, aug in enumerate(order):
            values=part[part.augmentation.eq(aug)][metric]
            ax.scatter(values,np.full(len(values),i)+np.linspace(-.10,.10,len(values)),s=14,color=color,alpha=.5)
        ax.set_yticks(y,[AUG_NAMES[x] for x in order]);ax.set_title(title)
        ax.set_xlabel('Macro-F1 по 23 классам');ax.set_xlim(left=0)
        ax.grid(axis='x',color='#E8E8E5',lw=.6)
    axes[0].invert_yaxis()
    fig.suptitle('Аугментации: среднее ± SD по 3 seed; точки показывают отдельные запуски',fontsize=11)
    save(fig,'augmentation_ablation')


def learning_curve(dev, lr):
    part=dev[dev.augmentation.eq('none') & dev.learning_rate.eq(lr)]
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    for ax,metric,title,color,marker in zip(axes,['val_common_macro_f1','field_dev_macro_f1'],
                ['PlantVillage val','PlantDoc field_dev'],[GRAY,TEAL],['s','o']):
        stats=part.groupby('fraction')[metric].agg(['mean','std'])
        x=stats.index.to_numpy()*100
        ax.errorbar(x,stats['mean'],yerr=stats['std'],color=color,marker=marker,capsize=4,lw=1.5)
        ax.set_xticks([10,25,50,100]);ax.set_xlim(5,105);ax.set_ylim(bottom=0)
        ax.set_xlabel('Доля PlantVillage train, %');ax.set_ylabel('Macro-F1 по 23 классам')
        ax.set_title(title);ax.grid(axis='y',color='#E8E8E5',lw=.6)
    fig.suptitle('Объем данных: одинаковые 15 эпох, среднее ± SD по 3 seed',fontsize=11)
    save(fig,'learning_curve')
    return part.groupby('fraction').agg(train_n_min=('train_n','min'),train_n_max=('train_n','max'),
        pv_mean=('val_common_macro_f1','mean'),pv_sd=('val_common_macro_f1','std'),
        pd_mean=('field_dev_macro_f1','mean'),pd_sd=('field_dev_macro_f1','std')).reset_index()


def training_history(run_id):
    h=pd.read_csv(OUT/'runs'/run_id/'history.csv')
    meta=json.loads((OUT/'runs'/run_id/'result.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.6),layout='constrained')
    axes[0].plot(h.epoch,h.train_loss,color=TEAL);axes[0].set_ylabel('Cross-entropy на train')
    axes[1].plot(h.epoch,h.val_common_macro_f1,color=GRAY,label='PlantVillage val',linestyle='--')
    axes[1].plot(h.epoch,h.field_dev_macro_f1,color=TEAL,label='PlantDoc field_dev')
    axes[1].axvline(meta['best_epoch'],color='#9A681A',lw=1,linestyle=':',label='Выбранная эпоха')
    axes[1].set_ylabel('Macro-F1 по 23 классам');axes[1].legend(loc='best',fontsize=9)
    for ax in axes:ax.set_xlabel('Эпоха');ax.set_ylim(bottom=0);ax.grid(axis='y',color='#E8E8E5',lw=.6)
    save(fig,'training_history')


def test_table(metrics):
    rows=[]
    for (model,aug),part in metrics[metrics.scope.eq('common')].groupby(['model','augmentation'],sort=False):
        name={'cnn':'SmallCNN','logistic':'Логистическая регрессия','knn':'KNN','majority':'Самый частый класс'}[model]
        if model=='cnn':name+=': '+AUG_NAMES[aug].lower()
        row={'Модель':name}
        for split,label in [('test','PlantVillage test'),('field_test','PlantDoc field_test')]:
            values=part[part.split.eq(split)]
            row[label]=mean_std(values.macro_f1)
        rows.append(row)
    return pd.DataFrame(rows)


def test_comparison(metrics):
    part=metrics[metrics.scope.eq('common')]
    groups=list(part.groupby(['model','augmentation'],sort=False))
    names=[]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),sharey=True,layout='constrained')
    for i,((model,aug),p) in enumerate(groups):
        name={'cnn':'SmallCNN','logistic':'Логистическая регрессия','knn':'KNN','majority':'Самый частый класс'}[model]
        if model=='cnn':name+='\n'+AUG_NAMES[aug].lower()
        names.append(name)
        for ax,split in zip(axes,['test','field_test']):
            v=p[p.split.eq(split)].macro_f1
            ax.errorbar(v.mean(),i,xerr=v.std(ddof=1) if len(v)>1 else 0,fmt='o' if model=='cnn' else 's',
                        color=TEAL if model=='cnn' else GRAY,capsize=3)
    for ax,title in zip(axes,['PlantVillage test: 4 385 фото','PlantDoc field_test: 192 фото']):
        ax.set_yticks(range(len(names)),names);ax.set_title(title,fontsize=11)
        ax.set_xlim(0,1);ax.set_xlabel('Macro-F1 по 23 классам');ax.grid(axis='x',color='#E8E8E5',lw=.6)
    axes[0].invert_yaxis()
    fig.suptitle('Итоговый тест: для CNN среднее ± SD по 3 seed',fontsize=11)
    save(fig,'test_comparison')


def error_tables(predictions, classes, common_ids, prefix):
    part=predictions[predictions.common_primary.astype(str).str.lower().eq('true')].copy()
    y,pred=part.target.to_numpy(),part.pred.to_numpy()
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=common_ids,zero_division=0)
    per_class=pd.DataFrame({'class_id':common_ids,'Класс':[classes[x] for x in common_ids],
                           'Фото':support,'Precision':precision,'Recall':recall,'F1':f1})
    per_class.to_csv(OUT/f'{prefix}_per_class.csv',index=False)
    wrong=part[part.target.ne(part.pred)].copy()
    pairs=wrong.groupby(['target','pred']).size().sort_values(ascending=False).rename('Число ошибок').reset_index()
    pairs['Правильный класс']=pairs.target.map(dict(enumerate(classes)))
    pairs['Предсказание']=pairs.pred.map(dict(enumerate(classes)))
    pairs.to_csv(OUT/f'{prefix}_confused_pairs.csv',index=False)
    full=confusion_matrix(y,pred,labels=np.arange(38))
    pd.DataFrame(full,index=classes,columns=classes).to_csv(OUT/f'{prefix}_confusion_full38.csv')
    return per_class, pairs[['Правильный класс','Предсказание','Число ошибок']], wrong


def confusion_plot(predictions, classes, common_ids, prefix, title):
    part=predictions[predictions.common_primary.astype(str).str.lower().eq('true')]
    mapping={label:i for i,label in enumerate(common_ids)}
    y=np.array([mapping[x] for x in part.target]);pred=np.array([mapping.get(x,23) for x in part.pred])
    cm=np.zeros((23,24),int);np.add.at(cm,(y,pred),1)
    norm=cm/cm.sum(1,keepdims=True)
    labels=[f'{i+1:02d}' for i in range(23)]
    fig,ax=plt.subplots(figsize=(10.5,8),layout='constrained')
    im=ax.imshow(norm,cmap='Greys',vmin=0,vmax=1,aspect='auto')
    for i,j in zip(*np.nonzero(cm)):
        ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if norm[i,j]>.55 else '#202020')
    ax.set_xticks(range(24),labels+['Другие'],rotation=90)
    ax.set_yticks(range(23),labels)
    ax.set_xlabel('Предсказанный класс');ax.set_ylabel('Правильный класс');ax.set_title(title)
    fig.colorbar(im,ax=ax,label='Доля ответов внутри строки',shrink=.7)
    save(fig,prefix+'_confusion')
    return pd.DataFrame({'Номер':labels,'Класс':[classes[i] for i in common_ids]})


def error_gallery(wrong, classes, name='error_examples', n=8):
    # Highest cross-entropy mistakes, from different groups; no manual filtering.
    selected=wrong.sort_values(['nll','image_id'],ascending=[False,True]).drop_duplicates('group_id').head(n)
    selected.to_csv(OUT/f'{name}.csv',index=False)
    fig,axes=plt.subplots(2,4,figsize=(12,7.2),layout='constrained')
    for ax,(_,row) in zip(axes.flat,selected.iterrows()):
        with Image.open(ROOT/row.path) as source:ax.imshow(ImageOps.exif_transpose(source).convert('RGB'))
        label=lambda s:s.replace('___',' / ').replace('_',' ')
        title='Метка: '+label(classes[row.target])+'\nОтвет: '+label(classes[row.pred])
        ax.set_title('\n'.join(textwrap.fill(line,31) for line in title.split('\n'))+f'\np={row.confidence:.2f}',fontsize=9)
        ax.axis('off')
    for ax in list(axes.flat)[len(selected):]:ax.axis('off')
    save(fig,name)
    return selected


def error_categories(wrong, classes):
    true = wrong.target.map(dict(enumerate(classes)))
    predicted = wrong.pred.map(dict(enumerate(classes)))
    same_crop = true.str.split('___').str[0].eq(predicted.str.split('___').str[0])
    true_healthy = true.str.endswith('___healthy')
    pred_healthy = predicted.str.endswith('___healthy')
    categories = np.select([
        ~same_crop,
        same_crop & ~true_healthy & pred_healthy,
        same_crop & true_healthy & ~pred_healthy,
    ], ['Перепутана культура', 'Больной лист назван здоровым', 'Здоровый лист назван больным'],
        default='Перепутаны болезни одной культуры')
    result = pd.Series(categories).value_counts().rename_axis('Тип ошибки').rename('Число фото').reset_index()
    result['Доля среди ошибок'] = result['Число фото']/len(wrong)
    result.to_csv(OUT/'field_dev_error_categories.csv',index=False)
    return result


def augmentation_gallery(images, frame):
    ids=frame.index[frame.split.eq('train') & frame.canonical_label.eq('Apple___Apple_scab')].to_numpy()
    idx=np.random.default_rng(42).choice(ids)
    x=torch.from_numpy(np.array(images[[idx]],copy=True)).float()/255
    fig,axes=plt.subplots(1,6,figsize=(11,3),layout='constrained')
    for ax,aug in zip(axes,CONFIG['augmentations']):
        # A fixed demonstration seed that actually triggers the random flip.
        torch.manual_seed(3)
        image=augment_batch(x.clone(),aug)[0].permute(1,2,0).numpy()
        ax.imshow(image);ax.set_title(AUG_NAMES[aug],fontsize=10);ax.axis('off')
    save(fig,'augmentation_examples')
