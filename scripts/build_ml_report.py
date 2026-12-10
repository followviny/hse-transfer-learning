"""Build the checkpoint 3 PDF from editable Markdown and saved experiment results."""
from pathlib import Path
import json
import os
import re
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'tmp/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import get_data_path
import numpy as np
import pandas as pd
import torch
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from ml_core import load_data, prepare_images, augment_batch

OUT = ROOT/'reports/ml'
FIG = OUT/'figures/report'
WIDTH = A4[0]-80
TEAL = '#1F6F5F'
FONT = Path(get_data_path())/'fonts/ttf'
for name, filename in [('DejaVu','DejaVuSans.ttf'),('DejaVuBold','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONT/filename)))
pdfmetrics.registerFontFamily('DejaVu',normal='DejaVu',bold='DejaVuBold')
BODY = ParagraphStyle('Body',fontName='DejaVu',fontSize=9.2,leading=12.5,spaceAfter=6,textColor='#202020')
SMALL = ParagraphStyle('Small',parent=BODY,fontSize=7.8,leading=10.4,textColor='#555B58',spaceAfter=4)
HEADING = ParagraphStyle('Heading',parent=BODY,fontName='DejaVuBold',fontSize=10.5,leading=14,spaceBefore=7,spaceAfter=5,keepWithNext=True)
TITLE = ParagraphStyle('Title',parent=HEADING,fontSize=18,leading=23,spaceBefore=0,spaceAfter=10)


def paragraph(text,style=BODY):
    text=escape(text)
    text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    text=text.replace('\n','<br/>')
    return Paragraph(text,style)


def save_plot(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=220)
    fig.savefig(FIG/f'{name}.svg')
    plt.close(fig)


def make_figures():
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.titlesize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAAAA5',
        'axes.linewidth':.6,'figure.facecolor':'white','axes.facecolor':'white'})
    data=pd.read_csv(OUT/'learning_curve.csv')
    fig,axes=plt.subplots(1,2,figsize=(WIDTH/72,1.58),layout='constrained')
    for ax,prefix,title,color,marker in zip(axes,['pv','pd'],['PlantVillage val','PlantDoc field_dev'],['#70706C',TEAL],['s','o']):
        ax.errorbar(data.fraction*100,data[prefix+'_mean'],yerr=data[prefix+'_sd'],color=color,marker=marker,ms=3,capsize=2,lw=1)
        ax.set_xticks([10,25,50,100]);ax.set_ylim(bottom=0)
        ax.set_title(title);ax.set_xlabel('Доля train, %',labelpad=2)
        ax.grid(axis='y',color='#E8E8E5',lw=.5)
    axes[0].set_ylabel('Macro-F1',labelpad=3)
    save_plot(fig,'learning')
    dev=pd.read_csv(OUT/'development_results.csv')
    part=dev[dev.fraction.eq(1)&dev.learning_rate.eq(.001)]
    names={'none':'Без аугментаций','flip':'Отражение','rotation':'Поворот','color':'Цвет','crop':'Обрезка','all':'Все вместе'}
    stats=part.groupby('augmentation').field_dev_macro_f1.agg(['mean','std']).reindex(names)
    fig,ax=plt.subplots(figsize=(WIDTH/72,1.63))
    fig.subplots_adjust(left=.235,right=.80,bottom=.25,top=.96)
    y=np.arange(6)
    ax.errorbar(stats['mean'],y,xerr=stats['std'],fmt='o',ms=3,color=TEAL,capsize=2,lw=1)
    ax.set_yticks(y,list(names.values()));ax.invert_yaxis();ax.tick_params(axis='y',length=0)
    ax.set_xlim(0,.06);ax.set_xticks([0,.02,.04,.06]);ax.set_xlabel('Macro-F1 на field_dev',labelpad=2)
    ax.grid(axis='x',color='#E8E8E5',lw=.5)
    for i,r in enumerate(stats.itertuples()):
        ax.text(1.035,i,f'{r.mean:.3f} ± {r.std:.3f}',transform=ax.get_yaxis_transform(),va='center',fontsize=8)
    save_plot(fig,'augmentations')
    frame,_,_=load_data();images=prepare_images(frame)
    ids=frame.index[frame.split.eq('train')&frame.canonical_label.eq('Apple___Apple_scab')].to_numpy()
    idx=np.random.default_rng(42).choice(ids)
    x=torch.from_numpy(np.array(images[[idx]],copy=True)).float()/255
    for mode in ['none','flip','all']:
        torch.manual_seed(3)
        a=augment_batch(x.clone(),mode)[0].permute(1,2,0).numpy()
        PILImage.fromarray(np.round(a*255).astype('uint8')).save(FIG/f'example_{mode}.png')


def table_style(header=True):
    rules=[('FONTNAME',(0,0),(-1,-1),'DejaVu'),('FONTSIZE',(0,0),(-1,-1),8.6),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),
        ('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
    if header:rules += [('FONTNAME',(0,0),(-1,0),'DejaVuBold'),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#B6B6B0')),
                      ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#D8D8D4'))]
    return TableStyle(rules)


def results_table():
    metrics=pd.read_csv(OUT/'test_metrics.csv');metrics=metrics[metrics.scope.eq('common')]
    rows=[['Модель','PlantVillage test','PlantDoc field_test']]
    for model,aug,name in [('logistic','none','Логистическая регрессия'),('knn','none','KNN'),('cnn','none','CNN без аугментаций'),('cnn','all','CNN: все аугментации')]:
        row=[name]
        for split in ['test','field_test']:
            v=metrics[metrics.model.eq(model)&metrics.augmentation.eq(aug)&metrics.split.eq(split)].macro_f1
            row.append(f'{v.mean():.3f} ± {v.std(ddof=1):.3f}' if model=='cnn' else f'{v.iloc[0]:.3f}')
        rows.append(row)
    t=Table(rows,colWidths=[WIDTH*.46,WIDTH*.27,WIDTH*.27]);t.setStyle(table_style());return t


def photo_grid(paths,captions,max_height):
    width=WIDTH/3
    photos=[]
    for path in paths:
        image=Image(str(path));image._restrictSize(width-16,max_height);photos.append(image)
    t=Table([photos,[paragraph(c,SMALL) for c in captions]],colWidths=[width]*3)
    t.setStyle(table_style(False));t.setStyle(TableStyle([('ALIGN',(0,0),(-1,0),'CENTER'),('VALIGN',(0,0),(-1,0),'MIDDLE')]))
    return t


def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#D8D8D4'));canvas.line(40,31,A4[0]-40,31)
    canvas.setFont('DejaVu',7.4);canvas.setFillColor(colors.HexColor('#666A67'))
    canvas.drawString(40,19,'Чекпойнт 3 · PlantVillage / PlantDoc')
    canvas.drawRightString(A4[0]-40,19,str(doc.page))


def main():
    make_figures()
    errors=pd.read_csv(OUT/'error_examples.csv').head(3)
    classes=json.loads((OUT/'protocol.json').read_text())['classes']
    def class_name(index):
        return classes[index].replace('___',' / ').replace('_',' ').strip()
    error_captions=[f'**Метка:** {class_name(row.target)}\n'
                    f'**Ответ:** {class_name(row.pred)}\n'
                    f'p={row.confidence:.3f}' for row in errors.itertuples()]
    tokens={
        '[RESULTS_TABLE]':lambda:[results_table(),Spacer(1,5)],
        '[LEARNING_FIGURE]':lambda:[Image(str(FIG/'learning.png'),width=WIDTH,height=1.58*72),paragraph('Среднее ± SD по трем seed. Шкалы по вертикали различаются.',SMALL)],
        '[AUGMENTATION_FIGURE]':lambda:[Image(str(FIG/'augmentations.png'),width=WIDTH,height=1.63*72),paragraph('Среднее ± SD по трем seed; настройки и число эпох одинаковые.',SMALL)],
        '[AUGMENTATION_EXAMPLES]':lambda:[photo_grid([FIG/f'example_{m}.png' for m in ['none','flip','all']],['Без аугментаций','Отражение','Все преобразования вместе'],54)],
        '[ERROR_EXAMPLES]':lambda:[photo_grid([ROOT/p for p in errors.path],error_captions,78),paragraph('p - вероятность выбранного ответа модели; она не гарантирует его правильность.',SMALL)],
        '[PAGE_BREAK]':lambda:[PageBreak()],
    }
    story=[]
    for block in (OUT/'checkpoint3.md').read_text().strip().split('\n\n'):
        if block in tokens:story.extend(tokens[block]())
        elif block.startswith('# '):story.append(paragraph(block[2:],TITLE))
        elif block.startswith('## '):story.append(paragraph(block[3:],HEADING))
        else:story.append(paragraph(block.replace('\n',' ')))
    path=OUT/'checkpoint3.pdf'
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=33,bottomMargin=40,
        title='Чекпойнт 3. Первые модели',author='Виктория Фокина; Владимир Фатьянов')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(path)


if __name__=='__main__':main()
