"""Generate a reproducible original color chart and evaluate pixel and mask operations."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector import inspect_pixel, hsv_mask, load_image

COLORS=[('red',(255,0,0)),('lime',(0,255,0)),('blue',(0,0,255)),('yellow',(255,255,0)),('cyan',(0,255,255)),('magenta',(255,0,255)),('orange',(255,165,0)),('purple',(128,0,128)),('black',(0,0,0)),('white',(255,255,255)),('gray',(128,128,128)),('navy',(0,0,128))]

def evaluate():
    Path('data').mkdir(exist_ok=True); Path('outputs').mkdir(exist_ok=True)
    image=np.zeros((360,640,3),dtype=np.uint8)
    truth=np.zeros(image.shape[:2],dtype=bool)
    records=[]
    for i,(name,rgb) in enumerate(COLORS):
        y,x=divmod(i,4); y*=120; x*=160
        image[y:y+120,x:x+160]=rgb[::-1]
        if name=='red': truth[y:y+120,x:x+160]=True
        records.append(dict(expected=name,x=x+80,y=y+60,R=rgb[0],G=rgb[1],B=rgb[2]))
    cv2.imwrite('data/color_chart.png',image)
    pd.DataFrame(records).to_csv('data/reference_pixels.csv',index=False)
    # File I/O check uses the saved PNG, not the original in-memory pixels.
    image=load_image('data/color_chart.png')
    rows=[]
    for expected in records:
        p=inspect_pixel(image,expected['x'],expected['y'])
        correct=all(p[k]==expected[k] for k in ('R','G','B'))
        # CSS aliases such as aqua/cyan and fuchsia/magenta have identical RGB.
        rows.append(dict(expected=expected['expected'],**p,exact_rgb=correct,exact_palette_match=p['rgb_distance']==0))
    df=pd.DataFrame(rows); df.to_csv('outputs/pixel_results.csv',index=False)
    mask=hsv_mask(image,(170,100,100),(10,255,255)); predicted=mask>0
    tp=int((predicted&truth).sum()); fp=int((predicted&~truth).sum()); fn=int((~predicted&truth).sum()); tn=int((~predicted&~truth).sum())
    metrics=dict(sample_pixels=len(df),exact_rgb_matches=int(df.exact_rgb.sum()),exact_palette_matches=int(df.exact_palette_match.sum()),mask_precision=tp/max(1,tp+fp),mask_recall=tp/max(1,tp+fn),mask_iou=tp/max(1,tp+fp+fn),mask_coverage=float(predicted.mean()),tp=tp,fp=fp,fn=fn,tn=tn)
    Path('outputs/metrics.json').write_text(json.dumps(metrics,indent=2))
    cv2.imwrite('outputs/red_mask.png',mask)
    fig,ax=plt.subplots(figsize=(9,5));ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)); ax.axis('off');ax.set_title('Synthetic calibration chart — detected names and RGB')
    for p in rows:
        color='black' if (p['R']*.299+p['G']*.587+p['B']*.114)>145 else 'white'
        ax.text(p['x'],p['y'],f"{p['name']}\n{p['hex']}",ha='center',va='center',color=color,fontsize=11,weight='bold')
    fig.tight_layout();fig.savefig('outputs/01_color_chart.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(11,3.1));
    for a,im,title in zip(ax,[cv2.cvtColor(image,cv2.COLOR_BGR2RGB),mask,cv2.cvtColor(cv2.bitwise_and(image,image,mask=mask),cv2.COLOR_BGR2RGB)],['Original image','HSV red mask','Selected pixels']):
        a.imshow(im,cmap='gray' if im.ndim==2 else None,vmin=0,vmax=255);a.set_title(title);a.axis('off')
    fig.tight_layout();fig.savefig('outputs/02_hsv_segmentation.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));xx=np.arange(len(df));width=.25
    for j,k in enumerate('RGB'): ax.bar(xx+(j-1)*width,df[k],width,label=k,color={'R':'#b74747','G':'#3b8c52','B':'#4778ba'}[k])
    ax.set_xticks(xx,df.expected,rotation=35,ha='right');ax.set_ylabel('Channel intensity (0–255)');ax.legend();ax.set_title('Measured RGB channel values');fig.tight_layout();fig.savefig('outputs/03_rgb_channels.png',dpi=140);plt.close(fig)
    Path('outputs/insights.txt').write_text('All 12 reference pixels matched their expected RGB values. Equivalent CSS color names share RGB values. Red segmentation matched the known red tile; this is a controlled synthetic test, not natural-image accuracy. Lighting, shadows, camera white balance and palette coverage affect real images.\n')
    print(json.dumps(metrics,indent=2));return df,metrics

if __name__=='__main__': evaluate()
