"""Desktop GUI: click pixels and adjust HSV mask sliders. Esc/Q exits."""
import argparse
import cv2
import numpy as np
from detector import load_image, inspect_pixel, hsv_mask

def run(path):
    original=load_image(path)
    h,w=original.shape[:2]
    scale=min(1,900/w,650/h)
    dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
    display=cv2.resize(original,(dw,dh),interpolation=cv2.INTER_AREA)
    state={'pixel':inspect_pixel(original,w//2,h//2),'xy':None}
    window='Color Detection - click image'
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow('HSV controls',cv2.WINDOW_NORMAL)
    cv2.namedWindow('Masked image',cv2.WINDOW_NORMAL)
    sliders=[('H min',170,179),('H max',10,179),('S min',100,255),('S max',255,255),('V min',100,255),('V max',255,255)]
    for name,initial,maximum in sliders:
        cv2.createTrackbar(name,'HSV controls',initial,maximum,lambda _: None)
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and 0<=x<dw and 0<=y<dh:
            state['pixel']=inspect_pixel(original,min(w-1,int((x+.5)*w/dw)),min(h-1,int((y+.5)*h/dh)))
            state['xy']=(x,y)
    cv2.setMouseCallback(window,click)
    cv2.imshow('HSV controls',np.full((48,340,3),45,dtype=np.uint8))
    cv2.resizeWindow('HSV controls',380,300)
    cv2.resizeWindow('Masked image',min(dw,500),max(1,round(dh*min(dw,500)/dw)))
    cv2.moveWindow(window,10,10)
    cv2.moveWindow('HSV controls',10,dh+170)
    cv2.moveWindow('Masked image',max(380,dw)+30,10)
    try:
        while True:
            v=[cv2.getTrackbarPos(n,'HSV controls') for n,_,_ in sliders]
            panel=np.full((72,380,3),45,dtype=np.uint8)
            for k,(name,_,_) in enumerate(sliders):
                cv2.putText(panel,f'{name}: {v[k]}',(8+(k%2)*190,18+(k//2)*23),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow('HSV controls',panel)
            canvas=cv2.copyMakeBorder(display,0,100,0,max(0,380-dw),cv2.BORDER_CONSTANT,value=(30,30,30))
            p=state['pixel']
            if state['xy']: cv2.drawMarker(canvas,state['xy'],(255,255,255),cv2.MARKER_CROSS,15,2)
            cv2.rectangle(canvas,(5,dh+5),(45,dh+45),(p['B'],p['G'],p['R']),-1)
            for i,text in enumerate([f"{p['name']}  {p['hex']}",f"RGB {p['R']}, {p['G']}, {p['B']}",f"HSV {p['H']}, {p['S']}, {p['V']}"]):
                cv2.putText(canvas,text,(52,dh+20+i*22),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            try:
                mask=hsv_mask(original,(v[0],v[2],v[4]),(v[1],v[3],v[5]))
                masked=cv2.bitwise_and(original,original,mask=mask)
                msg=f'Mask coverage: {100*np.mean(mask>0):.2f}%'
            except ValueError:
                masked=np.zeros_like(original);msg='Invalid S/V bounds - adjust sliders'
            cv2.putText(canvas,msg,(5,dh+92),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(window,canvas)
            cv2.imshow('Masked image',cv2.resize(masked,(dw,dh)))
            if cv2.waitKey(40)&0xff in (27,ord('q')): break
            if any(cv2.getWindowProperty(n,cv2.WND_PROP_VISIBLE)<1 for n in (window,'HSV controls','Masked image')): break
    finally: cv2.destroyAllWindows()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',default='data/color_chart.png')
    args=parser.parse_args()
    try: run(args.image)
    except (ValueError,cv2.error) as exc: parser.exit(1,f'Error: {exc}\nUse a desktop Python session with GUI support.\n')
