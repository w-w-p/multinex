from pathlib import Path
import cv2,numpy as np,sys
def preview(cache,dest):
    root=Path(cache)
    dest=Path(dest)
    rows=[]
    keys=['raw','v23','v24','v25','gt']
    for which,x0,y0,w,h in [('194653_v0',52,218,180,133),('190612_v0',226,321,211,146),('194653_v2',10,152,180,133)]:
        with np.load(next(root.glob('*'+which+'_preview.npz'))) as z:
            segments=[]
            for key in keys:
                img=z[key][y0:y0+h,x0:x0+w,::-1]
                img=cv2.resize(img,(340,250),interpolation=cv2.INTER_NEAREST)
                img=cv2.copyMakeBorder(img,34,0,0,4,cv2.BORDER_CONSTANT,value=(30,32,30))
                cv2.putText(img,dict(raw='8-frame dark',gt='Lights on',v23='V23-C48',v24='V24-C24',v25='V25 Lab')[key],(8,23),cv2.FONT_HERSHEY_SIMPLEX,.63,(240,240,240),1,cv2.LINE_AA)
                segments.append(img)
            rows.append(np.hstack(segments))
            if which=='194653_v0':
                cv2.imwrite(str(dest/'sample.png'),np.clip(z['v25'][:,:,::-1].astype('float32')+0.5,0,255).astype('uint8'))
    cv2.imwrite(str(dest/'detail.png'),np.clip(np.vstack(rows)+.5,0,255).astype('uint8'))
if __name__=='__main__':
    preview(*sys.argv[1:])
