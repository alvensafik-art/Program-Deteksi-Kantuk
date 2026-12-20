"""Evaluasi kotak per kelas. Pencocokan satu-ke-satu per citra dan ambang IoU."""
import numpy as np
NAMA = ["fokus", "kantuk"]

def sudut(t):
    return np.column_stack([t[:,1:3]-t[:,3:]/2,t[:,1:3]+t[:,3:]/2]).clip(0,1)

def kumpulkan(gt,pred):
    classes=[]
    for c in range(len(NAMA)):
        matches=[]; scores=[]; total=0
        for labels,det in zip(gt,pred,strict=True):
            boxes=sudut(labels[labels[:,0]==c]);total+=len(boxes)
            sub=det[det[:,5]==c]
            sub=sub[np.argsort(-sub[:,4],kind='stable')]
            scores.extend(sub[:,4]);tp=np.zeros((len(sub),10),bool)
            if len(boxes) and len(sub):
                hi=np.minimum(sub[:,None,2:4],boxes[None,:,2:4])
                lo=np.maximum(sub[:,None,:2],boxes[None,:,:2])
                inter=np.maximum(hi-lo,0).prod(2)
                union=(sub[:,2:4]-sub[:,:2]).prod(1)[:,None]+(boxes[:,2:4]-boxes[:,:2]).prod(1)[None,:]-inter
                overlap=inter/np.maximum(union,1e-9)
                for k,batas in enumerate(np.linspace(.5,.95,10)):
                    used=np.zeros(len(boxes),bool)
                    for j in np.flatnonzero(overlap.max(1)>=batas):
                        ov=np.where(used,-1,overlap[j]);idx=ov.argmax()
                        if ov[idx]>=batas:
                            tp[j,k]=True;used[idx]=True
            matches.append(tp)
        order=np.argsort(-np.array(scores),kind='stable')
        classes.append((total,np.array(scores)[order],np.concatenate(matches)[order]))
    return classes

def ringkas(classes,threshold=.2):
    rows=[]
    for nama,(total,scores,tp) in zip(NAMA,classes):
        n=int((scores>=threshold).sum());hits=int(tp[:n,0].sum())
        p=hits/max(n,1);r=hits/max(total,1)
        cumul=tp.cumsum(0);pres=cumul/np.arange(1,len(tp)+1)[:,None];aps=[]
        for k in range(10):
            env=np.maximum.accumulate(pres[::-1,k])[::-1]
            idx=np.searchsorted(cumul[:,k]/max(total,1),np.linspace(0,1,101))
            aps.append(np.r_[env,0][idx].mean())
        rows.append(dict(Kelas=nama,Objek=total,TP=hits,FP=n-hits,FN=total-hits,
                         Precision=p,Recall=r,F1=2*p*r/max(1e-10,p+r),AP50=aps[0],mAP50_95=np.mean(aps)))
    return rows
