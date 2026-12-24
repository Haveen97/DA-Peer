"""Publication-ready confusion matrices from stored test predictions."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def confusion_figure(predictions, output):
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    with np.load(predictions,allow_pickle=False) as data:
        y,p,classes=data['y_true'],data['prob'],data['classes'].astype(str)
    C=len(classes); pred=(p[:,1]>=.5).astype(int) if C==2 else p.argmax(1)
    cm=confusion_matrix(y,pred,labels=np.arange(C))
    norm=100*cm/np.maximum(cm.sum(1,keepdims=True),1)
    np.savetxt(output.with_name(output.name+'_normalized.csv'),norm,delimiter=',',fmt='%.8f')
    side=max(4.2,min(12,0.44*C+2.1))
    fig,ax=plt.subplots(figsize=(side,side),layout='constrained')
    im=ax.imshow(norm,vmin=0,vmax=100,cmap='Blues',interpolation='nearest')
    ax.set_xticks(np.arange(C),classes,rotation=45,ha='right',fontsize=8)
    ax.set_yticks(np.arange(C),classes,fontsize=8)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
    for i,j in np.ndindex(cm.shape):
        if norm[i,j]>=.1:
            ax.text(j,i,f'{norm[i,j]:.1f}',ha='center',va='center',fontsize=7 if C<=15 else 5,color='white' if norm[i,j]>55 else 'black')
    fig.colorbar(im,ax=ax,shrink=.8,label='Row-normalized percentage')
    for ext in ('png','pdf','svg'): fig.savefig(output.with_suffix('.'+ext),dpi=600 if ext=='png' else 150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('predictions',type=Path); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); confusion_figure(a.predictions,a.output)

if __name__ == '__main__':
    main()
