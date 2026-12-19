"""Redraw the reported central values. Run from any working directory."""
from check import check, read
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def panels(i):
    if i==12:
        for s,label in zip('abcd',['Batch size','PER exponent','Learning rate','Algorithm']):
            t=read('fig12'+s)
            yield label,'Iteration','Reward',{k: [(int(r['iteration']),float(r[k])) for r in t] for k in list(t[0])[1:]}
    elif i==13:
        yield 'Per-slot cost ratio','EDs','Optimal / SAPER',{'Annotated ratio':[(int(r['EDs']),float(r['annotated_ratio'])) for r in read('fig13')]}
    else:
        groups={}
        for r in read(f'fig{i:02}'):
            key=(r['panel']+'  '+r['context'],r['axis'],r['metric'])
            x=r['x']
            try:
                x=float(x)
            except ValueError:
                pass
            groups.setdefault(key,{}).setdefault(r['series'],[]).append((x,float(r['value'])))
        for k,g in groups.items():
            yield (*k,g)

def run(out):
    check()
    out.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
    with PdfPages(out/'PLDIS.pdf') as pdf:
        for i in range(8,20):
            data=list(panels(i))
            cols=min(2,len(data))
            rows=(len(data)+cols-1)//cols
            fig,axes=plt.subplots(rows,cols,squeeze=False,figsize=(7*cols,4.35*rows),layout='constrained')
            fig.suptitle(f'PLDIS   /   Fig. {i}    ·    Reference values from the manuscript',fontsize=14)
            for ax,(title,xlabel,ylabel,g) in zip(axes.flat,data):
                for j,(label,pts) in enumerate(g.items()):
                    x,y=zip(*pts)
                    if isinstance(x[0],str):
                        w=.82/len(g)
                        ax.bar([k+w*(j-(len(g)-1)/2) for k in range(len(x))],y,width=w,label=label)
                        ax.set_xticks(range(len(x)),x,rotation=25,ha='right')
                    else:
                        ax.plot(x,y,marker=None if i==12 else 'o',markersize=3,label=label,linewidth=1.25)
                        if i not in (12,14):
                            ax.set_xticks(x)
                ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
                ax.grid(axis='y',alpha=.22)
                ax.set_axisbelow(True)
                ax.legend(fontsize=8,frameon=False,loc='upper left',bbox_to_anchor=(1,.99))
            for ax in list(axes.flat)[len(data):]:
                ax.remove()
            pdf.savefig(fig)
            fig.savefig(out/f'fig{i:02}.png',dpi=145)
            plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/paper-redraw'))
    run(parser.parse_args().out)
