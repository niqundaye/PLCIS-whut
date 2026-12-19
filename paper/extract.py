"""Recover the CSVs from the specific revision, if you have the PDF.

Tested on Linux with PyMuPDF 1.26.6 and Poppler pdftotext.
Run python paper/extract.py path/to/manuscript.pdf NEW_DIRECTORY
The chart frames, legend order, table lines, tick scales and precision below
are revision-specific. No pages or identifying text are exported.
"""
import argparse
import hashlib
import subprocess
from pathlib import Path
import fitz
import csv

parser = argparse.ArgumentParser()
parser.add_argument("pdf",type=Path)
parser.add_argument("out",type=Path)
args = parser.parse_args()
if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != "567e08b5b23935bf8564665f31b303d166a362e172437355f6148ec33f709cd5":
    raise SystemExit("Different revision. Recalibrate before extracting.")
doc=fitz.open(args.pdf)
def draw(n):
    return doc[n-1].get_drawings()
raw=subprocess.check_output(["pdftotext","-raw",str(args.pdf.resolve()),"-"]).decode().split("\n")
args.out.mkdir(parents=True,exist_ok=False)
def save(name,head,rows):
 with open(args.out/(name+'.csv'),'w') as f:
  c=csv.writer(f,lineterminator='\n');c.writerow(head.split());c.writerows(rows)
t=[]
for l in raw[2020:2036]:
 if l in ['10','20','30']:ed=l
 if ' / ' in l:
  m,*v=l.replace('/','').split()
  for i,b in enumerate(['DABP','DALP','AMSAC']):t.append([ed,m,b,*v[i*2:i*2+2]])
assert len(t)==36
save('table04','EDs model method AID_s TCR_pct',t)
t=[]
for l in raw[2364:2378]:
 if '–' in l:m=l.split()[0];continue
 s,*v=l.replace('Block ','Block').split()
 t.append([m,s,*v])
assert len(t)==12
save('table05','model boundary Raw_IR Gaussian DP-IR CycleGAN AN-CycleGAN loss_pp',t)
D={i:draw(i) for i in range(12,16)}
A=[]
for n,L in D.items():
 for a in L:
  r=a['rect'];x,y,w,h=r.x0,r.y0,r.width,r.height
  if a['fill'] and 50<w<115 and 25<h<85 and len(a['items'])==1 and a['items'][0][0]=='re' and round(w)!=83 and (n!=12 or x>310) and (n!=15 or y<509): A.append((n,r))
def series(i,bar=False):
 n,r=A[i];out=[]
 for a in D[n]:
  b=a['items'];q=a['rect'];c=a['fill' if bar else 'color']
  if c and max(c)-min(c)>.17 and q.width>r.width*.42 and (r+(-.05,-.05,.05,.05)).contains(q) and b[0][0]==('re' if bar else 'l'):
   pts=[(z[1].x0,z[1].y0) for z in b] if bar else [b[0][1]]+[z[-1] for z in b]
   out.append(pts)
 return out
pr='Raw_IR Gaussian DP-IR CycleGAN AN-CycleGAN'.split()
hw='Pi3B+ Pi4B Nano4GB OrinNano8GB OrinNX16GB'.split()
sch='SAPER-D3QN SAC D3QN PPO Neur ALI AEI'.split()
models='YOLOv2 VGG16 AlexNet Inception-V3 ViT-L MobileNetV3'.split()
eds=[10,15,20,25,30]
blk=['Block'+str(k) for k in range(1,6)]
R={}
def panel(f,i,metric,ctx,axis,xs,names,lo,hi,bar=False,prec=3):
 r=A[i][1];ss=series(i,bar)
 assert len(ss)==len(names),(f,i,len(ss),names)
 for name,pts in zip(names,ss):
  ys=[round((651.5061-y)*2/18.3752 if i==25 else lo+(r.y1-y)/r.height*(hi-lo),prec) for x,y in pts]
  if len(ys)==2 and len(xs)>2 and ys[0]==ys[1]:ys=ys[:1]*len(xs)
  xx=xs
  if i==1 and len(ys)==5:ys.insert(0,0.0) # collapsed bar at the baseline
  assert len(ys)==len(xx),(f,i,name,ys)
  for x,z in zip(xx,ys):R.setdefault(f[:2],[]).append([f,metric,ctx,axis,x,name,z])
for i in range(6):
 panel('08'+'abcdef'[i],i,['SSIM','LPIPS','PSNR_dB'][i%3],['VGG16','YOLOv2'][i//3],'boundary',blk+['FC' if i<3 else 'Head'],pr,0,[1.06,1.06,55,1.06,1.05,55][i],True)
for i,m in enumerate(['VGG16','YOLOv2','AlexNet']):
 panel('09'+'abc'[i],6+i,'SSIM',m,'boundary',blk+['Head' if i==1 else 'FC'],pr,.1 if not i else 0,1.02)
 panel('10'+'abc'[i],9+i,'SSIM' if i==2 else 'PL',m,'noise' if i==2 else 'boundary',[.02,.05,.1,.15,.2] if i==2 else blk+['Head' if i==1 else 'FC'],pr,.15 if i==2 else 0,.8 if i==2 else 1)
for j,p in enumerate(series(12,True)):
 for x,(_,y) in zip(hw,p):R.setdefault('11',[]).append(['11a',['download_s','download_J'][j],'AlexNet','platform',x,'G_AB',round((A[12][1].y1-y)/A[12][1].height*[10,25][j],2)])
for j in range(2):panel('11'+'bc'[j],13+j,['generator_ms','generator_mJ'][j],'AlexNet','boundary',blk+['FC'],hw,0,[200,700][j],True,2)
for i,names in enumerate(['32 64 256 128','0.4 0.8 0.5 0.7 0.6','1e-5 1e-2 1e-4 1e-3','D3QN PER-D3QN SA-D3QN SAPER-D3QN normalized']):
 r=A[15+i][1];curves=[p for p in series(15+i) if len(p)>=990][-len(names.split()):]
 v={}
 for name,p in zip(names.split(),curves):
  v[name]={round(1000*(x-r.x0)/r.width):round(-.1-.75*(y-r.y0)/r.height,4) for x,y in p}
 assert len(v)==len(names.split()) and all(len(t)>=1000 for t in v.values())
 save('fig12'+'abcd'[i],'iteration '+' '.join(v),[[k]+[t[k] for t in v.values()] for k in range(1,1001)])
save('fig13','EDs instances annotated_ratio reported_gap_pct',[[i,15,r,g] for i,r,g in zip(range(2,6),[.991,.987,.981,.972],[.91,1.32,1.94,2.88])])
for name,pts in zip(['SAPER-D3QN','SAC','D3QN','PPO','Lyapunov','Neur'],series(20)):
 for x,y in pts:R.setdefault('14',[]).append(['14','privacy_cost','Pareto','AID_s',round(.14+(x-196.1559)*.04/15.7081,4),name,round(.10+(126.1864-y)*.05/9.2946,4)])
for i in range(6):
 panel('15'+'abcdef'[i],21+i,'AP' if i<3 else 'TP_tasks_s',['OrinNX16GB','OrinNano8GB','Nano4GB'][i%3],'model',models,sch[:5],0,[2,2,2,10,8,6][i],True,2)
for i in range(4):panel('16'+'abcd'[i],27+i,'AID_s','VEC',['RSUs','EDs_per_km2','SNR_dB','model'][i],[[2,4,6,8,10],[.2,.4,.6,.8,1,1.2],[-6,-3,0,3,6,9],models[:4]][i],sch,[.08,.1,.1,0][i],[.45,.4,.5,1][i],i==3)
for i in range(2):
 for j in range(2):panel('17'+'ab'[i],31+2*i+j,'PL',['YOLOv2','AlexNet'][i],'EDs',eds,sch[:4] if j else ['Neur','AEI','ALI'],0 if j else [.93,.91][i],.18 if j else 1.04)
for i in range(6):panel('18'+'abcdef'[i],35+i,['AID_s','AID_s','TCR_pct','TCR_pct','ATC','AP'][i],'YOLOv2' if i in [0,2] else 'AlexNet','MHz',[20,25,30,35,40],sch,[.1,.1,40,40,.1,.8][i],[.3,.31,100,100,.22,1.8][i])
for i in range(3):panel('19'+'abc'[i],41+i,['AID_s','PL','SSIM'][i],'ablation','EDs',eds,['PLDIS','w/o_DABP','w/o_AN','D3QN-based','w/o_DABP+AN'],0,[.3,.22,1][i],True)
for f,t in R.items():save('fig'+f,'panel metric context axis x series value',t)
for path in sorted(Path(__file__).parent.glob('*.csv')):
    if path.read_bytes()!=(args.out/path.name).read_bytes():
        raise ValueError('Mismatch in '+path.name)
print('CSV extraction matches the reference set.')
