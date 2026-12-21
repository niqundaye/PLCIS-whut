"""Check reported summaries independently from any training or simulation."""
from pathlib import Path
import csv
import hashlib

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / (name + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def drop(a, b):
    return 100 * (1 - a / b)

def check():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest, filename = line.split()
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() != digest:
            raise ValueError('Changed reference file: ' + filename)
    t = read('table04')
    wins = 0
    for j in range(0,36,3):
        a,b,c = t[j:j+3]
        wins += all(float(a['AID_s']) < float(r['AID_s']) and
                    float(a['TCR_pct']) > float(r['TCR_pct']) for r in (b,c))
    assert wins == 10
    u = read('table05')
    for r in u:
        assert round(float(r['Raw_IR'])-float(r['AN-CycleGAN']),1)==float(r['loss_pp'])
    assert sum(float(r['AN-CycleGAN']) > max(float(r[k]) for k in ('Gaussian','DP-IR','CycleGAN')) for r in u)==11
    print('IV: DABP leads both metrics in 10/12. V: AN leads protected methods in 11/12.')
    for suffix in 'abcd':
        rows=read('fig12'+suffix)
        assert [int(r['iteration']) for r in rows]==list(range(1,1001))
    for r in read('fig13'):
        assert round(100*(1/float(r['annotated_ratio'])-1),2)==float(r['reported_gap_pct'])
    data={}
    for i in (8,9,10,11,14,15,16,17,18,19):
        for r in read(f'fig{i:02}'):
            k=(r['panel'],r['metric'],r['x'],r['series'])
            assert k not in data,k
            data[k]=float(r['value'])
    def at(panel,x,method='SAPER-D3QN'):
        v,=[v for (p,m,a,s),v in data.items() if (p,a,s)==(panel,str(x),method)]
        return v
    assert at('08a','Block1','AN-CycleGAN')==.768
    assert at('09a','Block1','AN-CycleGAN')==.772
    assert at('10c','0.2','AN-CycleGAN')==.245
    assert at('11b','Block1','Pi4B')==98.5
    for panel in 'abcdef':
        for x in {k[2] for k in data if k[0]=='15'+panel}:
            assert at('15'+panel,x)==max(v for (p,m,a,s),v in data.items() if p=='15'+panel and a==x)
    print('16a: AID reduction %.1f%%' % drop(at('16a',10),at('16a',2)))
    for panel in ('17a','17b'):
        print(panel,'PL reductions vs SAC, D3QN, PPO at 30 EDs:',
              [round(drop(at(panel,30),at(panel,30,s)),2) for s in ('SAC','D3QN','PPO')])
    assert [at('18'+p,40) for p in 'abcdef']==[.165,.171,96.3,97.2,.111,1.43]
    for p in 'abc':
        x,y=(at('19'+p,30,s) for s in ('PLCIS','w/o_AN'))
        print('19'+p, 'vs standard CycleGAN:', f'{(x-y)*1000:+.0f} ms' if p=='a' else f'{drop(x,y):.1f}% reduction')
    print('All reference checks passed.')

if __name__=='__main__':
    check()
