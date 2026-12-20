import csv, json, pathlib, re, numpy as np

P=pathlib.Path(__file__).resolve().parent
B=P
O=P/'outputs'; O.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
base=json.loads((B/'data/inputs.json').read_text(encoding='utf-8-sig'))
prog={(r['시도'],re.sub('[^가-힣0-9]','',r['지역구'])):r for r in read(B/'data/Progressive_254.csv')}
series=[
 dict(name='한국갤럽',start='12/15',end='12/17',release='12/18',method='전화면접',n=1004,v=[32,33,3,2,1],url='https://www.yna.co.kr/view/AKR20261218056552001'),
 dict(name='리얼미터',start='12/10',end='12/11',release='12/14',method='ARS',n=1012,v=[31.5,45,6.5,1.8,1.5],url='https://www.polinews.co.kr/news/articleView.html?idxno=750728'),
 dict(name='조원씨앤아이',start='12/12',end='12/14',release='12/16',method='ARS',n=2001,v=[35.2,43.5,5,2.6,1.8],url='https://www.straightnews.co.kr/news/articleViewAmp.html?idxno=317763'),
 dict(name='한길리서치',start='12/12',end='12/14',release='12/16',method='혼합·ARS 중심',n=1000,v=[29.3,29.5,5,2.6,1.8],url='https://imnews.imbc.com/news/2026/politics/article/10000935_36912.html'),
 dict(name='여론조사꽃',start='12/11',end='12/12',release='12/14',method='전화면접',n=1008,v=[37.2,37,6.4,2.3,1.2],url='https://www.news33.net/news/articleView.html?idxno=119944'),
 dict(name='미디어토마토',start='12/14',end='12/15',release='12/17',method='ARS',n=1032,v=[30.1,44.1,6.8,2.4,1.1],url='https://www.polinews.co.kr/news/articleView.html?idxno=751031')]
names=['더불어민주당','국민의힘','조국혁신당','개혁신당','진보당']
v=np.array([s['v'] for s in series]); avg=v.mean(axis=0)
rs=[x.copy() for x in base['districts'] if x['map']==2024]
assert len(rs)==254
def uplift(t,p,c):return 100*(t/(t+c)-(t-p)/(t-p+c))
agg={}
for x in rs:
    a=prog[x['region'],x['race']]
    t,p,c=map(float,[a['통합표26'],a['진보표26'],a['보수표26']])
    x['up']=uplift(t,p,c);x['ref']=float(a['독자출마시참고율']);x['priority']=a['분류']=='우선 검토'
    z=agg.setdefault(x['region'],[0.,0.,0.]);z[0]+=t;z[1]+=p;z[2]+=c
for x in rs:
    u=uplift(*agg[x['region']]);x['shift']=.75*x['prov24']+.25*(x['prov26']+u)+x['within']+(x['up']-u if x['source']==2026 else 0)
# Recenter district differences within each province using electorate weights.
for reg in agg:
    sub=[x for x in rs if x['region']==reg]; m=np.average([x['within']+(x['up']-uplift(*agg[reg]) if x['source']==2026 else 0) for x in sub],weights=[x['votes'] for x in sub])
    for x in sub:x['shift']-=float(m)
N=40000; rng=np.random.default_rng(202812)
err=np.vstack([rng.normal(0,base['sigma'],(1000,1))+rng.choice(base['local'],(1000,len(rs))) for _ in range(N//1000)])
shift=np.array([x['shift'] for x in rs]); flag=np.array([x['priority'] for x in rs]);ref=np.array([x['ref'] for x in rs])/100
def quota(q,n):
    a=q*n;b=np.floor(a).astype(int);b[np.argsort(-(a-b),kind='stable')[:n-b.sum()]]+=1;return b
cases={'기준':(avg,True,False),'진보당 전국 미합산':(avg,False,False),'면접·ARS 균형':((v[[0,4]].mean(axis=0)+v[[1,2,3,5]].mean(axis=0))/2,True,False),'한국갤럽만':(v[0],True,False),'ARS 중심 조사만':(v[[1,2,3,5]].mean(axis=0),True,False),'진보 독자 출마 가정':(avg,True,True)}
out={}
for name,(poll,inc,third) in cases.items():
    nat=50+.35*(poll[0]+poll[2]+(poll[4] if inc else 0)-poll[1]); h=nat+shift
    # Third candidates draw from the progressive bloc. This is a hypothetical scenario.
    p=np.where(flag,np.minimum(ref,h/100),0) if third else np.zeros(len(rs))
    dh=h/100-p; ch=1-h/100
    wins=np.zeros((N,5),dtype=np.int16); probs=np.zeros((len(rs),3));
    for i in range(0,N,1000):
        hh=np.clip((h+err[i:i+1000])/100,0,1); pp=np.minimum(p,hh)
        win=np.argmax(np.stack([hh-pp,1-hh,pp],axis=2),axis=2)
        for j in range(3):
            wins[i:i+1000,[0,1,4][j]]=(win==j).sum(axis=1);probs[:,j]+=(win==j).sum(axis=0)/N
    q=poll/poll.sum();pr=quota(q,46); totals=wins+pr
    assert np.all(totals.sum(axis=1)==300)
    out[name]=dict(nat=float(nat),poll=list(poll),pr=pr.tolist(),local=wins.mean(axis=0).tolist(),mean=totals.mean(axis=0).tolist(),ranges=np.quantile(totals,[.1,.9],axis=0,method='inverted_cdf').T.tolist(),majority=(totals>=151).mean(axis=0).tolist(),districts=[dict(region=x['region'],name=x['name'],d=float(dh[i]*100),c=float(ch[i]*100),p=float(p[i]*100),prob=probs[i].tolist(),priority=x['priority'],source=x['source']) for i,x in enumerate(rs)])
data=dict(names=names,series=series,avg=avg.tolist(),cases=out)
(P/'result.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
template=(P/'dashboard.html').read_text(encoding='utf8')
(O/'Election2028_20261219.html').write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf8')
for k,z in out.items():print(k,round(z['nat'],3),np.round(z['mean'],2),z['pr'],np.round(z['majority'][:2],3))
