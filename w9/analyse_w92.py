import json, sys, math, collections
G=[(1,1),(2,2),(3,4),(5,8),(9,16)]
C={}; top=collections.defaultdict(collections.Counter); pxs=collections.defaultdict(list)
for l in open(sys.argv[1]):
    r=json.loads(l); a=r["arm"]; c=C.setdefault(a,[[0]*10 for _ in G])
    for i,(F,p,U) in enumerate(zip(r["F"],r["px"],r["U"])):
        pos=i+1; g=next(j for j,(lo,hi) in enumerate(G) if lo<=pos<=hi)
        u=F+U*p; b=min(int(u*10),9); c[g][b]+=1
        if pos==2 and b==9: top[a][r["tok"][i]]+=1; pxs[a].append(p)
for a,c in C.items():
    mz=0;arg=None
    for g,row in enumerate(c):
        n=sum(row)
        for b,k in enumerate(row):
            z=(k-n/10)/math.sqrt(n*0.09)
            if abs(z)>abs(mz): mz,arg=z,(g,b)
    lowp=sum(p<0.5 for p in pxs[a])
    print(a, round(mz,3), arg, "pos2/bin9 n",len(pxs[a]),"p<0.5:",lowp, top[a].most_common(4))
