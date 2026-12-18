import numpy as np, json, networkx as nx
from PIL import Image
from skimage.morphology import skeletonize, binary_dilation, disk
im=np.array(Image.open('/home/user/sim/work/jalan.png'));m=im[...,3]>0
from skimage.morphology import dilation
m=dilation(m,disk(1))
sk=skeletonize(m)
H,W=sk.shape
(lon0,lat0),(lon1,lat1)=[[116.71875,-0.98484],[117.03505,-1.29925]]
ys,xs=np.nonzero(sk)
idx={(y,x):i for i,(y,x) in enumerate(zip(ys,xs))}
G=nx.Graph()
for (y,x),i in idx.items():
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if (dy or dx) and (y+dy,x+dx) in idx:
                G.add_edge(i,idx[(y+dy,x+dx)],w=(dx*dx+dy*dy)**.5)
# remove diagonal shortcuts creating triangles: fine
from scipy.spatial import cKDTree as KD
while True:
    comps=sorted(nx.connected_components(G),key=len,reverse=True)
    if len(comps)==1: break
    main=list(comps[0]);kd=KD(np.array([[ys[n],xs[n]] for n in main]))
    best=None
    for c in comps[1:]:
        if len(c)<8: continue
        c=list(c);d,j=kd.query(np.array([[ys[n],xs[n]] for n in c]))
        i=int(np.argmin(d))
        if d[i]<45 and (best is None or d[i]<best[0]): best=(d[i],c[i],main[j[i]])
    if best is None: break
    G.add_edge(best[1],best[2],w=float(best[0]))
print('comps',nx.number_connected_components(G))
comp=max(nx.connected_components(G),key=len); G=G.subgraph(comp).copy()
print('pixels',len(idx),'comp',len(comp))
def km(i):
    y,x=ys[i],xs[i];lon=lon0+(x+.5)/W*(lon1-lon0);lat=lat0+(y+.5)/H*(lat1-lat0)
    return ((lon-116.70)*111.3,(-0.975-lat)*110.6)
keyn=[n for n in G if G.degree(n)!=2]
# cluster junction pixels that are adjacent
K=set(keyn)
# trace chains
seen=set();edges=[]
for s in keyn:
    for nb in G[s]:
        if (s,nb) in seen: continue
        path=[s,nb];prev=s;cur=nb
        while cur not in K:
            nxt=[q for q in G[cur] if q!=prev]
            if not nxt: break
            prev,cur=cur,nxt[0];path.append(cur)
        seen.add((path[-1],path[-2]));seen.add((s,nb))
        if path[0]!=path[-1] or len(path)>3: edges.append(path)
# merge junction pixels: union of key nodes within 2 px
import math
rep={}
pts=np.array([km(i) for i in keyn])
from scipy.spatial import cKDTree
t=cKDTree(pts);pairs=t.query_pairs(0.09)
uf=list(range(len(keyn)))
def f(a):
    while uf[a]!=a: uf[a]=uf[uf[a]];a=uf[a]
    return a
for a,b in pairs: uf[f(a)]=f(b)
groups={}
for i,n in enumerate(keyn): groups.setdefault(f(i),[]).append(i)
node_xy=[];nid={}
for g,mem in groups.items():
    p=pts[mem].mean(0);nid.update({keyn[i]:len(node_xy) for i in mem});node_xy.append(p)
def rdp(P,eps):
    if len(P)<3: return P
    a,b=np.array(P[0]),np.array(P[-1]);d=b-a;L=np.hypot(*d) or 1e-9
    dist=[abs(d[0]*(p[1]-a[1])-d[1]*(p[0]-a[0]))/L for p in P[1:-1]]
    i=int(np.argmax(dist))+1
    if dist[i-1]>eps: return rdp(P[:i+1],eps)[:-1]+rdp(P[i:],eps)
    return [P[0],P[-1]]
E={}
for path in edges:
    a,b=nid[path[0]],nid[path[-1]]
    if a==b: continue
    P=[tuple(node_xy[a])]+[km(i) for i in path[1:-1]]+[tuple(node_xy[b])]
    P=rdp(P,0.03)
    L=sum(math.hypot(P[i][0]-P[i-1][0],P[i][1]-P[i-1][1]) for i in range(1,len(P)))
    if L<0.02: continue
    k=(min(a,b),max(a,b),round(L,2))
    E[k]=(L,P if a<b else P[::-1])
# drop tiny spur edges (dead ends shorter than 150 m) once
deg={}
for (a,b,_) in E: deg[a]=deg.get(a,0)+1;deg[b]=deg.get(b,0)+1
E={k:v for k,v in E.items() if not ((deg[k[0]]==1 or deg[k[1]]==1) and v[0]<0.15)}
used=sorted({n for k in E for n in k[:2]});remap={n:i for i,n in enumerate(used)}
out={'n':[[round(node_xy[n][0],3),round(node_xy[n][1],3)] for n in used],
     'e':[[remap[a],remap[b],[[round(x,3),round(y,3)] for x,y in v[1][1:-1]]] for (a,b,_),v in E.items()]}
G2=nx.Graph();G2.add_edges_from((e[0],e[1]) for e in out['e'])
print('nodes',len(out['n']),'edges',len(out['e']),'components',nx.number_connected_components(G2),'total km',round(sum(v[0] for v in E.values()),1))
s=json.dumps(out,separators=(',',':'));print('bytes',len(s))
open('/home/user/sim/work/roads.json','w').write(s)
