
import numpy as np, math, time
rng = np.random.default_rng(1)
T0 = time.time()
def lse(a):
    m = a.max(1, keepdims=True)
    return (m + np.log(np.exp(a-m).sum(1, keepdims=True)))[:,0]
def logjoint(X, pi, mu, var):
    return (-0.5*(((X[:,None,:]-mu[None])**2)/var[None]).sum(-1)
            - 0.5*np.log(2*np.pi*var).sum(-1)[None] + np.log(pi)[None])

print("=== P1")
K,d,n = 4,2,6000
pi = np.array([0.4,0.3,0.2,0.1]); mu = rng.normal(size=(K,d))*1.5; var = rng.uniform(0.5,2,size=(K,d))
z = rng.choice(K,size=n,p=pi); X = mu[z]+rng.normal(size=(n,d))*np.sqrt(var[z])
def stats(X,pi,mu,var,j):
    lj = logjoint(X,pi,mu,var); lp = lse(lj); r = np.exp(lj-lp[:,None])
    keep = [k for k in range(len(pi)) if k!=j]
    lpm = lse(logjoint(X,pi[keep]/(1-pi[j]),mu[keep],var[keep]))
    l1 = lse(lj[:,keep]) - lp
    return lp, lpm, r, l1
j=3
lp,lpm,r,l1 = stats(X,pi,mu,var,j)
print("identity max err", np.abs((lp-lpm)-(-l1+np.log(1-pi[j]))).max())
L=(lp-lpm).sum(); c=(-l1-r[:,j]).sum(); rho=r[:,j].mean()
print("non-stationary theta: pi_j",pi[j],"rho",rho,"L",L,"c",c,"c-L",c-L,"formula",n*(-np.log(1-pi[j])-rho))
for it in range(4000):
    lj = logjoint(X,pi,mu,var); lpx = lse(lj); rr = np.exp(lj-lpx[:,None])
    N = rr.sum(0); pi = N/n; mu = (rr.T@X)/N[:,None]; var = (rr.T@(X**2))/N[:,None]-mu**2
lp,lpm,r,l1 = stats(X,pi,mu,var,j)
L=(lp-lpm).sum(); c=(-l1-r[:,j]).sum(); rho=r[:,j].mean()
print("EM fixed pt: pi_j-rho", pi[j]-rho, "L",L,"c",c,"c-L",c-L,"bound",n*rho**2/(2*(1-rho)))
B=500; ell=lp-lpm; ph=-l1-r[:,j]; diffs=[]; Ls=[]
for t in range(4000):
    idx = rng.choice(n,B,replace=False); diffs.append(ph[idx].sum()-ell[idx].sum()); Ls.append(ell[idx].sum())
diffs=np.array(diffs); Ls=np.array(Ls)
print("batches B=500 at full-data fixed pt: c-L mean %.3f sd %.3f min %.3f max %.3f frac<0 %.3f ; claimed max overstatement %.4f ; L_B min %.3f"%(diffs.mean(),diffs.std(),diffs.min(),diffs.max(),(diffs<0).mean(),B*pi[j]**2/(2*(1-pi[j])),Ls.min()))
pj = 1/1024; nB = 65536; res=[]; cs=[]
print("claimed number:", nB*pj**2/(2*(1-pj)), "exact:", nB*(-math.log(1-pj)-pj))
for sep in (6.0, 1.0):
    res=[]; cs=[]; Lv=[]
    for t in range(200):
        zj = rng.random(nB) < pj
        x = rng.normal(size=nB) + sep*zj
        la = math.log(1-pj) - 0.5*x**2; lb = math.log(pj) - 0.5*(x-sep)**2
        m = np.maximum(la,lb); lpp = m + np.log(np.exp(la-m)+np.exp(lb-m))
        rj = np.exp(lb-lpp); l1b = la-lpp
        cc = (-l1b-rj).sum(); LL = (-l1b).sum() + nB*math.log(1-pj)
        res.append(cc-LL); cs.append(cc); Lv.append(LL)
    res=np.array(res); Lv=np.array(Lv)
    print("sep %.0f: batch 65536, pi_j=1/1024 at TRUE params: c-L mean %.3f sd %.3f min %.3f max %.3f frac<0 %.2f ; mean c %.2f ; L min %.3f frac L<0 %.2f"%(sep,res.mean(),res.std(),res.min(),res.max(),(res<0).mean(),np.mean(cs),Lv.min(),(Lv<0).mean()))
print("t", time.time()-T0)

print("=== P2")
def gain(Nh, vh, vt, M, lam=16., eps=1e-6, shrink=True):
    Nt = Nh.sum(); dd = vt.size; G=0.
    for N,v in zip(Nh,vh):
        vs = (N*M*v+lam*vt)/(N*M+lam) if shrink else v
        G += N*(0.5*np.sum(np.log(vt+eps)-np.log(vs+eps)) + np.log(N/Nt))
    return G-(2*dd+1)/M
worst=-np.inf; ratio=0
for t in range(60000):
    dd = rng.integers(1,9); M = 10**rng.uniform(0,3); Nh = 10**rng.uniform(-3,5,size=2)
    vt = 10**rng.uniform(-9,3,size=dd); vh = [10**rng.uniform(-12,3,size=dd)*(rng.random(dd)>0.3) for _ in range(2)]
    eps = [1e-6,0.0,1e-2][t%3]
    G = gain(Nh,vh,vt,M,eps=eps); Nt=Nh.sum(); bound = Nt*dd/2*np.log(1+Nt*M/16.)
    worst = max(worst, G-bound); ratio=max(ratio,G/bound)
print("stress: max(G-bound)", worst, "max G/bound", ratio)
d=32; na=2000; m=3
Xa = rng.normal(size=(na,d)); Xa[:na//2,0]+=3; Xa[na//2:,0]-=3
Xj = rng.normal(size=(m,d)); Xj[:,1]+=10
X = np.vstack([Xa,Xj])
pi2 = np.array([na,m])/(na+m)
mu2 = np.vstack([Xa.mean(0), np.eye(d)[1]*10.0]); var2 = np.vstack([Xa.var(0), np.ones(d)])
lj = logjoint(X,pi2,mu2,var2); lp = lse(lj); r = np.exp(lj-lp[:,None])
log1mr_j = lj[:,0]-lp
cj = (-log1mr_j - r[:,1]).sum()
print("log(delta)=log(1-r_ij) on the 3 rare rows", log1mr_j[na:], " naive float 1-r:", 1-r[na:,1])
top = r[:,0]>r[:,1]
zz = (X-mu2[0])/np.sqrt(var2[0]); side = zz[:,0]>0
wts = r[:,0]*top
def wstats(w, X):
    N=w.sum(); mu_=(w[:,None]*X).sum(0)/N; v=(w[:,None]*X**2).sum(0)/N-mu_**2; return N,mu_,v
Np,_,vp = wstats(wts*side, X); Nm,_,vm = wstats(wts*(~side), X); Nt,_,vt = wstats(wts, X)
for M in (1,20):
    G = gain(np.array([Np,Nm]),[vp,vm],vt,M)
    print("M_a=%d: c_j=%.1f  G_a=%.1f  bound(ii)=%.0f  log(1/delta) needed for m=3 to beat bound: %.0f"%(M,cj,G,Nt*d/2*np.log(1+Nt*M/16.), Nt*d/2*np.log(1+Nt*M/16.)/3+1))
print("t", time.time()-T0)

print("=== P3")
print("const", 0.5*math.log(math.pi/(math.pi-2)), math.log(2), 0.5*math.log(math.pi/(math.pi-2))-math.log(2))
d=5; u=rng.normal(size=d); u/=np.linalg.norm(u)
Z=rng.normal(size=(2000000,d)); h = Z@u>0
vh = Z[h].var(0); print("cond var max err", np.abs(vh-(1-2/np.pi*u**2)).max(), " other side", np.abs(Z[~h].var(0)-(1-2/np.pi*u**2)).max())
print("bracket MC", 0.5*np.sum(np.log(Z.var(0)/vh))+np.log(h.mean()), "formula", 0.5*np.sum(-np.log(1-2/np.pi*u**2))-math.log(2))
vals=[]
for t in range(20000):
    dd=rng.integers(1,30); uu=rng.normal(size=dd); uu/=np.linalg.norm(uu); vals.append(0.5*np.sum(-np.log(1-2/np.pi*uu**2))-math.log(2))
print("random u: max bracket", max(vals), "min", min(vals), " uniform-u limit", 1/math.pi-math.log(2))
# nested counterexample, 1-D quadrature. r-weighted top rows of a: density prop to pi_a f_a on {pi_a f_a > pi_b f_b}
zg = np.linspace(-12,12,2400001); dz=zg[1]-zg[0]
phi_ = np.exp(-0.5*zg**2)/math.sqrt(2*math.pi)
def bracket_w(w):
    out=[]; Nt=w.sum(); mt=(w*zg).sum()/Nt; vt=(w*zg**2).sum()/Nt-mt**2; tot=0
    for sgn in (1,-1):
        wh = w*((sgn*zg)>0); N=wh.sum(); mh=(wh*zg).sum()/N; v=(wh*zg**2).sum()/N-mh**2
        b = 0.5*math.log(vt/v)+math.log(N/Nt); out.append(b); tot+=N/Nt*b
    return out, tot
for (pa,sb) in ((0.5,0.1),(0.3,0.3),(0.2,0.5),(0.1,0.5),(0.05,0.7)):
    fb = np.exp(-0.5*(zg/sb)**2)/(sb*math.sqrt(2*math.pi))
    topm = (pa*phi_ > (1-pa)*fb)
    cc = np.abs(zg[~topm]).max()
    out,tot = bracket_w(pa*phi_*topm)
    print("nested: pi_a=%.2f sigma_b=%.1f  hole |z|<%.3f  top-mass frac of a %.3f  bracket(+,-)=%.3f,%.3f"%(pa,sb,cc,(phi_*topm).sum()*dz,out[0],out[1]))
for c in (0.5,1.0,2.0):
    out,tot = bracket_w(phi_*(zg<c)); print("one-sided trunc z<%.1f (cut at mu_a=0): brackets %.3f %.3f mass-weighted %.4f"%(c,out[0],out[1],tot))
    out,tot = bracket_w(phi_*(np.abs(zg)<c)); print("two-sided trunc |z|<%.1f: bracket %.4f"%(c,out[0]))
# isotropic nested in d dims (MC), cut along e_1
for dd,pa,sb in ((2,0.1,0.5),(8,0.1,0.5),(8,0.3,0.7),(2,0.3,0.3)):
    Zd = rng.normal(size=(1500000,dd)); r2=(Zd**2).sum(1)
    topm = r2*(1/sb**2-1)/2 > math.log((1-pa)/pa) - dd*math.log(sb)
    Zt = Zd[topm]; hh = Zt[:,0]>0
    b = 0.5*np.sum(np.log(Zt.var(0)/Zt[hh].var(0)))+math.log(hh.mean())
    print("isotropic nested d=%d pi_a=%.1f sigma_b=%.1f: top frac %.3f bracket %.3f"%(dd,pa,sb,topm.mean(),b))
# shrinkage direction, non-null
Nh=np.array([10.,1000.]); vh=[np.array([5.0]),np.array([0.5])]; vt=np.array([0.6])
print("non-null: G no shrink %.3f, G shrink %.3f (M=1)"%(gain(Nh,vh,vt,1.,shrink=False),gain(Nh,vh,vt,1.,shrink=True)))
vh0=[np.array([1-2/np.pi])]*2
print("null d=1: G/N no shrink %.4f shrink(N=50 each,M=1) %.4f"%((gain(np.array([50.,50.]),vh0,np.array([1.]),1.,eps=0,shrink=False)+3)/100,(gain(np.array([50.,50.]),vh0,np.array([1.]),1.,eps=0)+3)/100))
print("t", time.time()-T0)

print("=== P4")
T=40; al = rng.uniform(0.02,1,size=T)
w=om=0.; cs = 3+2*rng.normal(size=(400000,T)); C=np.zeros(400000)
for t in range(T):
    w=(1-al[t])*w+al[t]; om=(1-al[t])**2*om+al[t]**2; C=(1-al[t])*C+al[t]*cs[:,t]
beta = np.array([al[s]*np.prod(1-al[s+1:]) for s in range(T)])
print("w-sum beta",w-beta.sum(),"w-(1-prod)",w-(1-np.prod(1-al)),"om-sum beta^2",om-(beta**2).sum())
print("E[C/w]",(C/w).mean(),"E[C]",C.mean(),"w*cbar",w*3,"Var(C/w)",(C/w).var(),"tau^2/M",4*om/w**2,"M",w*w/om)
al2 = 1/np.arange(1,11); print("alpha_t=1/t: beta =", np.round([al2[s]*np.prod(1-al2[s+1:]) for s in range(10)],4))
print("t", time.time()-T0)

print("=== P5")
def mstep(N,S,Q,eps):
    pi = N/N.sum(); mu = S/N[:,None]; var = np.maximum(Q/N[:,None]-mu**2,0)+eps
    return pi,mu,var
def run(n,B,alpha,passes,seed):
    r_ = np.random.default_rng(seed); K,d=3,2
    tmu = np.array([[0,0],[4,0],[0,5.]]); tvar = np.array([[1,1],[0.5,2],[2,0.3]]); tpi=np.array([.5,.3,.2])
    z = r_.choice(K,size=n,p=tpi); X = tmu[z]+r_.normal(size=(n,d))*np.sqrt(tvar[z])
    pi = np.ones(K)/K; mu = X[r_.choice(n,K,replace=False)].copy(); var = np.tile(X.var(0),(K,1))
    N=np.zeros(K); S=np.zeros((K,d)); Q=np.zeros((K,d))
    for p in range(passes):
        last = p==passes-1; perm = r_.permutation(n)
        if last:
            q=np.zeros((n,K)); Nb=np.zeros(K); Sb=np.zeros((K,d)); Qb=np.zeros((K,d))
        for s in range(0,n,B):
            idx = perm[s:s+B]; xb = X[idx]
            lj = logjoint(xb,pi,mu,var); lpb = lse(lj); rb = np.exp(lj-lpb[:,None])
            n_=rb.sum(0); s_=rb.T@xb; q_=rb.T@(xb**2)
            N=(1-alpha)*N+alpha*n_; S=(1-alpha)*S+alpha*s_; Q=(1-alpha)*Q+alpha*q_
            if last:
                q[idx]=rb; Nb+=n_; Sb+=s_; Qb+=q_
            pi,mu,var = mstep(N,S,Q,1e-6)
    thT=(pi,mu,var); thb = mstep(Nb,Sb,Qb,0.0); thbe = mstep(Nb,Sb,Qb,1e-6)
    Lf = lambda th: lse(logjoint(X,*th)).sum()
    Ff = lambda th: (q*(logjoint(X,*th)-np.log(np.maximum(q,1e-300)))).sum()
    worst=-np.inf
    for t in range(300):
        s=10**r_.uniform(-4,-0.5)
        p2 = thb[0]*np.exp(s*r_.normal(size=K)); p2/=p2.sum()
        th2=(p2, thb[1]+s*r_.normal(size=(K,d)), thb[2]*np.exp(s*r_.normal(size=(K,d))))
        worst=max(worst,Ff(th2)-Ff(thb))
    KL = Lf(thT)-Ff(thT)
    print("n=%d B=%d alpha=%.2f passes=%d: sumNbar-n=%.2e  F(q,thbar)-F(q,thT)=%.3f  max_pert[F(q,th')-F(q,thbar)]=%.2e  L(thbar)=%.3f L(thT)=%.3f KL=%.3f  slack of ineq=%.3f  L(thbar)-L(thT)=%.3f  F(thbar_eps)-F(thbar_0)=%.2e"%(n,B,alpha,passes,Nb.sum()-n,Ff(thb)-Ff(thT),worst,Lf(thb),Lf(thT),KL,Lf(thb)-(Lf(thT)-KL),Lf(thb)-Lf(thT),Ff(thbe)-Ff(thb)))
run(4000,200,0.3,3,0); run(4000,200,0.3,3,1); run(20000,2000,0.7,1,2); run(20000,2000,0.7,1,3); run(20000,1000,0.5,1,4)
# degenerate
x = np.concatenate([np.random.default_rng(5).normal(size=500),[1000.0]])[:,None]
lj = logjoint(x,np.array([.99,.01]),np.array([[0.],[1000.]]),np.array([[1.],[1.]])); q=np.exp(lj-lse(lj)[:,None])
N=q.sum(0); mu_=(q.T@x)/N[:,None]; v=(q.T@x**2)/N[:,None]-mu_**2
print("degenerate: Nbar",N,"raw var",v.ravel(),"min q col2 excluding outlier",q[:-1,1].max())
print("t", time.time()-T0)
