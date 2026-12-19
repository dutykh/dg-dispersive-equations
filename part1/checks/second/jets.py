# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Second exact computation, independent of ldg_symbol.py and of the checks c01-c13: the cell matrices
from the weak form, the Bloch symbols of words, and exact jets of the simple physical eigenvalue.

The shifted Legendre polynomials are integrated exactly; blocks(n, a) is the Bloch symbol of one DG derivative
with trace a, split by powers of z, and word(n, W) the symbol of the product. jet(n, W, e, K, cap) expands the
physical eigenvalue of L + v t^(N-1) A_e, t = i theta, in powers of t and v, by solving the eigenvalue equation
order by order with the mean of the eigenvector fixed to one (exact rational arithmetic throughout).

Run as a script, it checks: the four terms of formula (69) of Le Roux (2022), as printed, for the words (1,1,0)
and (0,1,1) and every degree 2 <= n <= 16, and for n = 1 the corrected term of order (kh)^6; the error calculus
(Theorem A of the article) at first and second order, the second-order transport law and the term quadratic in
the transport for the eight corner words, for words of length one to six with rational traces, and for the other
words listed at the end, n = 1..6; and, for n = 0..6, the determinant of the symbol of one DG derivative, its
kernel vector phi_n, the reflection rule, the kernels at z = 1 and z = -1 and the compression of the derivative of
the central symbol on them.
"""
from sympy import Matrix, Rational as Q, zeros, eye, symbols, cancel, diag, legendre, diff, Poly, expand
from math import factorial as F
from functools import cache
from itertools import product
x,z,d,w=symbols('x z d w')
H=Q(1,2)
@cache
def weak(n):
    p=[legendre(j,2*x-1) for j in range(n+1)]
    def integ(f): return sum(a/(i+1) for (i,),a in Poly(f,x).terms())
    M=Matrix(n+1,n+1,lambda i,j:integ(p[i]*p[j]))
    G=Matrix(n+1,n+1,lambda i,j:integ(p[j]*diff(p[i],x)))
    l,r=[Matrix([f.subs(x,t) for f in p]) for t in (0,1)]
    return M,G,l,r
@cache
def blocks(n,a):
    M,G,l,r=weak(n)
    return {-1:-(1-a)*M.inv()*l*r.T,0:M.inv()*(-G+(1-a)*r*r.T-a*l*l.T),1:a*M.inv()*r*l.T}
def word(n,W):
    B={0:eye(n+1)}
    for a in W:
        D={}
        for i,X in B.items():
            for j,Y in blocks(n,a).items():
                D[i+j]=D.get(i+j,zeros(n+1))+X*Y
        B=D
    return B
def at(B,u):return sum((X*Q(1)*u**i for i,X in B.items()),zeros(next(iter(B.values())).rows))
def jet(n,W,e,K,cap):
    # t=i theta, lambda for L+v t^(N-1) A_e. Mean of eigenvector fixed at one.
    N=len(W)
    def coeff(B,j):return sum((X*Q(i**j,F(j)) for i,X in B.items()),zeros(n+1))
    B=word(n,W)
    A=[coeff(B,j) for j in range(K+1)]
    E=[coeff(blocks(n,e),j) for j in range(K+1)]
    R=diag(0,A[0][1:,1:].inv())
    U={(0,0):eye(n+1)[:,0]}
    L={}
    for j in range(1,K+1):
        for m in range(min(cap,j//max(1,N-1))+1):
            b=zeros(n+1,1)
            for i in range(j):
                if (i,m) in U:b+=A[j-i]*U[i,m]
                if i<=j-N+1 and (i,m-1) in U:b+=E[j-i-N+1]*U[i,m-1]
                for q in range(m+1):
                    if (i,q) in U and (j-i,m-q) in L:b-=L[j-i,m-q]*U[i,q]
            L[j,m]=b[0]
            U[j,m]=-R*b
    return L
def constant(n):return Q(F(n),F(2*n+1))**2/2
def check(n,W,e,lr=False):
    W=list(map(Q,W));e=Q(e)
    N=len(W);p=2*n+1;C=constant(n);s=(-1)**(n+1)
    c=[(1-2*a)**((-1)**n) for a in W]
    K=N+p+(3 if lr else max(2,N-1))
    J=jet(n,W,e,K,K//2 if lr else (2 if N>1 else 0))
    def coeff(j,m=0):return J.get((j+N,m),0)
    def cyc(a,r):return sum(y*a[i-r] for i,y in enumerate(a))
    S=-Q(N*(n+1),p+2)+cyc(c,0)/2+cyc(c,1)/(2*p)
    assert [coeff(j) for j in range(p+2)]==[1]+[0]*(p-1)+[s*C*sum(c),s*C*S],(n,W)
    if N==1:return
    a,b=W[0],W[-1]
    T=1-2*e if n%2==0 else (1-2*a-2*b+2*e)/((1-2*a)*(1-2*b))
    D=lambda r:cyc(c+[T],r)-cyc(c,r)
    T2=-Q(n+1,p+2)+D(1)/2+D(2)/(2*p)
    assert [coeff(j,1) for j in range(p+2)]==[1]+[0]*(p-1)+[s*C*T,s*C*T2]
    M,G,l,r=weak(n);u=(r-l)[1:,:]
    tau=(u.T*at(word(n,W),Q(1))[1:,1:].inv()*M.inv()[1:,1:]*u)[0]
    f=2*(n%2)
    Xi=2*s*tau*(a-e)*(b-e)/((1-f*a)*(1-f*b))
    if N==2:assert Xi==(T-c[0])*(T-c[1])/(2*p)
    assert [coeff(j,2) for j in range(p+N)]==[0]*(p+N-1)+[s*C*Xi]
    if lr:
        # normalized frequency = -lambda/t^3, v=-w
        pred=[-C*(w+1),-2*C*((n+2)*w+n)/(p*(p+2)),C*((n+3)*w+n-1)/(2*p**2),
          C*((n+1)*(2*n*n-5*n-1)+(2*n**3+9*n**2+6*n+2)*w-(2*n+5)*w**2)/((2*n-1)*(2*n+5)*p**3)]
        if n==1:
            pred[-1]+=(3+4*w*w)*C**2
            assert expand(pred[-1]-(28*w*w+152*w-1)/108864)==0
        for j in range(p+4):
            y=-sum(L*(-w)**m for (k,m),L in J.items() if k==j+3)
            target=w-1 if j==0 else 0 if j<p else pred[j-p]*[-s,s,s,-s][j-p]
            assert expand(y-target)==0,(n,j,y,target)
    if sum(c)==0 and N==3:print('balanced Im coefficient',n,W,-s*coeff(p+2))
def structure(n):
    A=at(blocks(n,d),z)
    assert cancel(A.det(method='domain-ge')-Q(F(2*n+1),F(n))*(1-1/z)*(1-d+(-1)**n*d*z))==0
    if n:
        assert all(cancel(t)==0 for t in A[:,n].subs(z,(-1)**(n+1)*(1-d)/d))
    M,G,l,r=weak(n)
    assert (M*A+A.subs({d:1-d,z:1/z}).T*M).applyfunc(expand)==zeros(n+1)
    for q in (1,-1):
        B=A.subs(z,q)
        for a in (0,H,1,Q(3,4)):
            ker=[0] if q==1 else []
            if a==H and q==(-1)**(n+1):ker.append(n)
            assert B.subs(d,a).nullspace()==[eye(n+1)[:,j] for j in ker]
            if a==H and ker:
                assert (q*A.diff(z).subs({z:q,d:H})).extract(ker,ker)==diag(*[1 if i==0 and q==1 else -2*n-1 for i in ker])
        if q==(-1)**(n+1):
            assert cancel(B[int(n%2):,int(n%2):].det()-(2-n%2)*Q(F(2*n+1),F(n))*(1-2*d))==0
if __name__=='__main__':
    for n in range(1,17):
        for W in ([1,1,0],[0,1,1]):check(n,W,0,True)
        print('69',n,flush=True)
    for n in range(7):
        structure(n)
        if not n:continue
        for W in product((0,1),repeat=3):check(n,W,H)
        for N in range(1,7):check(n,[Q(1,4),Q(2,3),-1,2,Q(1,5),Q(3,4)][:N],Q(1,3))
        check(n,[0,1],0)
        if n%2:
            for a in (Q(1),Q(9,10)):check(n,[a,a,(3-2*a)/4],0)
        else:
            check(n,[Q(3,4),Q(3,4),0],0)
            check(n,[H],0);check(n,[H,1,H,0],H)
        print('general',n,flush=True)
