# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Second exact computation by resultants and root counts, with the cell matrices and words of jets.py.

Run as a script, it checks the following finite assertions in exact arithmetic. Stability over the whole unit
circle of the words (1,1,1/4), (9/10,9/10,3/10) and (3/4,3/4,0) for n = 1..6: a purely imaginary eigenvalue
would make P(y, z) and P(-y, 1/z) share a root, so the resultant in y, mapped to the real line by a Cayley
transform, must have its only real root at the phase 0, and the Hurwitz determinants at z = -1 must be positive.
For n = 1: the values of the Legendre polynomials at the equally spaced nodes, the matrices at z = 1 of the
words (0,1,0) and (0,0,1) with a transport term, the trace and the determinant of the symbols of (1,1,0) and
(0,1,1) with a transport term, the middle trace of the two fifth-order words, and the matrix L(pi) of the word
110100010 with its complex eigenvalues. The algebraic identity between the two forms of the second-order transport
law. The words of odd length up to nine with one net trace and no anti-palindromic rotation, with the sign tests
on them. The residual of the characteristic polynomial of one DG derivative at the series of its physical
eigenvalue, for a symbolic trace and n = 1..7. The spectral gaps of the scheme (1,1,0) for n = 4, 5, 6: no
eigenvalue has the real part h = 8000, 20000, 50000 at any phase (resultant in y of P(y, z) and P(2h - y, 1/z),
Cayley transform, root count), while the eigenvalues at the half-lattice phase lie on both sides of h.
"""
from jets import *
from sympy import resultant, I, Symbol, simplify
y=Symbol('y')
def stability(n,W):
    B=word(n,W)
    # a purely imaginary eigenvalue forces P(y,z) and P(-y,1/z) to share a root
    P=cancel(at(B,z).charpoly(y).as_expr()).as_numer_denom()[0]
    Qr=cancel(P.subs({y:-y,z:1/z})).as_numer_denom()[0]
    R=Poly(resultant(P,Qr,y),z)
    assert R
    R=R.exquo(Poly(z**min(i for (i,),a in R.terms()),z))
    T=Poly(sum(a*(1+I*x)**i*(1-I*x)**(R.degree()-i) for (i,),a in R.terms()),x,extension=I)
    G=T.monic()
    assert all(b.is_real for b in G.all_coeffs())
    G=Poly(G.as_expr(),x,domain='QQ')
    assert G.count_roots()==1 and G.eval(0)==0
    # Hurwitz test at z=-1 on det(yI+L)
    a=(-at(B,Q(-1))).charpoly().all_coeffs()
    assert all(Matrix(k,k,lambda i,j:a[2*j-i+1] if 0<=2*j-i+1<len(a) else 0).det()>0 for k in range(1,len(a)))
    print(n,W,'stable',R.degree(),flush=True)
for n in range(1,4):
    assert [(-1)**n*legendre(n,2*Q(i,n)-1) for i in range(n+1)]==[[1,-1],[1,-H,1],[1,-Q(11,27),Q(11,27),-1]][n-1]
for W in ([0,1,0],[0,0,1]):
    assert at(word(1,W),Q(1))+w*at(blocks(1,0),Q(1))==diag(0,6*w-216)
for W in ([1,1,0],[0,1,1]):
    B=at(word(1,W),z)+w*at(blocks(1,0),z)
    assert cancel(B.trace()-2/z*(2*z**3+48*z**2+60*z-2+w*(2*z+1)))==0
    assert cancel(B.det()-6*(z-1)/z*(36*(z-1)**2+4*w*(z*z+7*z+1)+w*w))==0
for W in ([0,1,d,0,1],[1,0,d,1,0]):
    assert expand(at(word(1,W),Q(1))[1,1]-6**5*(1-2*d))==0
W=list(map(int,'110100010'))
B=at(word(1,W),Q(-1))
assert B==Matrix([[58880,29696],[-371712,-99840]]) and B.trace()**2<4*B.det()
print('nine n=2',at(word(2,W),Q(1)).charpoly().as_expr())
a,b,c,f,t,m=symbols('a b c f t m')
o=Symbol('o')
T=t+o*a*b
r,s,u,v=[i+t for i in (a,b,c,f)]
D1=s*T+T*r-s*r
D2=v*T+s*r+T*u-v*r-s*u
assert cancel(D1/2+D2/(4*m+2)-(m+1)*t*t/(2*m+1)-
 (-m*a*b/(2*m+1)-(a*f+b*c)/(4*m+2)+o*a*b*(2*(m+1)*t/(2*m+1)+(a+b)/2+(f+c)/(4*m+2))))==0
for n in range(1,7):
    for W in ([1,1,Q(1,4)],[Q(9,10),Q(9,10),Q(3,10)],[Q(3,4),Q(3,4),0]):
        stability(n,W)
# Cyclic classes of balanced words and exact sign tests on exceptional orbits
for N in (1,3,5,7,9):
    orbits=set()
    for W in product((0,1),repeat=N):
        if sum(W)!=N//2:continue
        rots=[W[i:]+W[:i] for i in range(N)]
        if not any(all(v[i]!=v[-1-i] for i in range(N//2)) for v in rots):
            orbits.add(min(rots))
    assert len(orbits)==(3 if N==9 else 0)
for n in (1,2):
    count=0
    for W in sorted(orbits):
        B=word(n,W)
        for q in (Q(-1),Q(1)):
            C=at(B,q)
            if q==1:C=C[1:,1:]
            p=(-C).charpoly().all_coeffs()
            if min(p)<0:
                print(n,W,'unstable at z=',q,p)
                break
        else:
            stability(n,W)
            count+=9
    print('stable exceptions',count)
# Ghost derivative coupling outside the kernel
print('n=2 ghost derivative/i',(-z**0*at(blocks(2,H),z).diff(z).subs(z,-1))[:,2])
# One-factor characteristic residual at the proposed root, d fully symbolic.
for n in range(1,8):
    p=2*n+1
    c=(1-2*d)**((-1)**n)
    a=(-1)**(n+1)*constant(n)*c
    b=(-1)**(n+1)*constant(n)*(n+1)*(c*c/p-Q(1,p+2))
    C=Poly(cancel(z*at(blocks(n,d),z).charpoly(y).as_expr()),y,z)
    for j in range(p+3):
        def term(r,k):
            return Q(r**k,F(k)) if k>=0 else 0
        assert cancel(sum(q*(term(r,j-i)+i*a*term(r,j-i-p)+i*b*term(r,j-i-p-1)) for (i,r),q in C.terms()))==0
    print('all admissible d',n)
# A genuine gap of the union of damping values, independent of branch labels.
for n,h in ((4,8000),(5,20000),(6,50000)):
    B=word(n,[1,1,0])
    P=cancel(at(B,z).charpoly(y).as_expr()).as_numer_denom()[0]
    P2=cancel(P.subs({y:2*h-y,z:1/z})).as_numer_denom()[0]
    R=Poly(resultant(P,P2,y),z)
    R=R.exquo(Poly(z**min(i for (i,),a in R.terms()),z))
    assert R.eval(-1)!=0
    T=Poly(sum(a*(1+I*x)**i*(1-I*x)**(R.degree()-i) for (i,),a in R.terms()),x,extension=I)
    G=Poly(T.monic().as_expr(),x,domain='QQ')
    q=Q((-1)**n)
    E=Poly(at(B,q).charpoly(y).as_expr(),y)
    print('gap',n,h,G.count_roots(),E.count_roots(1,h),E.count_roots(h,300000),flush=True)
    assert G.count_roots()==0 and E.count_roots(1,h)>0 and E.count_roots(h,300000)>0
    print('resultant degree',R.degree(),'endpoint intervals',E.intervals(eps=Q(1,10)))
