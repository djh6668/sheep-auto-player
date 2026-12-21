from retrace import validate

def backward(C,edge=40,cap=5,budget=200000,start=0,exclude=(),guarded=False):
    # A state is a downward-closed set of already played cards. Each
    # kind's tray count is determined by the set, independent of order.
    n=len(C)
    if not 0<=start<=n:raise ValueError('prefix')
    tray=[0]*15
    for index,(k,x,y) in enumerate(C[:start]):
        if guarded and sum(tray)==6:
            a,b,c=C[index-1]
            if a!=k or (abs(x-b)<edge and abs(y-c)<edge):return [],0,0,False
        tray[k]=(tray[k]+1)%3
        if sum(tray)>cap:return [],0,0,False
    parents=[sum(1<<j for j,(_,a,b) in enumerate(C[:i]) if abs(a-x)<edge and abs(b-y)<edge) for i,(_,x,y) in enumerate(C)]
    children=[0]*n
    def bits(m):
        while m:
            i=m.bit_length()-1
            yield i
            m^=1<<i
    for i,p in enumerate(parents):
        for j in bits(p):children[j]|=1<<i
    groups=[sum(1<<i for i,c in enumerate(C) if c[0]==k) for k in range(15)]
    goal=[m.bit_count()//3*3 for m in groups]
    prefix=(1<<start)-1
    required=prefix|sum(m for k,m in enumerate(groups) if m.bit_count()==goal[k])
    for i in reversed(range(n)):
        if required>>i&1:required|=parents[i]
    rest=list(bits(((1<<n)-1)^required))
    # Immediately after the last triple, at most cap-2 slots remain.
    def ends(j,m):
        if m.bit_count()>sum(goal)+cap-2:return
        if j==len(rest):
            if all((m&g).bit_count()>=v for g,v in zip(groups,goal)):yield m
            return
        i=rest[j]
        if not children[i]&m:yield from ends(j+1,m)
        yield from ends(j+1,m|1<<i)
    seen=set()
    path=[]
    def visit(m,free,occ,finisher=None):
        if m==prefix:
            if finisher is None:return True
            return C[start-1][0]==C[finisher][0] and not (parents[finisher]>>(start-1)&1)
        # At six slots the very next forward play must already have
        # been visible before the previous pickup, of the same kind.
        key=m if finisher is None else (m,finisher)
        if key in seen or len(seen)>=budget:return False
        seen.add(key)
        for i in bits(free&~prefix):
            if finisher is not None and (
                    C[i][0]!=C[finisher][0] or parents[finisher]>>i&1):continue
            # Undo a pickup (-1) or a triple (+2).
            left=occ+(-1 if (groups[C[i][0]]&m).bit_count()%3 else 2)
            if left>cap:continue
            nxt=m^(1<<i)
            top=free^(1<<i)
            for j in bits(parents[i]):
                if not children[j]&nxt:top|=1<<j
            if visit(nxt,top,left,i if guarded and left==6 else None):
                path.append(i+1)
                return True
        return False
    forbidden=sum(1<<(i-1) for i in exclude)
    targets=sorted((m for m in ends(0,required) if not m&forbidden),
                   key=lambda m:(m.bit_count(),m))
    for m in targets:
        free=sum(1<<i for i in bits(m) if not children[i]&m)
        if visit(m,free,m.bit_count()-sum(goal)):break
    return (list(range(1,start+1))+path if path else []),len(targets),len(seen),len(seen)>=budget
