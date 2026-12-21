from retrace import validate

def metrics(C,q):
    held=[[] for _ in range(15)]
    spans=[];occ=[]
    for j,i in enumerate(q,1):
        k=C[i-1][0]
        if len(held[k])==2:
            spans.extend((j-a,a,k,j) for a in held[k])
            held[k]=[]
        else:held[k].append(j)
        occ.append(sum(map(len,held)))
    spans.extend((len(q)+1-a,a,k,None) for k,h in enumerate(held) for a in h)
    return (len(q)-occ[-1])//3,max(occ),occ.count(6),sum(occ),sorted(spans,reverse=True)

def compact(C,q,cap):
    # Keep the same consumed set. Reinsert one card anywhere between its
    # last parent and first child, accepting only strict improvements.
    def cost(order):
        groups=[[] for _ in range(15)]
        total=occ=0
        for j,num in enumerate(order):
            a=groups[C[num-1][0]]
            if len(a)==2:
                total+=(j-a[0])**2+(j-a[1])**2
                a.clear()
                occ-=2
            else:
                a.append(j)
                occ+=1
                if occ>cap:return float('inf')
            total+=occ
        return total+sum((len(order)-v)**2 for a in groups for v in a)
    score=cost(q)
    for _ in range(8):
        changed=False
        for num in q.copy():
            k,x,y=C[num-1]
            rest=q.copy()
            rest.remove(num)
            lo=0;hi=len(rest)
            for j,i in enumerate(rest):
                _,a,b=C[i-1]
                if abs(a-x)<40 and abs(b-y)<40:
                    if i<num:lo=j+1
                    else:
                        hi=j;break
            for pos in range(lo,hi+1):
                new=rest[:pos]+[num]+rest[pos:]
                price=cost(new)
                if price<score:
                    q,score,changed=new,price,True
        if not changed:break
    return q
