"""Endgame checks for 37px face templates and a 42px diagonal grid."""
import cv2
import numpy as np
from strategy import Card, add


def deeper(board,tiles,cards):
    # Keep this evidence separate from click candidates.
    out=list(cards)
    if not tiles or any(t.shape[:2]!=(37,37) for t in tiles):
        return out
    H,W=board.shape[:2]
    smooth=cv2.GaussianBlur(board,(3,3),.8).astype(float)
    templates=np.array([cv2.GaussianBlur(t,(3,3),.8) for t in tiles])*.60
    Y,X=np.indices((37,37))
    for parent in cards:
        if not parent.mask:
            continue
        for dx,dy in ((21,21),(-21,21),(21,-21),(-21,-21)):
            x,y=parent.x+dx,parent.y+dy
            if not (20<=x<W-20 and 20<=y<H-20):
                continue
            if any(abs(c.x-x)<15 and abs(c.y-y)<15 for c in out):
                continue
            m=(X>=3)&(X<34)&(Y>=3)&(Y<34)
            mask=0
            for i,c in enumerate(cards):
                if abs(x-c.x)<37 and abs(y-c.y)<37:
                    m&=(abs(x+X-18-c.x)>23)|(abs(y+Y-18-c.y)>23)
                    mask|=1<<i
            if m.sum()<280:
                continue
            ref=templates[:,m]
            scores=np.full(len(tiles),401.)
            for u in range(x-1,x+2):
                for v in range(y-1,y+2):
                    patch=smooth[v-18:v+19,u-18:u+19][m]
                    loss=np.minimum((ref-patch)**2,400).mean(axis=(1,2))
                    scores=np.minimum(scores,loss)
            order=np.argsort(scores)
            if len(order)>1 and scores[order[0]]<95 and scores[order[1]]-scores[order[0]]>95:
                out.append(Card(int(order[0]),x,y,mask))
    return out


def first_clear(cards,tray,budget=50000):
    # Every path ends at a triple or at the six-slot boundary.
    seen=set()
    def visit(used,slots):
        nonlocal budget
        if used in seen:
            return []
        seen.add(used)
        for i,c in enumerate(cards):
            if used>>i&1 or c.mask&~used: continue
            if not budget: return []
            budget-=1
            nxt=add(slots,c.kind)
            if nxt is None: continue
            if slots[c.kind]==2: return [i]
            tail=visit(used|1<<i,nxt)
            if tail: return [i]+tail
        return []
    route=visit(0,tray)
    return route,len(seen),not budget


def five_plan(cards,slots,route):
    """Exact five-slot lookahead on small boards. Never pick a shadow."""
    if len(cards)>16 or sum(slots)>4 or not any(c.mask for c in cards):
        return route
    from functools import lru_cache

    @lru_cache(None)
    def visit(used,current):
        best=(0,-sum(current),0,-sum(current),())
        for i,c in enumerate(cards):
            if used>>i&1 or c.mask&~used:continue
            nxt=add(current,c.kind)
            if nxt is None or sum(nxt)>5:continue
            n,space,trust,peak,tail=visit(used|1<<i,nxt)
            candidate=(n+int(current[c.kind]==2),space,trust-int(bool(c.mask)),
                       min(peak,-sum(current)),(i,)+tail)
            if candidate[:4]>best[:4]:best=candidate
        return best

    n,space,trust,peak,path=visit(0,slots)
    if not n:return route
    same=bool(route and route[0]==path[0])
    if route and not same:
        c=cards[route[0]]
        after=add(slots,c.kind)
        if after is None:return route
        if sum(after)<=5:
            old_n,room,confidence,high,_=visit(1<<route[0],after)
            old=(old_n+int(slots[c.kind]==2),room,confidence,min(high,-sum(slots)))
            if old>=(n,space,trust,peak):return route
    current=slots
    for j,i in enumerate(path):
        k=cards[i].kind
        if current[k]==2:
            first=path[:j+1]
            # Keep a visible clear over an uncertain forecast.
            if same and sum(slots)+len(route)<=6:return route
            if not same and route and all(not cards[q].mask for q in route) and any(
                    cards[q].mask for q in first):
                old=slots
                for q in route:
                    if old[cards[q].kind]==2:return route
                    old=add(old,cards[q].kind)
                    if old is None:break
            return list(first)
        current=add(current,k)
    return route


def needs_six(cards,slots,route):
    for i in route:
        k=cards[i].kind
        if slots[k]==2:return False
        slots=add(slots,k)
        if slots is None or sum(slots)==6:return True
    return False


def probe(cards,slots,route):
    # Only redirect an uncertain probe. Re-scan after the first face.
    if sum(slots)<=2 and needs_six(cards,slots,route) and any(cards[i].mask for i in route):
        for i,c in enumerate(cards):
            if not c.mask and not any(b.mask>>i&1 for b in cards) and sum(bool(b.mask) and b.kind==c.kind for b in cards)>=2:
                return [i]
    if len(route)!=1 or sum(slots)>2 or slots[cards[route[0]].kind]!=0:return route
    if slots.count(2):
        for a in cards:
            if a.mask.bit_count()==2:
                choices=[i for i,c in enumerate(cards) if a.mask>>i&1 and not c.mask]
                if len(choices)==2:return [choices[0]]
    for i,c in enumerate(cards):
        if c.mask or slots[c.kind]!=1:continue
        links=sum(1<<j for j,a in enumerate(cards) if a.mask==1<<i)
        if links.bit_count()>=2 or any(a.mask and not a.mask & ~links for a in cards):
            return [i]
    return route


def prefer(cards,slots,route,pile):
    if not route:return route
    k=cards[route[0]].kind
    if len(route)!=3-slots[k] or any(cards[q].kind!=k or cards[q].mask for q in route):return route
    # When a visible triple needs slot six, keep the original finish
    # available but expose a possible second group first. Only a fresh
    # frame may confirm it. No additional pickup or slot is required.
    if sum(slots)==4 and len(route)==3:
        def openings(i):
            return sum(a.mask==1<<i and a.kind!=k and slots[a.kind]==1 and
                       any(not b.mask and b.kind==a.kind for b in cards)
                       for a in cards)
        first=max(route,key=openings)
        return [first]+[i for i in route if i!=first]
    if sum(slots)+len(route)>6:return route
    for i,c in enumerate(cards):
        if c.mask or slots[c.kind]<slots[k]:continue
        if sum(a.kind==c.kind and not a.mask for a in cards)+slots[c.kind]<3:continue
        if pile(c):
            return [i]+[j for j,b in enumerate(cards) if j!=i and not b.mask and b.kind==c.kind][:2-slots[c.kind]]
    # A lone edge face may be useful later. Only break a tie on
    # an immediate clear with no identified child and no visible stack.
    if len(route)==1 and not any(a.mask>>route[0]&1 for a in cards):
        def support(i):
            c=cards[i]
            return sum(not a.mask and j!=i and abs(a.x-c.x)<=45 and abs(a.y-c.y)<=45
                       for j,a in enumerate(cards))
        if support(route[0])==0:
            other=max((i for i,c in enumerate(cards) if c.kind==k and not c.mask),key=support)
            if support(other)>=2:return [other]
    return route


def reserve(cards,slots,route):
    """Keep a visible fallback while opening a second copy, or
    uncover a shared blocker before committing to a deep forecast."""
    if not route or len(cards)>16 or not 2<=sum(slots)<=4:return route
    i=route[0]
    k=cards[i].kind
    if len(route)==1 and slots[k]==2:
        # The visible finisher can still be taken if the guess fails.
        if any(a.mask>>i&1 for a in cards):return route
        copies=[j for j,c in enumerate(cards) if c.kind==k and j!=i]
        if len(copies)!=1:return route
        j=copies[0]
        mask=cards[j].mask
        if not mask or sum(slots)+mask.bit_count()>5:return route
        blockers=[u for u in range(len(cards)) if mask>>u&1]
        if any(cards[u].mask for u in blockers):return route
        if len(blockers)==1 and (sum(slots)!=4 or not any(b.mask==1<<j for b in cards)):return route
        def available(u):
            return sum(not a.mask and a.kind==cards[u].kind for a in cards)
        if max(map(available,blockers))<2:return route
        return sorted(blockers,key=available)+[j]
    if (sum(slots)>3 or len(route)<4 or cards[route[-1]].kind!=k
            or cards[route[1]].mask!=1<<i
            or sum(not c.mask and c.kind==k for c in cards)<2):
        return route
    for j,a in enumerate(cards):
        if not a.mask:continue
        idx=[q for q in range(len(cards)) if a.mask>>q&1]
        kind=cards[idx[0]].kind
        if kind==k or any(cards[q].mask or cards[q].kind!=kind for q in idx):continue
        if len(idx)+slots[kind]!=2 or sum(slots)+len(idx)>4:continue
        if len(idx)==1 and not any(b.mask==1<<j for b in cards):continue
        return [idx[0]]
    return route


def open_stack(cards,slots,route,pile):
    if len(cards)<=16 or len(route)<4 or sum(slots)>2:return route
    current=slots
    for i in route:
        if cards[i].mask:break
        if current[cards[i].kind]==2:return route
        current=add(current,cards[i].kind)
        if current is None:return route
    else:return route
    if len(route)>=3 and len({cards[q].kind for q in route[:3]})==1:return route
    # Keep two visible copies in the proposed group together.
    if cards[route[0]].kind==cards[route[1]].kind and not cards[route[1]].mask:
        return route
    for i,c in enumerate(cards):
        if not c.mask and pile(c):
            return [i]
    return route


def review(board,tiles,cards,slots,route,notes,memory=None):
    route=reveal_first(board,tiles,cards,slots,route)
    if sum(slots)>=5:return cards,route
    def pile(c):
        return bool(tiles) and tiles[c.kind].shape[:2]==(37,37) and stacked(board,c.x,c.y)
    early=len(cards)>32 or (len(cards)>16 and route and slots[cards[route[0]].kind]==2)
    extended=cards if early else deeper(board,tiles,cards)
    result,route=assess(cards,extended,slots,route,notes,pile)
    route=open_stack(result,slots,route,pile)
    route=reserve(result,slots,route)
    if memory is not None:route=memory.choose(result,slots,route,pile)
    return result,route


def assess(cards,extended,slots,route,notes,pile):
    if len(cards)<=32 and not (route and slots[cards[route[0]].kind]==2):
        if len(extended)>len(cards) and len(route)==1 and sum(slots)<=2:
            from strategy import decide
            forecast=decide(extended,slots,True,True)
            if needs_six(extended,slots,forecast):
                safer=probe(extended,slots,forecast)
                if len(safer)==1:return extended,safer
        before=route
        _,route=refine(cards,extended,slots,route,notes)
        if not route and len(before)==1 and sum(slots)==3:
            c=cards[before[0]]
            if pile(c) and any(i!=before[0] and not a.mask and a.kind==c.kind
                               for i,a in enumerate(cards)):
                notes.discard('两层推演未发现三消，暂停试探')
                route=before
        route=probe(extended,slots,route)
    return extended,prefer(extended,slots,route,pile)


def refine(cards,extended,slots,route,notes):
    from strategy import continuation
    improved=five_plan(extended,slots,route)
    if improved!=route:return extended,improved
    if len(extended)==len(cards):
        return cards,route
    if len(route)>1:
        # Compare visible starts with two-layer continuation. No new
        # speculative pickup, and no substitutions on incomplete search.
        if any(cards[j].mask for j in route):
            return cards,route
        plan,count,cut=continuation(extended,slots,guarded=True)
        if not cut and count>=2 and plan[0]!=route[0]:
            _,baseline,uncertain=continuation(extended,slots,initial=route,guarded=True)
            if not uncertain and count>baseline:
                current=slots
                for j,i in enumerate(plan):
                    c=extended[i]
                    if c.mask:break
                    if current[c.kind]==2:
                        return extended,plan[:j+1]
                    current=add(current,c.kind)
        return cards,route
    plan,count,cut=continuation(extended,slots,limit=5)
    if not count and not cut and 3<=sum(slots)<=4:
        # Uncover blockers before spending the sixth slot.
        plan,count,cut=continuation(extended,slots,guarded=True)
    if count and not cut:
        # Recheck after every move. Stop the preview at the first triple.
        current=slots
        for j,i in enumerate(plan):
            k=extended[i].kind
            if current[k]==2:
                return extended,plan[:j+1]
            current=add(current,k)
    if sum(slots)>=3:
        first,_,cut=first_clear(extended,slots)
        if not first and not cut:
            notes.add('两层推演未发现三消，暂停试探')
            return extended,[]
    return cards,route

def stacked(board,x,y):
    """Repeated vertical rims at the observed 42px face scale."""
    if y<13 or y+13>len(board):
        return False
    for sign in (-1,1):
        cols=x+sign*np.arange(22,42)
        if min(cols)<0 or max(cols)>=board.shape[1]:continue
        strip=board[y-12:y+13,cols].mean(axis=2)
        profile=strip.mean(axis=0)
        dips=np.flatnonzero((profile[1:-1]<=profile[:-2]) &
                            (profile[1:-1]<profile[2:]) &
                            (profile[1:-1]<108))+1
        for a,b,c in zip(dips,dips[1:],dips[2:]):
            if (4<=b-a<=6 and 4<=c-b<=6 and
                max(strip[:,[a,b,c]].std(axis=0))<12 and
                min(profile[a:b].max(),profile[b:c].max())>130):
                return True
    return False


def reveal_first(board,tiles,cards,slots,route):
    # Tie break only on the last copy of a visible triple. Do not swap
    # a known blocker or invalidate any subsequent step in the route.
    if len(route)!=1:return route
    first=route[0]
    k=cards[first].kind
    if slots[k]!=2 or tiles[k].shape[:2]!=(37,37):return route
    if any(a.mask & (1<<first) for a in cards):return route
    if stacked(board,cards[first].x,cards[first].y):return route
    for i,c in enumerate(cards):
        if not c.mask and c.kind==k and stacked(board,c.x,c.y):
            return [i]
    return route
