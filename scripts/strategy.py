"""Visible moves and hypothetical one-layer reveals. No desktop access."""
from typing import NamedTuple
from itertools import combinations
import cv2
import numpy as np


class Card(NamedTuple):
    kind: int
    x: int
    y: int
    mask: int = 0  # bit i means visible card i must be removed first


def add(tray,k):
    out=list(tray)
    out[k]=(out[k]+1)%3
    return tuple(out) if sum(out)<7 else None


def occupied(empty,now):
    # Seven equally sized, left-packed slots. Ambiguous changes stop play.
    count=0
    for i,cell in enumerate(np.array_split(cv2.absdiff(empty,now),7,axis=1)):
        h,w=cell.shape[:2]
        diff=cell[h//6:h-h//6,w//6:w-w//6]
        ratio=np.mean(diff.max(axis=2)>30)
        if ratio>.18:
            if count!=i:
                return -1
            count+=1
        elif ratio>.05:
            return -1
    return count


def grid_guesses(board,tiles,cards):
    """Recognize exposed faces on the 42px grid. Match only visible pixels."""
    if not tiles or any(t.shape[:2]!=(37,37) for t in tiles):
        return []
    H,W=board.shape[:2]
    image=cv2.GaussianBlur(board,(3,3),.8).astype(np.float32)
    refs=np.array([cv2.GaussianBlur(t,(3,3),.8) for t in tiles],dtype=np.float32)*.60
    Y,X=np.indices((37,37))
    inside=(X>=3)&(X<34)&(Y>=3)&(Y<34)
    guesses=[]
    seen=set()
    for c in cards:
        for dx,dy in ((21,21),(-21,21),(21,-21),(-21,-21),(0,21),(0,-21),(21,0),(-21,0)):
            x,y=c.x+dx,c.y+dy
            if not (20<=x<W-20 and 20<=y<H-20) or (x,y) in seen:continue
            seen.add((x,y))
            if any(abs(a.x-x)<15 and abs(a.y-y)<15 for a in cards):continue
            mask=0
            m=inside.copy()
            for j,a in enumerate(cards):
                if abs(x-a.x)<37 and abs(y-a.y)<37:
                    mask|=1<<j
                    m&=(abs(x+X-18-a.x)>23)|(abs(y+Y-18-a.y)>23)
            if not mask or m.sum()<280:continue
            ys,xs=np.nonzero(m)
            vals=image[y+ys-18,x+xs-18]
            if not 55<vals.mean()<150 or vals.std()<14:continue
            # Rank using a regular subset before testing the full exposure.
            ix=np.arange(0,len(xs),5)
            ref=refs[:,ys[ix],xs[ix]]
            shifts=np.array([(v,u) for v in (-1,0,1) for u in (-1,0,1)])
            sample=image[y+ys[ix]-18+shifts[:,0,None],x+xs[ix]-18+shifts[:,1,None]]
            loss=np.minimum((ref[:,None]-sample)**2,400).mean(axis=(2,3))
            cost=loss.min(axis=1)
            rank=cost.argsort()
            k=int(rank[0])
            if cost[k]>110 or len(rank)<2 or cost[rank[1]]-cost[k]<70:continue
            v,u=map(int,shifts[loss[k].argmin()])
            full=image[y+ys-18+v,x+xs-18+u]
            cost=np.minimum((refs[:,ys,xs]-full)**2,400).mean(axis=(1,2))
            if cost[k]<95 and np.min(np.delete(cost,k))-cost[k]>95:
                guesses.append((float(cost[k]),Card(k,x+u,y+v,mask)))
    out=[]
    for _,c in sorted(guesses):
        if any(abs(c.x-a.x)<17 and abs(c.y-a.y)<17 for a in out):continue
        out.append(c)
    return out

def infer(board,tiles,groups):
    visible=[Card(k,x,y) for k,g in enumerate(groups) for x,y in g]
    if not visible:
        return []
    if all(t.shape[:2]==(37,37) for t in tiles) and board.shape[:2]==(407,350):
        return visible+grid_guesses(board,tiles,visible)
    gray=cv2.cvtColor(board,cv2.COLOR_BGR2GRAY)
    soft=cv2.GaussianBlur(gray,(3,3),.85)
    colour=cv2.GaussianBlur(board,(3,3),.85)
    guesses=[]
    for k,t in enumerate(tiles):
        h,w=t.shape[:2]
        icon=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY)
        # Correlate textured half faces, allowing uniform shading.
        regions=[(0,0,w//2,h),(w//2,0,w,h),(0,0,w,h//2),(0,h//2,w,h)]
        # Two neighbours may leave a textured corner but no clean half.
        if min(h,w)>=36:
            regions.extend((x,y,x+w//2,y+h//2) for x in (0,w-w//2) for y in (0,h-h//2))
        for u,v,r,s in regions:
            m=max(1,min(w,h)//14)
            u,v=u+m,v+m
            patch=icon[v:s-m,u:r-m]
            if patch.std()<18:
                continue
            scores=cv2.matchTemplate(gray,patch,cv2.TM_CCOEFF_NORMED)
            if min(h,w)>=36:
                smooth=cv2.matchTemplate(soft,cv2.GaussianBlur(icon,(3,3),.85)[v:s-m,u:r-m],cv2.TM_CCOEFF_NORMED)
                scores=np.maximum(scores,smooth)
                if patch.shape[0]<h*.6 and patch.shape[1]<w*.6:
                    scores=np.maximum(scores,cv2.matchTemplate(colour,cv2.GaussianBlur(t,(3,3),.85)[v:s-m,u:r-m],cv2.TM_CCOEFF_NORMED))
            for _ in range(16):
                _,score,_,(px,py)=cv2.minMaxLoc(scores)
                if score<.94:
                    break
                scores[max(0,py-3):py+4,max(0,px-3):px+4]=-1
                x,y=px-u,py-v
                if x<0 or y<0 or x+w>gray.shape[1] or y+h>gray.shape[0]:
                    continue
                cx,cy=x+w//2,y+h//2
                mask=0
                exposed=np.ones((h,w),bool)
                for i,a in enumerate(visible):
                    H,W=tiles[a.kind].shape[:2]
                    dx,dy=a.x-W//2-x,a.y-H//2-y
                    l,b=max(0,dx),max(0,dy)
                    R,B=min(w,dx+W),min(h,dy+H)
                    if R-l>2 and B-b>2:
                        pad=max(2,round(min(H,W)*.065))
                        exposed[max(0,b-pad):B+pad,max(0,l-pad):R+pad]=False
                        mask|=1<<i
                exposed[:m,:]=exposed[-m:,:]=False
                exposed[:,:m]=exposed[:,-m:]=False
                if not mask or not .24<=exposed.mean()<=.85:
                    continue
                ref=t[exposed].astype(float)
                actual=board[y:y+h,x:x+w][exposed].astype(float)
                gain=(actual*ref).sum()/max(1,(ref*ref).sum())
                if .45<gain<1.09 and np.mean((actual-gain*ref)**2)<150:
                    guesses.append((score,Card(k,cx,cy,mask)))
                elif .48<gain<.69 and min(h,w)>=36 and score>=.95:
                    # At a half-tile offset, the adjacent rim can cover
                    # several extra pixels. Validate only the clear interior.
                    inner=cv2.erode(exposed.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
                    if inner.sum()<.16*h*w:
                        continue
                    target=cv2.GaussianBlur(t,(3,3),.85)[inner].astype(float)
                    sample=cv2.GaussianBlur(board[y:y+h,x:x+w],(3,3),.85)[inner].astype(float)
                    gain2=np.median(sample/np.maximum(1,target))
                    residual=np.mean(np.minimum((sample-gain2*target)**2,400))
                    if .51<gain2<.68 and target.std()>30 and residual<(100 if score>.99 else 85):
                        guesses.append((score,Card(k,cx,cy,mask)))
    hidden=[]
    for _,c in sorted(guesses,reverse=True):
        h,w=tiles[c.kind].shape[:2]
        near=lambda a: abs(c.x-a.x)<w*.55 and abs(c.y-a.y)<h*.55
        if any(near(a) for a in hidden) or any(near(a) and a.kind!=c.kind for _,a in guesses):
            continue
        hidden.append(c)
    return visible+hidden


def plan(cards,tray,explore=True,depth=7,width=64,reserve_limit=4):
    """Beam search over removal masks. End a proposal only on a triple."""
    # Prefer the copy covering another useful card, even when there
    # are enough visible copies to clear without any guesswork.
    unlock=[sum((1+tray[a.kind])/a.mask.bit_count() for a in cards
                if a.mask & (1<<i)) for i in range(len(cards))]
    frontier={(0,tray):(0,[])}
    best=-float('inf')
    answer=[]
    for step in range(depth):
        nxt={}
        for (used,slots),(score,path) in frontier.items():
            for i,c in enumerate(cards):
                if used>>i&1 or c.mask & ~used or (c.mask and not explore):
                    continue
                new=add(slots,c.kind)
                if new is None:
                    continue
                cleared=slots[c.kind]==2
                if explore and not cleared and sum(new)>reserve_limit:
                    continue
                value=(score+100*cleared-12*bool(c.mask)-sum(new)**2
                       +2*new.count(2)-2+min(3,unlock[i])*2/(step+1))
                key=(used|1<<i,new)
                if key in nxt and nxt[key][0]>=value:
                    continue
                route=path+[i]
                nxt[key]=(value,route)
                if cleared and value>best:
                    best,answer=value,route
        if not nxt:
            break
        frontier=dict(sorted(nxt.items(),key=lambda item:item[1][0],reverse=True)[:width])
    return answer


def rescue(cards,tray,limit,notes,budget=4096):
    """Check one-layer dependencies for each possible first triple."""
    groups=[[] for _ in tray]
    for i,c in enumerate(cards):
        groups[c.kind].append(i)
    seen=set()
    for k in sorted(range(len(tray)),key=tray.__getitem__,reverse=True):
        for target in combinations(groups[k],3-tray[k]):
            if budget<=0:
                notes.add('预算耗尽')
                return []
            budget-=1
            mask=0
            for i in target:
                mask|=(1<<i)|cards[i].mask
            if mask in seen or mask.bit_length()>len(cards):
                continue
            seen.add(mask)
            if mask.bit_count()>limit-sum(tray)+1:
                notes.add('占槽限制')
                continue
            path=[i for i in range(len(cards)) if mask>>i&1]
            path.sort(key=lambda i:bool(cards[i].mask))
            used=0
            slots=tray
            for j,i in enumerate(path):
                c=cards[i]
                if c.mask & ~used:
                    break
                if slots[c.kind]==2:
                    return path[:j+1]
                slots=add(slots,c.kind)
                used|=1<<i
    return []


def continuation(cards,tray,budget=3000,limit=6,initial=(),guarded=False):
    """Bounded search over groups and all their known blockers. Offline
    analysis may use six slots. No clicks or access to the unseen deck.
    """
    groups=[[] for _ in tray]
    for i,c in enumerate(cards):
        groups[c.kind].append(i)
    memo={}
    left=budget

    def visit(used,slots):
        nonlocal left
        if used in memo:
            return memo[used]
        best=(0,-sum(slots),0,0,())
        seen=set()
        for k in sorted(range(len(slots)),key=slots.__getitem__,reverse=True):
            available=[i for i in groups[k] if not used>>i&1]
            for target in combinations(available,3-slots[k]):
                if left<=0:
                    return best
                left-=1
                required=sum(1<<i for i in target)
                pending=required
                while pending:
                    bit=pending & -pending
                    pending^=bit
                    if bit.bit_length()>len(cards):
                        break
                    extra=cards[bit.bit_length()-1].mask & ~(required|used)
                    pending|=extra
                    required|=extra
                if required in seen or required.bit_length()>len(cards):
                    continue
                seen.add(required)
                if required.bit_count()+sum(slots)>limit+1:
                    continue
                path=[]
                peak=sum(slots)
                current=slots
                removed=used
                while required:
                    options=[i for i,c in enumerate(cards)
                             if required>>i&1 and not c.mask & ~removed]
                    if not options:
                        break
                    i=max(options,key=lambda j:(current[cards[j].kind]==2,
                                                 j not in target,not cards[j].mask))
                    c=cards[i]
                    new=add(current,c.kind)
                    if new is None or sum(new)>limit:
                        break
                    if guarded and sum(new)==6 and not any(
                            j!=i and required>>j&1 and cards[j].kind==c.kind and
                            current[c.kind]==1 and not cards[j].mask & ~removed
                            for j in options):
                        break
                    peak=max(peak,sum(new))
                    removed|=1<<i
                    required^=1<<i
                    path.append(i)
                    if current[c.kind]==2:
                        n,space,risk,high,tail=visit(removed,new)
                        candidate=(n+1,space,risk-int(peak==6),
                                   high-sum(bool(cards[j].mask) for j in path),tuple(path)+tail)
                        if candidate[:4]>best[:4]:
                            best=candidate
                        break
                    current=new
        memo[used]=best
        return best

    used=0
    cleared=0
    for i in initial:
        c=cards[i]
        if used>>i&1 or c.mask & ~used:
            raise ValueError('invalid initial route')
        used|=1<<i
        cleared+=tray[c.kind]==2
        tray=add(tray,c.kind)
        if tray is None:
            raise ValueError('overflow')
    result=visit(used,tray)
    return list(initial)+list(result[-1]),cleared+result[0],left==0


def reveal_route(cards,tray,held=()):
    """Look one move beyond the five-slot prediction horizon.
    Open a blocker first; only a later scan may authorize slot six.
    """
    if not 3<=sum(tray)<=4:return []
    targets=[[] for _ in tray]
    for i,c in enumerate(cards):targets[c.kind].append(i)
    options=[]
    for i,c in enumerate(cards):
        if c.mask or i in held:continue
        for j,pred in enumerate(cards):
            if pred.mask!=1<<i:continue
            k=pred.kind
            others=[a for a in targets[k] if not cards[a].mask and a!=i and a not in held]
            need=2-tray[k]-int(c.kind==k)
            if need<0 or need>len(others) or sum(tray)+1+need!=6:continue
            options.append((tray[c.kind],tray[k],len(others),-i,[i,j]+others[:need]))
    return max(options)[-1] if options else []

def decide(cards,tray,explore,long_game=False,notes=None,held=()):
    if notes is None:
        notes=set()
    counts=list(tray)
    for c in cards:
        if not c.mask:
            counts[c.kind]+=1
    route=plan(cards,tray,False) if max(counts,default=0)>=3 else []
    if route and long_game:
        # Do not start a partial group to improve a later beam score.
        for i in route:
            k=cards[i].kind
            picks=[j for j in route if cards[j].kind==k]
            if len(picks)+tray[k]>=3 and sum(tray)+2-tray[k]<=6:
                route=picks[:3-tray[k]]
                break
    if not route and max(counts,default=0)>=3:
        # A complete visible set always fits when its missing copies
        # can be taken before the seventh slot. No beam pruning here.
        for k in sorted(range(len(tray)),key=tray.__getitem__,reverse=True):
            need=3-tray[k]
            if counts[k]>=3 and sum(tray)+need-1<=6:
                route=[i for i,c in enumerate(cards) if not c.mask and c.kind==k][:need]
                break
    if not route and explore and sum(tray)<(5 if long_game else 4) and any(c.mask for c in cards):
        route=plan(cards,tray,True,depth=9,width=128,reserve_limit=5 if long_game else 4)
        if long_game and not route:
            route=rescue(cards,tray,5,notes)
    # Compare the greedy first group with the best known continuation.
    # The route is advisory: only a visible first step can be executed.
    if explore and long_game and sum(tray)<5 and len(cards)<=32 and any(
            c.mask.bit_count()>1 for c in cards):
        chain,n,cut=continuation(cards,tray,guarded=True)
        if cut and not route:
            notes.add('预算耗尽')
        if n>=2 and not cut and (not route or chain[0]!=route[0]):
            old=0
            uncertain=False
            if route:
                _,old,uncertain=continuation(cards,tray,initial=route,guarded=True)
            if not uncertain and n>old:
                current=tray
                used=0
                for j,i in enumerate(chain):
                    c=cards[i]
                    if current[c.kind]==2:
                        route=chain[:j+1]
                        break
                    current=add(current,c.kind)
                    # A sixth slot is only planned if the final match
                    # will already be uncovered before that step.
                    if sum(current)==6 and cards[chain[j+1]].mask & ~used:
                        break
                    used|=1<<i
    if explore and long_game and not route and any(c.mask for c in cards):
        route=reveal_route(cards,tray,held)
    # Optional probe when all routes run out. Only spend a fifth
    # slot on an existing pair opportunity. Never click a guess.
    if not route and explore and long_game and sum(tray)<5:
        options=[]
        for i,c in enumerate(cards):
            if c.mask or i in held:
                continue
            # When no triple is planned, seek new information before
            # spending slots uncovering a card already in the forecast.
            predicted=any(a.mask==1<<i for a in cards)
            if sum(tray)<4 or tray[c.kind]==1:
                options.append(((not predicted,counts[c.kind],tray[c.kind],-i),i))
        if options:
            route=[max(options)[1]]
    if route and route[0] in held and counts[cards[route[0]].kind]<3:
        route=[]
        notes.add('暂存牌尚未凑齐')
    if route and cards[route[0]].mask:
        raise ValueError('隐藏牌不能作为首步')
    if not route:
        if not any(not c.mask for c in cards):
            notes.add('没有可识别的明牌')
        elif explore and sum(tray)>=(5 if long_game else 4):
            notes.add('占槽限制')
        elif not notes:
            notes.add('当前模式未找到消除路线')
    return route
