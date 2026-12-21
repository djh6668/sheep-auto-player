"""Short-horizon risk estimates. No screen access or archive lookup."""
import numpy as np


class Memory:
    def __init__(self):
        self.turn=0
        self.entered={}
        self.history={}

    def commit(self,k,before,cards):
        self.turn+=1
        if before[k]==2:self.entered.pop(k,None)
        elif not before[k]:self.entered[k]=self.turn
        self.history={(a.kind,a.x,a.y):self.streak(a)+1 for a in cards if a.mask}

    def streak(self,c):
        return max((v for (k,x,y),v in self.history.items()
                    if k==c.kind and abs(x-c.x)<=3 and abs(y-c.y)<=3),default=0)

    def age(self,k):
        return self.turn+1-self.entered.get(k,self.turn+1)

    def choose(self,cards,slots,route,pile):
        if not route or sum(slots)>=5:return route
        first=route[0]
        if slots[cards[first].kind]==2:return route
        if sum(slots)<5 and len(route)>1:
            # Prefer a ready group that frees an old slot. Never raise
            # the peak or displace an immediate finisher.
            for k in sorted(self.entered,key=self.age,reverse=True):
                if self.age(k)<10:break
                visible=[i for i,a in enumerate(cards) if not a.mask and a.kind==k]
                need=3-slots[k]
                if len(visible)>=need and sum(slots)+need<=6 and need<=len(route):
                    if cards[first].kind!=k:return visible[:need]
        if sum(slots)==4 and len(route)==3 and all(
                not cards[i].mask and cards[i].kind==cards[first].kind for i in route):
            # A stable one-blocker match can release an existing pair
            # before the visible group needs slot six.
            for j,a in enumerate(cards):
                if slots[a.kind]!=2 or a.mask.bit_count()!=1 or self.streak(a)<3:continue
                i=a.mask.bit_length()-1
                if not cards[i].mask:return [i,j]
        if sum(slots)==3 and len(route)==3 and all(
                not cards[i].mask and cards[i].kind==cards[first].kind for i in route):
            # Expose a known continuation before opening a blind stack.
            if pile(cards[first]):
                for i in route[1:]:
                    if any(a.mask==1<<i for a in cards):return [i]+[q for q in route if q!=i]
        if len(route)!=1 or sum(slots)>2 or not pile(cards[first]):return route
        # Prefer a visible blocker on a short path to an existing pair.
        if sum(slots)==2 and slots.count(2):
            for a in cards:
                if slots[a.kind]!=2 or a.mask.bit_count()!=1:continue
                parent=cards[a.mask.bit_length()-1]
                if parent.mask.bit_count()==1:
                    i=parent.mask.bit_length()-1
                    if not cards[i].mask:return [i]
        candidates=[i for i,c in enumerate(cards) if not c.mask and pile(c)]
        if not sum(slots) or len(candidates)<2:return route
        # Same random scenarios for every option. No assumptions about
        # an exact number of copies of a kind or a real win probability.
        rng=np.random.default_rng(self.turn)
        draws=rng.integers(len(slots),size=(256,3))
        estimates={}
        def score(i):
            k=cards[i].kind
            if k in estimates:return estimates[k]
            count=slots[k]+sum(not a.mask and a.kind==k for a in cards)
            seen=np.full(256,count)
            for a in cards:
                if a.mask and a.kind==k:
                    seen+=rng.random(256)<(.75 if self.streak(a)>=2 else .5)
            p=np.mean(seen+(draws==k).sum(axis=1)>=3)
            estimates[k]=p*(1+self.age(k))
            return estimates[k]
        return [max(candidates,key=score)]
