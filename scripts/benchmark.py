"""Reproducible planner-only stress test. No screenshots or desktop access."""
from random import Random
from strategy import Card, add, decide


def run(seed,solver=decide,long_game=True, *, depth=3, noise=0, stats=None):
    rng=Random(seed)
    errors=Random(seed+12345)
    deck=list(range(6))*depth
    rng.shuffle(deck)
    stacks=[deck[i:i+depth] for i in range(0,len(deck),depth)]
    tray=(0,)*6
    for _ in range(len(deck)):
        cards=[Card(stack[-1],x,0) for x,stack in enumerate(stacks) if stack]
        for i,c in enumerate(cards.copy()):
            stack=stacks[c.x]
            if len(stack)>1 and (c.x+len(stack)+seed)%3:
                kind=stack[-2]
                if noise and errors.random()<noise:
                    kind=(kind+errors.randrange(1,6))%6
                cards.append(Card(kind,c.x,1,1<<i))
        route=solver(cards,tray,True,True) if long_game else solver(cards,tray,True)
        if not route:
            return False
        c=cards[route[0]]
        assert not c.mask and stacks[c.x].pop()==c.kind
        tray=add(tray,c.kind)
        assert tray is not None
        if stats is not None:
            stats.add(sum(tray))
    return not any(tray)


if __name__=='__main__':
    for mode in (False,True):
        print('R' if mode else 'E',sum(run(i,long_game=mode) for i in range(1000,1500)),'/500')
