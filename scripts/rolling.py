from strategy import Card

def layout(C,used,depth=2):
    # Only expose diagonal fragments; aligned stacks hide the next face.
    cards=[]
    ids=[]
    split=None
    for level in range(depth+1):
        index={v:i for i,v in enumerate(ids)}
        layer=[]
        for i,(k,x,y) in enumerate(C):
            if i in used or i in index:continue
            mask=0
            for j,(_,a,b) in enumerate(C[:i]):
                if j in used or abs(a-x)>=40 or abs(b-y)>=40:continue
                if j not in index or min(abs(a-x),abs(b-y))<15:break
                mask|=1<<index[j]
            else:
                if mask.bit_count()<=2:layer.append((Card(k,x,y,mask),i))
        for c,i in sorted(layer,key=lambda pair:(pair[0].kind,pair[0].x,pair[0].y)):
            cards.append(c)
            ids.append(i)
        if level==1:split=len(cards)
    return cards,ids,split
