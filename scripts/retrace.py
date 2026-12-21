from strategy import add

def validate(C,seq,edge=37):
    used=set()
    slots=(0,)*15
    rows=[]
    for j,num in enumerate(seq,1):
        k,x,y=C[num-1]
        assert num not in used
        assert all(i in used or abs(x-a)>=edge or abs(y-b)>=edge
                   for i,(_,a,b) in enumerate(C[:num-1],1)),(j,num)
        slots=add(slots,k)
        assert slots is not None
        used.add(num)
        rows.append([j,num,
                     '刷子 线团 水桶 胡萝卜 树桩 剪刀 奶瓶 叉子 青草 羊毛 篝火 麦捆 玉米 白菜 铃铛'.split()[k],x,y,sum(slots),(j-sum(slots))//3])
    return rows
