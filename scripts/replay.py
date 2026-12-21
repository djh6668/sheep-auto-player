"""Abstract dependency graph for offline planner tests."""
from strategy import Card,add,continuation

# Dependencies come from partial faces and overlapping rectangles.
# No claim about the rest of the deck or fully covered tiles.
names='叉子 树桩 刷子 羊毛 水桶 白菜 胡萝卜 青草 剪刀 闪电'.split()
def position(wool=False,bucket=False,under=None):
    slots=[1,1,1,int(wool),int(bucket)]+[0]*5
    board={}
    def put(name,kind,*above):
        mask=sum(1<<list(board).index(a) for a in above)
        board[name]=Card(kind,len(board),0,mask)
    put('右下白菜',5)
    put('下胡萝卜',6)
    put('明刷子',2)
    put('暗刷子',2,'右下白菜','下胡萝卜')
    put('中草',7)
    put('上草',7)
    put('右草',7,'明刷子')
    put('暂存叉',0)
    put('暗叉',0,'中草','下胡萝卜')
    put('闪电',9)
    put('中羊毛',3,'闪电')
    if not wool:
        put('下羊毛',3)
        put('左剪刀',8)
        put('中剪刀',8,'下羊毛')
        put('下剪刀',8,'下羊毛')
    if not bucket:
        put('左上桶',4)
    put('左上羊毛',3,*(() if bucket else ('左上桶',)))
    if under is not None:
        put('左上未知',under,'左上羊毛')
    return board,tuple(slots)


def replay(board,slots,path):
    used=0
    trace=[]
    for name in path:
        c=board[name]
        assert not c.mask & ~used and not used>>c.x&1
        slots=add(slots,c.kind)
        assert slots is not None
        used|=1<<c.x
        trace.append(sum(slots))
    return trace


def run():
    for wool,bucket,under in [(False,False,None),(True,False,None),(True,True,None),(True,True,3)]:
        board,slots=position(wool,bucket,under)
        route,n,cut=continuation(list(board.values()),slots,50000)
        path=[list(board)[i] for i in route]
        print(wool,bucket,under,n,cut,path,replay(board,slots,path))

if __name__=='__main__':
    run()
