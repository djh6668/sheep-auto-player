"""Guarded receding-horizon play. All coordinates are physical pixels."""
import os
import time
import cv2
import numpy as np
from PIL import ImageGrab
from strategy import add, infer, occupied, decide, Card


def find(board, tile):
    h,w = tile.shape[:2]
    # Match the core, then check colours including the partially shadowed rim.
    m=max(1,min(h,w)//12)
    gray=cv2.cvtColor(board,cv2.COLOR_BGR2GRAY)
    icon=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    scores=cv2.matchTemplate(gray[m:-m,m:-m],icon[m:-m,m:-m],cv2.TM_CCOEFF_NORMED)
    points=[]
    for _ in range(60):
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        if score<.80:
            break
        patch=board[y:y+h,x:x+w]
        # Match sharp icons rendered between physical pixels. Keep a
        # colour check on the face and reject dark or covered borders.
        delta=cv2.absdiff(patch,tile)
        core=np.s_[m:-m,m:-m]
        if score>=.94 and np.mean(delta[core].astype(float)**2)<210 and np.mean(delta.max(2)>38)<.105:
            points.append((x+w//2,y+h//2))
        elif delta.mean()<30 and min(h,w)>=32:
            core=np.s_[max(m,5):-max(m,5),max(m,5):-max(m,5)]
            for dx,dy in ((i,j) for i in (-.25,0,.25) for j in (-.25,0,.25)):
                def shift(im,k):
                    mat=np.float32([[1,0,k*dx],[0,1,k*dy]])
                    return cv2.warpAffine(im,mat,(w,h),borderMode=cv2.BORDER_REPLICATE)
                a,b=shift(patch,1),shift(tile,-1)
                diff=cv2.absdiff(a,b)
                if (np.mean(diff[core].astype(float)**2)<210 and
                    np.mean(diff[2:-2,2:-2].max(2)>38)<.105 and
                    cv2.matchTemplate(a[core],b[core],cv2.TM_CCOEFF_NORMED)[0,0]>=.94):
                    points.append((x+w//2,y+h//2))
                    break
        scores[max(0,y-h//2):y+h//2,max(0,x-w//2):x+w//2]=-1
    return sorted(points,key=lambda p:(p[1],p[0]))



def remember(samples,board,original,k,x,y):
    # Never learn from a prediction or propagate matches across variants.
    if original[k].shape[:2]!=(37,37) or (x,y) not in find(board,original[k]):return
    sample=board[y-18:y+19,x-18:x+19]
    if sample.shape!=original[k].shape:return
    group=samples.setdefault(k,[])
    if not any(np.array_equal(a,sample) for a in group):
        group.append(sample.copy())
        del group[:-2]


def read_cards(image,tiles,slots,explore,split=None,samples=None):
    # The three returned tiles are larger and cover no other cards.
    field=image[:split]
    groups=[find(field,t) for t in tiles]
    if samples and split is None:
        for k,examples in samples.items():
            for example in examples:
                matches=find(field,example)
                if len(matches)<=len(groups[k]):continue
                if not all(any(abs(x-u)<=2 and abs(y-v)<=2 for u,v in matches)
                           for x,y in groups[k]):continue
                # The selected template must also pass the fresh-frame guard.
                tiles[k]=example
                groups[k]=matches
    cards=infer(field,tiles,groups) if explore else [
        Card(k,x,y) for k,g in enumerate(groups) for x,y in g]
    if split is not None:
        for k,t in enumerate(tiles):
            w,h=round(t.shape[1]*40/37),round(t.shape[0]*40/37)
            held=find(image[split:],cv2.resize(t,(w,h)))
            # Count future triples here. decide() guards the actual pickup.
            if slots[k]+sum(c.kind==k for c in cards)+len(held)>=3:
                cards.extend(Card(k,x,y+split) for x,y in held)
    return cards


def matches_face(image,tile,x,y,split):
    if split is None or y<split:
        return (x,y) in find(image[:split],tile)
    w,h=round(tile.shape[1]*40/37),round(tile.shape[0]*40/37)
    return (x,y-split) in find(image[split:],cv2.resize(tile,(w,h)))


def sixth_ready(cards,route,slots,image,tiles,split):
    first=cards[route[0]]
    if sum(slots)==6:
        return slots[first.kind]==2
    if sum(slots)!=5 or slots[first.kind]==2:
        return True
    if len(route)<2 or slots[first.kind]!=1:
        return False
    last=cards[route[1]]
    return (not last.mask and last.kind==first.kind and
            (first.x,first.y)!=(last.x,last.y) and
            matches_face(image,tiles[last.kind],last.x,last.y,split))


def same_position(board,tray,ref):
    return (board.shape==ref['board'].shape and np.array_equal(tray,ref['previous'])
            and np.count_nonzero(cv2.absdiff(board,ref['board']).max(2)>24)<200)


def changed(a,b):
    return np.mean(np.max(cv2.absdiff(a,b),axis=2)>24)>.02


def crop(img,rect):
    x,y,w,h=map(int,rect)
    return img[y:y+h,x:x+w]


def check(ok,message):
    if not ok:
        raise RuntimeError(message)


def main():
    check(os.name=='nt','需要 Windows 10/11')
    import ctypes as c
    from ctypes import wintypes as wt
    u=c.windll.user32
    u.SetProcessDPIAware()
    u.GetForegroundWindow.restype=wt.HWND
    u.GetWindowRect.argtypes=[wt.HWND,c.POINTER(wt.RECT)]
    u.GetWindowTextW.argtypes=[wt.HWND,wt.LPWSTR,c.c_int]
    u.WindowFromPoint.argtypes=[wt.POINT]
    u.WindowFromPoint.restype=wt.HWND
    u.GetAncestor.argtypes=[wt.HWND,wt.UINT]
    u.GetAncestor.restype=wt.HWND
    print('请在 60 秒内切到独立的羊了个羊窗口，请从空底槽开始。F8 取消。',flush=True)
    end=time.monotonic()+60
    u.GetAsyncKeyState(0x77)
    while True:
        check(not u.GetAsyncKeyState(0x77),'F8 停止')
        hwnd=u.GetForegroundWindow()
        title=c.create_unicode_buffer(512)
        if hwnd and u.GetWindowTextW(hwnd,title,512) and '羊了个羊' in title.value:
            break
        check(time.monotonic()<end,'未检测到前台游戏，请检查独立窗口和标题')
        time.sleep(.15)

    def identity():
        r=wt.RECT()
        title=c.create_unicode_buffer(512)
        check(hwnd and u.GetForegroundWindow()==hwnd and
              u.GetWindowRect(hwnd,c.byref(r)),'窗口失焦')
        u.GetWindowTextW(hwnd,title,512)
        return title.value,(r.left,r.top,r.right,r.bottom)

    name,rect=identity()
    check('羊了个羊' in name,'窗口标题未包含“羊了个羊”，请使用独立游戏窗口')
    left,top,right,bottom=rect
    check(0<=left<right<=u.GetSystemMetrics(0) and
          0<=top<bottom<=u.GetSystemMetrics(1),'请将窗口完整放入主屏幕')

    def grab():
        check(identity()==(name,rect),'窗口已改变')
        return cv2.cvtColor(np.array(ImageGrab.grab(bbox=rect)),cv2.COLOR_RGB2BGR)

    print('已连接窗口',right-left,bottom-top,'DPI',u.GetDpiForWindow(wt.HWND(hwnd)))
    first=grab()
    def select(title,img):
        print(title,'拖框后回车，Esc 取消',flush=True)
        box=tuple(map(int,cv2.selectROI(title,img.copy(),True,False)))
        cv2.destroyAllWindows()
        check(min(box[2:])>=12,'已取消或选区太小')
        return box

    split=None
    area=select('1 Board only',first)
    slot=select('2 Empty tray only',first)
    check(area[1]+area[3]<=slot[1],'牌区必须完全位于底槽上方')
    board=crop(first,area).copy()
    empty=crop(first,slot).copy()
    print('每种图案框一张完整明牌，按空格确认每张，最后按 Esc。',flush=True)
    boxes=cv2.selectROIs('3 Tiles',board.copy(),True,False)
    cv2.destroyAllWindows()
    tiles=[]
    for box in boxes:
        x,y,w,h=map(int,box)
        t=crop(board,box).copy()
        check(min(w,h)>=18 and .7<w/h<1.4 and
              max(w,h)<min(board.shape[:2])*.4 and
              t.std(axis=(0,1)).max()>25,'请紧贴完整单张明牌框选')
        tiles.append(t)
    check(tiles,'未选择模板')
    check(slot[2]>=7*12 and 4<slot[2]/slot[3]<11,'请紧贴七格底槽框选')
    if split is None:
        slots=(0,)*len(tiles)

    def choose(cards,explore,long_game,notes=None):
        held={i for i,c in enumerate(cards) if split is not None and c.y>=split}
        return decide(cards,slots,explore,long_game,notes,held)

    notes=set()
    original=tiles.copy()
    samples={}
    from horizon import Memory
    memory=Memory()
    def scan(image,explore,long_game=False):
        tiles[:]=original
        cards=read_cards(image,tiles,slots,explore,split,samples if long_game else None)
        visible=[a for a in cards if not a.mask]
        for i,a in enumerate(visible):
            h,w=tiles[a.kind].shape[:2]
            check(not any(abs(a.x-b.x)<w*.7 and abs(a.y-b.y)<h*.7
                          for b in visible[:i]),'明牌模板匹配冲突，请重新框选')
        notes.clear()
        route=choose(cards,explore,long_game,notes)
        if long_game and split is None:
            from endgame import review
            return review(image,tiles,cards,slots,route,notes,memory)
        return cards,route

    cards,route=scan(board,True)
    preview=board.copy()
    for i,a in enumerate(cards):
        color=(255,120,0) if a.mask else (0,175,255)
        if route and i==route[0]:
            color=(0,255,0)
        cv2.circle(preview,(a.x,a.y),8,color,2)
        label=('?' if a.mask else '')+str(a.kind+1)
        cv2.putText(preview,label,(a.x+6,a.y),0,.5,color,2)
    def describe(cards,route):
        return ' → '.join(('?' if cards[i].mask else '')+str(cards[i].kind+1)
                          for i in route) or '暂无路线'
    print('探索预案',describe(cards,route))
    if not route:
        print('长局试探',describe(*scan(board,True,True)))
    if split is not None and not choose(cards,True,True):
        print('移出后没有安全路线，保持原局面，不执行点击。')
        return
    print('绿圈为首步，蓝色问号为推测。A 仅明牌，E 允许探索，R 长局最多360步且允许无消除预案试探，其他键退出。',flush=True)
    cv2.imshow('4 Preview - A safe / E explore / R long',preview)
    key=cv2.waitKey(0)
    cv2.destroyAllWindows()
    if key not in (65,97,69,101,82,114):
        return
    long_game=key in (82,114)
    explore=long_game or key in (69,101)
    limit=360 if long_game else 30
    notes.clear()
    _,proposal=scan(board,explore,long_game)
    check(proposal,'、'.join(sorted(notes)))
    print(f'5 秒内切回游戏。按 F8 停止，最多 {limit} 次点击。',flush=True)
    u.GetAsyncKeyState(0x77)
    def wait(seconds):
        end=time.monotonic()+seconds
        while True:
            check(not u.GetAsyncKeyState(0x77),'F8 停止')
            if time.monotonic()>=end:
                return
            time.sleep(.03)
    wait(5)
    previous=crop(first,slot).copy()
    for step in range(limit):
        frame=grab()
        live=crop(frame,area)
        tray=crop(frame,slot)
        check(not changed(previous,tray),'底槽不稳定')
        check(occupied(empty,tray)==sum(slots),'底槽数量异常')
        if step==0:
            check(not changed(board,live),'棋盘与预览不一致')
        cards,route=scan(live,explore,long_game)
        check(route,'、'.join(sorted(notes)))
        move=cards[route[0]]
        check(not move.mask,'首步不是明牌')
        x,y=move.x,move.y
        tile=tiles[move.kind]
        expected=add(slots,move.kind)
        check(expected is not None,'底槽空间不足')
        print('计划',describe(cards,route),'预计占槽',sum(expected),flush=True)
        X,Y=left+area[0]+x,top+area[1]+y
        wait(0)
        check(identity()==(name,rect),"规划期间窗口已改变")
        check(u.SetCursorPos(X,Y),'无法定位鼠标')
        wait(.16)
        fresh=grab()
        check(not changed(live,crop(fresh,area)) and
              matches_face(crop(fresh,area),tile,x,y,split) and
              not changed(tray,crop(fresh,slot)),'画面变化')
        check(sixth_ready(cards,route,slots,crop(fresh,area),tiles,split),
              '第六格缺少同类明牌收尾，暂停')
        pos=wt.POINT()
        check(u.GetCursorPos(c.byref(pos)) and (pos.x,pos.y)==(X,Y)
              and u.GetAncestor(u.WindowFromPoint(pos),2)==hwnd
              and identity()==(name,rect),'目标被遮挡或鼠标已移动')
        wait(0)
        u.mouse_event(2,0,0,0,0)
        u.mouse_event(4,0,0,0,0)
        wait(.95)
        for _ in range(14):
            after=grab()
            previous=crop(after,slot)
            if occupied(empty,previous)==sum(expected) and changed(tray,previous):
                wait(.2)
                stable=grab()
                if (occupied(empty,crop(stable,slot))==sum(expected) and
                    not changed(previous,crop(stable,slot)) and
                    not changed(crop(after,area),crop(stable,area))):
                    after=stable
                    previous=crop(after,slot)
                    break
            wait(.15)
        else:
            raise RuntimeError('等待动画超时，底槽或牌面未稳定')
        check(changed(tray,previous) and not matches_face(crop(after,area),tile,x,y,split),
              '未能确认点击结果')
        check(occupied(empty,previous)==sum(expected),'底槽实测与预期不符')
        if long_game and split is None:
            memory.commit(move.kind,slots,cards)
            remember(samples,live,original,move.kind,x,y)
        slots=expected
        print('已确认点击',step+1,flush=True)


if __name__=='__main__':
    try:
        main()
    except (RuntimeError,KeyboardInterrupt) as exc:
        print('停止',exc)
    finally:
        cv2.destroyAllWindows()
