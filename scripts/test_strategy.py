import unittest
import numpy as np
from strategy import Card, plan, add, infer, occupied

class Strategy(unittest.TestCase):
    def test_capacity(self):
        self.assertIsNone(add((2,2,2,0),3))
        self.assertEqual(add((2,2,2,0),1),(2,0,2,0))
    def test_reveal(self):
        cards=[Card(0,10,20),Card(1,50,20),Card(2,20,30,1)]
        self.assertEqual(plan(cards,(0,0,2))[:2],[0,2])
        self.assertFalse(plan(cards,(0,0,2),False))
    def test_no_blind(self):
        self.assertFalse(plan([Card(0,1,1)],(0,)))
    def test_avoid_dead_end(self):
        cards=[Card(0,0,0),Card(1,40,0),Card(1,80,0)]
        self.assertEqual(plan(cards,(0,1,2,2),False),[1,2])
    def test_partial(self):
        a,b=np.random.default_rng(1).integers(30,250,(2,40,40,3),dtype=np.uint8)
        frame=np.zeros((90,105,3),np.uint8)
        frame[10:50,30:70]=b*.7
        frame[10:50,10:50]=a
        cards=infer(frame,[a,b],[[(30,30)],[]])
        self.assertTrue(any(c.kind==1 and c.mask==1 and c.x==50 for c in cards))
        frame[10:50,50:70]=0
        self.assertEqual(len(infer(frame,[a,b],[[(30,30)],[]])),1)
    def test_tray(self):
        a=np.zeros((40,280,3),np.uint8)
        b=a.copy()
        b[:,:80]=90
        self.assertEqual(occupied(a,b),2)
        b[:,200:240]=100
        self.assertEqual(occupied(a,b),-1)

class Replan(unittest.TestCase):
    def test_rollout(self):
        from strategy import decide
        cards=[Card(0,10,20),Card(1,50,20),Card(2,20,30,1)]
        self.assertEqual(decide(cards,(0,0,2),True),[0,2])
        self.assertFalse(decide(cards,(0,0,2),False))
        self.assertFalse(decide(cards[1:2],(1,0,2),True))
        self.assertEqual(decide([Card(2,20,30)],(1,0,2),True),[0])
    def test_pair_of_blockers(self):
        from strategy import decide
        cards=[Card(0,10,20),Card(1,50,20),Card(2,20,30,3)]
        self.assertEqual(set(decide(cards,(0,0,2),True)[:2]),{0,1})
        self.assertFalse(decide(cards,(1,1,2),True))
    def test_multigroup(self):
        from strategy import decide
        cards=[Card(i%2,10*i,10) for i in range(6)]
        path=decide(cards,(0,0),True)
        self.assertEqual(len(set(path)),6)
        self.assertEqual(len({cards[i].kind for i in path[:3]}),1)
    def test_no_speculative_overflow(self):
        from strategy import decide
        cards=[Card(0,10,20),Card(1,50,20),Card(2,20,30,3)]
        self.assertFalse(decide(cards,(1,0,2),True))
    def test_rolling_real_pixels(self):
        from strategy import decide
        from player import find
        a,b=np.random.default_rng(90).integers(30,250,(2,40,40,3),dtype=np.uint8)
        frame=np.zeros((90,200,3),np.uint8)
        frame[10:50,30:70]=b*.7
        frame[10:50,10:50]=a
        frame[10:50,80:120]=frame[10:50,130:170]=b
        tray=(0,0)
        for step in range(4):
            cards=infer(frame,[a,b],[find(frame,t) for t in [a,b]])
            route=decide(cards,tray,True)
            self.assertTrue(route)
            c=cards[route[0]]
            self.assertFalse(c.mask)
            tray=add(tray,c.kind)
            frame[c.y-20:c.y+20,c.x-20:c.x+20]=0
            if c.kind==0:
                frame[10:50,30:70]=b
        self.assertEqual(tray,(1,0))

class LongGame(unittest.TestCase):
    def test_prioritize_unlock(self):
        from strategy import decide
        cards=[Card(0,i,1) for i in range(4)]+[Card(1,3,2,8)]
        self.assertEqual(decide(cards,(0,0),True)[0],3)
    def test_long_only(self):
        from strategy import decide
        cards=[Card(0,0,0),Card(1,2,1),Card(1,2,2)]
        self.assertFalse(decide(cards,(0,0),True))
        self.assertEqual(decide(cards,(0,0),True,True),[1])
        self.assertFalse(decide(cards,(0,2),True,True) == [0])
        self.assertFalse(decide([Card(0,0,0)],(1,2,2),True,True))
    def test_shadow(self):
        from player import find
        tile=np.random.default_rng(42).integers(10,255,(72,72,3),dtype=np.uint8)
        board=np.hstack([tile,tile,tile])
        board[:4,72:144]=0
        board[:,144:]//=2
        self.assertEqual(find(board,tile),[(36,36),(108,36)])
    def test_hidden_with_shadow(self):
        a,b=np.random.default_rng(15).integers(30,250,(2,80,80,3),dtype=np.uint8)
        board=np.zeros((110,160,3),np.uint8)
        board[10:90,50:130]=b*.6
        board[10:90,10:90]=a
        board[10:90,90:94]=12
        cards=infer(board,[a,b],[[(50,50)],[]])
        self.assertIn(Card(1,90,50,1),cards)


class Regression(unittest.TestCase):
    def test_seed_1500(self):
        from benchmark import run
        self.assertTrue(run(1500))

    def test_stop(self):
        from strategy import decide
        reasons=set()
        cards=[Card(k,i,0) for i,k in enumerate([4,0,0,4])]
        self.assertFalse(decide(cards,(0,0,2,2,0,1),True,True,reasons))
        self.assertIn('占槽限制',reasons)
        reasons.clear()
        self.assertFalse(decide([],(0,),True,True,reasons))
        self.assertIn('没有可识别的明牌',reasons)

    def test_reveal_changed(self):
        from strategy import decide
        cards=[Card(0,0,0),Card(1,0,1,1)]
        self.assertEqual(decide(cards,(0,2,0,1),True,True),[0,1])
        self.assertFalse(decide([Card(2,0,1)],(1,2,0,1),True,True))
        self.assertEqual(decide([Card(1,0,1)],(1,2,0,1),True,True),[0])

    def test_probe(self):
        from strategy import decide
        cards=[Card(0,0,0)]
        self.assertEqual(decide(cards,(0,1,2,0),True,True),[0])
        self.assertFalse(decide(cards,(0,2,2,0),True,True))
        self.assertEqual(decide(cards,(1,1,2,0),True,True),[0])

    def test_rescue(self):
        from strategy import rescue
        cards=[Card(0,0,0),Card(1,1,0),Card(2,1,1,3)]
        notes=set()
        self.assertEqual(rescue(cards,(0,0,2),5,notes),[0,1,2])
        self.assertFalse(rescue(cards,(0,0,2),5,notes,budget=0))
        self.assertIn('预算耗尽',notes)
        self.assertFalse(rescue(cards,(1,1,2),5,notes))

    def test_corner(self):
        a,b,t=np.random.default_rng(64).integers(30,240,(3,80,80,3),dtype=np.uint8)
        frame=np.zeros((150,150,3),np.uint8)
        frame[10:90,10:90]=t*.7
        frame[10:90,62:142]=a
        frame[62:142,10:90]=b
        cards=infer(frame,[a,b,t],[[(102,50)],[(50,102)],[]])
        self.assertIn(Card(2,50,50,3),cards)

    def test_beam_pruning(self):
        from strategy import decide
        n=17
        cards=[Card(i,i,0) for i in range(n+2)]+[Card(n+2,0,1,3<<n)]
        cards.extend(Card(n+3+i,i,1,1<<(i//2)) for i in range(n*2))
        tray=(0,)*(n+2)+(2,)+(0,)*(n*2)
        self.assertFalse(plan(cards,tray,True,9,128,5))
        self.assertEqual(decide(cards,tray,True,True),[17,18,19])

    def test_visible_after_pruning(self):
        from strategy import decide
        from unittest.mock import patch
        cards=[Card(2,i,0) for i in range(3)]
        with patch('strategy.plan',return_value=[]):
            self.assertEqual(decide(cards,(2,2,0),True,True),[0,1,2])
            self.assertFalse(decide(cards,(2,2,0,1),True,True))
            self.assertFalse(decide(cards[:2]+[Card(2,3,0,1)],(2,2,0),False))

    def test_finish_triple(self):
        from unittest.mock import patch
        from strategy import decide
        cards=[Card(k,i,0) for i,k in enumerate([0,1,1,1])]
        with patch('strategy.plan',return_value=[0,1,2,3]):
            self.assertEqual(decide(cards,(0,0),True,True),[1,2,3])


class Planning(unittest.TestCase):
    def test_endgame(self):
        from replay import position,replay
        from strategy import continuation,decide
        board,t=position()
        cards=list(board.values())
        route,n,cut=continuation(cards,t)
        self.assertEqual((n,cut),(4,False))
        self.assertEqual(max(replay(board,t,[list(board)[i] for i in route])),6)
        self.assertEqual(decide(cards,t,True,True,held={7})[0],route[0])
        self.assertTrue(continuation(cards,t,budget=1)[2])

    def test_five_conditional(self):
        from replay import position
        from strategy import continuation,decide
        for under in [None]+list(range(10)):
            b,t=position(True,True,under)
            cards=list(b.values())
            self.assertEqual(continuation(cards,t)[1],int(under==3))
            self.assertFalse(decide(cards,t,True,True))

    def test_reserve_is_not_probe(self):
        from strategy import decide
        self.assertFalse(decide([Card(0,0,0)],(1,),True,True,held={0}))
        self.assertEqual(decide([Card(0,0,0)],(2,),True,True,held={0}),[0])

    def test_cycle(self):
        from strategy import continuation
        self.assertEqual(continuation([Card(0,0,0,2),Card(0,1,0,1)],(1,))[0],[])


class RevealWindow(unittest.TestCase):
    def test_open_before_six(self):
        from strategy import decide
        slots=(0,1,2,1)
        cards=[Card(0,0,0),Card(1,1,0),Card(1,0,1,1)]
        self.assertEqual(decide(cards,slots,True,True),[0,2,1])
        self.assertEqual(decide(cards,slots,True),[])
        self.assertEqual(decide(cards,slots,False),[])
        # A bad forecast must not authorize spending slot six.
        self.assertEqual(decide([cards[1],Card(0,0,1)],(1,1,2,1),True,True),[])
        self.assertEqual(len(decide([cards[1],Card(1,0,1)],(1,1,2,1),True,True)),2)

    def test_no_blind_six(self):
        from strategy import reveal_route
        cards=[Card(0,0,0),Card(1,1,0),Card(1,0,1,1)]
        self.assertEqual(reveal_route(cards,(0,1,2,2)),[])
        self.assertEqual(reveal_route(cards,(0,1,2,1),{0}),[])
        self.assertEqual(reveal_route(cards,(0,1,2,1),{1}),[])
        self.assertEqual(reveal_route(cards[:-1]+[Card(1,0,1,3)],(0,1,2,1)),[])

    def test_grid_and_ambiguous_face(self):
        from strategy import grid_guesses
        a,b=np.random.default_rng(465).integers(25,240,(2,37,37,3),dtype=np.uint8)
        field=np.zeros((407,350,3),np.uint8)
        field[71:108,71:108]=(b*.6).astype(np.uint8)
        field[50:87,50:87]=a
        self.assertIn(Card(1,89,89,1),grid_guesses(field,[a,b],[Card(0,68,68)]))
        self.assertFalse(grid_guesses(field,[a,b,b],[Card(0,68,68)]))
