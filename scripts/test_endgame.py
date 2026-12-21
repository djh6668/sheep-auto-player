import unittest
from strategy import Card
from endgame import first_clear

class Endgame(unittest.TestCase):
    def test_chain(self):
        cards=[Card(0,0,0),Card(1,1,0,1),Card(2,2,0,2)]
        self.assertEqual(first_clear(cards,(0,0,2))[0],[0,1,2])
        self.assertTrue(first_clear(cards,(0,0,2),1)[2])

    def test_two_wheat(self):
        cards=[Card(0,0,0),Card(0,1,0),Card(1,2,0,2),Card(0,3,0,4)]
        self.assertEqual(first_clear(cards,(0,0,1,1,1,1))[0],[])
        self.assertTrue(first_clear(cards,(0,0,1,1,1,0))[0])


class Reveal(unittest.TestCase):
    def test_pile(self):
        import numpy as np
        from endgame import reveal_first, stacked
        board=np.full((110,200,3),135,np.uint8)
        tile=np.zeros((37,37,3),np.uint8)
        cards=[Card(0,45,55),Card(0,130,55)]
        self.assertFalse(stacked(board,130,55))
        for dx in [26,31,36]:
            board[42:68,130+dx]=80
        self.assertEqual(reveal_first(board,[tile],cards,(2,),[0]),[1])
        self.assertEqual(reveal_first(board,[tile],cards,(1,),[0,1]),[0,1])
        cards.append(Card(0,55,45,1))
        self.assertEqual(reveal_first(board,[tile],cards,(2,),[0]),[0])

    def test_longer_visible_chain(self):
        from unittest.mock import patch
        from endgame import review
        cards=[Card(0,i,0) for i in range(3)]+[Card(1,i,2) for i in range(3)]
        more=cards+[Card(2,1,1,8)]
        with patch('endgame.deeper',return_value=more),patch('strategy.continuation',side_effect=[([3,4,5,6],2,False),([0,1,2],1,False)]):
            self.assertEqual(review(None,[],cards,(0,0,2),[0,1,2],set())[1],[3,4,5])


class SlotSafety(unittest.TestCase):
    def test_fresh_finisher(self):
        from player import sixth_ready
        from unittest.mock import patch
        cards=[Card(0,10,10),Card(0,60,10),Card(0,20,20,1)]
        args=((1,2,2),None,['tile'],None)
        with patch('player.matches_face',return_value=True) as match:
            self.assertFalse(sixth_ready(cards,[0,2],*args))
            self.assertFalse(sixth_ready(cards,[0,0],*args))
            self.assertTrue(sixth_ready(cards,[0,1],*args))
            match.assert_called_once_with(None,'tile',60,10,None)
            match.return_value=False
            self.assertFalse(sixth_ready(cards,[0,1],*args))

    def test_guarded_search(self):
        from strategy import continuation
        cards=[Card(0,0,0),Card(0,1,1,1)]
        self.assertEqual(continuation(cards,(1,2,2))[1],1)
        self.assertEqual(continuation(cards,(1,2,2),guarded=True)[1],0)
        cards=[Card(1,0,0),Card(2,1,1,1),Card(0,2,2,2),
               Card(0,3,3),Card(0,4,4)]
        self.assertEqual(continuation(cards,(0,0,0,2),guarded=True)[1],1)

    def test_open_two_layers_then_recheck(self):
        from unittest.mock import patch
        from endgame import review
        cards=[Card(1,0,0),Card(0,3,3),Card(2,1,1,1)]
        more=cards+[Card(0,2,2,4)]
        with patch('endgame.deeper',return_value=more):
            _,route=review(None,[],cards,(1,0,0,2),[],set())
            self.assertEqual(route[:2],[0,2])
            self.assertEqual(set(route[2:]),{1,3})


class FiveSlots(unittest.TestCase):
    def test_early_reveal(self):
        from endgame import five_plan
        cards=[Card(0,i,0) for i in range(3)]+[Card(1,1,1,1)]
        self.assertEqual(five_plan(cards,(0,2,1,1),[0,1,2]),[0,3])
        self.assertFalse(five_plan(cards[:3],(0,2,1,1),[]))

    def test_two_layers(self):
        from endgame import five_plan
        cards=[Card(0,0,0),Card(1,1,1,1),Card(2,2,2,2)]
        self.assertEqual(five_plan(cards,(0,0,2),[]),[0,1,2])
        self.assertFalse(five_plan(cards,(0,0,2,2),[]))

    def test_backward(self):
        from reverse_search import backward,validate
        C=[(0,0,0),(1,60,0),(0,0,0),(0,0,0)]
        seq,_,_,cut=backward(C,cap=2)
        self.assertFalse(cut)
        self.assertEqual(seq,[1,3,4])
        self.assertEqual(validate(C,seq)[-1][-1],1)
        self.assertFalse(backward(C,cap=2,start=2)[0])
        self.assertTrue(backward(C,cap=2,budget=1)[-1])


class Rolling(unittest.TestCase):
    def test_side_group(self):
        from endgame import prefer
        cards=[Card(k,i,0) for k in (0,1) for i in range(3)]
        self.assertEqual(prefer(cards,(0,0),[0,1,2],lambda c:c.kind==1),[3,4,5])
        self.assertEqual(prefer(cards,(2,0),[0],lambda c:c.kind==1),[0])

    def test_risk_before_first_clear(self):
        from endgame import needs_six
        cards=[Card(0,0,0),Card(1,1,0)]
        self.assertFalse(needs_six(cards,(2,2,1),[0,1]))
        self.assertTrue(needs_six(cards,(1,2,2),[0,1]))

    def test_shared_blockers(self):
        from endgame import probe
        cards=[Card(i,i,0) for i in range(3)]+[Card(0,0,1,6)]
        self.assertEqual(probe(cards,(0,0,0,2),[0]),[1])
        self.assertEqual(probe(cards,(0,0,1,2),[0]),[0])
        self.assertFalse(probe(cards,(0,0,0,2),[]))

    def test_no_peeking_into_aligned_stack(self):
        from rolling import layout
        C=[(1,20,20),(2,25,20),(3,46,41)]
        cards,ids,_=layout(C,set())
        self.assertEqual(ids,[0])
        cards,ids,_=layout(C,{0})
        self.assertEqual(ids,[1,2])
        self.assertEqual(cards[1].mask,1)


class ReservePlanning(unittest.TestCase):
    def test_isolated_duplicate(self):
        from endgame import prefer
        cards=[Card(0,20,260),Card(0,200,60),Card(1,242,60),Card(2,200,102)]
        self.assertEqual(prefer(cards,(2,0,0),[0],lambda c:False),[1])
        cards.append(Card(1,41,239,1))
        self.assertEqual(prefer(cards,(2,0,0),[0],lambda c:False),[0])

    def test_reserve_remains_visible(self):
        from endgame import reserve
        cards=[Card(0,0,0),Card(1,1,1),Card(2,2,2),Card(2,4,4),Card(0,3,3,6)]
        self.assertEqual(reserve(cards,(2,0,0,1),[0]),[1,2,4])
        self.assertEqual(reserve(cards,(2,0,0,2),[0]),[0])
        self.assertEqual(reserve(cards[:-1],(2,0,0,1),[0]),[0])

    def test_shared_blocker_before_deep_match(self):
        from endgame import reserve
        cards=[Card(0,0,0),Card(1,1,1,1),Card(0,2,2,2),Card(0,3,3),
               Card(2,4,4),Card(2,5,5),Card(3,6,6,48)]
        route=[0,1,2,3]
        self.assertEqual(reserve(cards,(0,1,0,1),route),[4])
        self.assertEqual(reserve(cards,(0,1,0,2),route),route)


class Archive190(unittest.TestCase):
    def test_reorder_without_new_pickup(self):
        from endgame import prefer
        cards=[Card(0,i,0) for i in range(3)]+[Card(1,4,0),Card(1,5,0,2)]
        self.assertEqual(prefer(cards,(0,1,1,2),[0,1,2],lambda c:False),[1,0,2])
        self.assertEqual(prefer(cards[:-1],(0,1,1,2),[0,1,2],lambda c:False),[0,1,2])

    def test_safe_stack_window(self):
        from endgame import open_stack
        cards=[Card(0,0,0),Card(1,1,0),Card(1,2,0),Card(1,3,0,1)]
        cards.extend(Card(2,i,1) for i in range(13))
        pile=lambda c:c.y==1
        self.assertEqual(open_stack(cards,(0,0,0),[0,1,2,3],pile),[4])
        self.assertEqual(open_stack(cards,(1,1,1),[0,1,2,3],pile),[0,1,2,3])
        self.assertEqual(open_stack(cards,(0,0,0),[1,2,3],pile),[1,2,3])

    def test_no_learning_from_unverified_patch(self):
        from player import remember
        import numpy as np
        samples={}
        board=np.zeros((80,80,3),dtype=np.uint8)
        t=np.random.default_rng(45).integers(0,255,(37,37,3),dtype=np.uint8)
        remember(samples,board,[t],0,38,38)
        self.assertFalse(samples)
        board[20:57,20:57]=t
        remember(samples,board,[t],0,38,38)
        self.assertEqual(len(samples[0]),1)
