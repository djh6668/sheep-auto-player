import unittest
from horizon import Memory
from strategy import Card
from joint import metrics,compact,validate


class Horizon(unittest.TestCase):
    def test_age_from_confirmed_moves(self):
        m=Memory()
        m.commit(0,(0,0),[])
        m.commit(1,(1,0),[])
        m.commit(0,(1,1),[])
        self.assertEqual(m.age(0),3)
        m.commit(0,(2,1),[])
        self.assertEqual(m.age(0),0)

    def test_no_hidden_first_and_stale_prediction(self):
        m=Memory()
        cards=[Card(0,x,0) for x in range(3)]+[Card(1,4,0),Card(2,5,1,8)]
        slots=(0,0,2,2)
        def choose():
            return m.choose(cards,slots,[0,1,2],lambda c:False)
        for _ in range(3):
            self.assertEqual(choose(),[0,1,2])
            m.commit(0,(2,0,0,0),cards)
        self.assertEqual(choose(),[3,4])
        m.commit(0,(2,0,0,0),cards[:-1])
        self.assertEqual(choose(),[0,1,2])

    def test_old_pair_and_high_slots(self):
        m=Memory()
        m.entered={1:1}
        m.turn=13
        cards=[Card(0,i,0) for i in range(3)]+[Card(1,4,0),Card(1,5,0)]
        self.assertEqual(m.choose(cards,(0,1),[0,1,2],lambda c:False),[3,4])
        self.assertEqual(m.choose(cards,(0,1,2,2),[],lambda c:True),[])

    def test_probability_ranking_is_repeatable(self):
        m=Memory()
        m.commit(1,(0,0,0),[])
        cards=[Card(0,1,0),Card(1,2,0),Card(1,2,1,2)]
        for _ in range(2):
            self.assertEqual(m.choose(cards,(0,1,0),[0],lambda c:True),[1])

    def test_shorter_residence(self):
        C=[(0,0,0),(1,90,0)]*3
        q=list(range(1,7))
        r=compact(C,q,4)
        self.assertEqual(sorted(r),q)
        self.assertEqual(validate(C,r,40)[-1][-1],2)
        self.assertLess(metrics(C,r)[3],metrics(C,q)[3])

    def test_six_needs_independent_finisher(self):
        from reverse_search import backward
        prefix=[(i,i*60,0) for i in range(5)]
        blocked=prefix+[(4,0,80),(4,0,80)]
        self.assertFalse(backward(blocked,cap=6,start=6,guarded=True)[0])
        ready=prefix+[(4,0,80),(4,60,80)]
        self.assertTrue(backward(ready,cap=6,start=6,guarded=True)[0])
