import unittest
import numpy as np
from player import find, changed

class Cases(unittest.TestCase):
    def test_visible(self):
        tile=np.random.default_rng(9).integers(0,255,(32,32,3),dtype=np.uint8)
        board=np.zeros((80,180,3),np.uint8)
        for x in (5,45,85,125):
            board[10:42,x:x+32]=tile
        board[10:30,125:156]=0
        self.assertEqual(find(board,tile),[(21,26),(61,26),(101,26)])
    def test_stale(self):
        a=np.zeros((50,50,3),np.uint8)
        self.assertFalse(changed(a,a))
        self.assertTrue(changed(a,255-a))

if __name__=='__main__': unittest.main()


class Held(unittest.TestCase):
    def test_no_probe(self):
        from player import read_cards,matches_face
        import cv2
        tile=np.random.default_rng(41).integers(0,255,(37,37,3),dtype=np.uint8)
        img=np.zeros((160,160,3),np.uint8)
        large=cv2.resize(tile,(40,40))
        img[110:150,20:60]=large
        self.assertFalse(read_cards(img,[tile],(1,),True,100))
        img[110:150,65:105]=large
        img[20:57,20:57]=tile
        cards=read_cards(img,[tile],(0,),False,100)
        self.assertEqual(len(cards),3)
        for c in cards:
            self.assertTrue(matches_face(img,tile,c.x,c.y,100))
        img[110:150,20:60]=0
        self.assertFalse(matches_face(img,tile,40,130,100))

    def test_reject_stale(self):
        from player import same_position
        img=np.zeros((100,100,3),np.uint8)
        ref=dict(board=img,previous=img)
        self.assertTrue(same_position(img,img,ref))
        self.assertFalse(same_position(img,img+1,ref))
        self.assertFalse(same_position(img+255,img,ref))
