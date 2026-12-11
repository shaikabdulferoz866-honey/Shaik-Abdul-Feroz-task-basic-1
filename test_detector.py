import unittest,tempfile
from pathlib import Path
import numpy as np
import cv2
from detector import inspect_pixel, nearest_name, hsv_mask, load_image

class TestDetector(unittest.TestCase):
    def setUp(self): self.im=np.array([[[0,0,255],[0,255,0],[255,0,0]]],dtype=np.uint8)
    def test_rgb(self): self.assertEqual(inspect_pixel(self.im,0,0)['hex'],'#FF0000')
    def test_hsv(self): self.assertEqual(inspect_pixel(self.im,1,0)['H'],60)
    def test_names(self): self.assertEqual(nearest_name((255,0,0)),('red',0.0))
    def test_bad_rgb(self):
        with self.assertRaises(ValueError): nearest_name((256,0,0))
    def test_bounds(self):
        with self.assertRaises(ValueError): inspect_pixel(self.im,3,0)
    def test_bad_image(self):
        with self.assertRaises(ValueError): inspect_pixel(np.zeros((2,2)),0,0)
    def test_red_mask(self): np.testing.assert_array_equal(hsv_mask(self.im,(0,100,100),(10,255,255)),[[255,0,0]])
    def test_hue_wrap(self):
        colors=cv2.cvtColor(np.array([[[179,255,255],[0,255,255],[60,255,255]]],dtype=np.uint8),cv2.COLOR_HSV2BGR)
        np.testing.assert_array_equal(hsv_mask(colors,(170,100,100),(10,255,255)),[[255,255,0]])
    def test_bad_bounds(self):
        with self.assertRaises(ValueError): hsv_mask(self.im,(0,200,0),(10,100,255))
    def test_missing_file(self):
        with self.assertRaises(ValueError): load_image('nonexistent.jpg')
    def test_corrupt_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.png';p.write_bytes(b'not an image')
            with self.assertRaises(ValueError): load_image(p)
    def test_unicode_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'colör.png';p.write_bytes(cv2.imencode('.png',self.im)[1].tobytes())
            np.testing.assert_array_equal(load_image(p),self.im)
