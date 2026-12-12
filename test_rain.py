import unittest
from PIL import Image
from rain import radar_reading


class ReadingTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("P", (100, 100))
        self.image.putpalette([0, 0, 0, 0, 185, 180])
        self.image.info["transparency"] = 0

    def test_empty_image(self):
        self.assertEqual(radar_reading(self.image, 32, 35), ("no echo detected", "none detected in image"))

    def test_home_and_nearby(self):
        self.image.putpixel((53, 50), 1)
        self.assertEqual(radar_reading(self.image, 32, 35), ("rain detected", "0 km"))
        home, distance = radar_reading(self.image, 32, 34.9)
        self.assertEqual(home, "no echo detected")
        self.assertTrue(9 < float(distance.split()[0]) < 14)
