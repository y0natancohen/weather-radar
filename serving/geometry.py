"""Geometry of the IMS regional radar overlay."""
import math

# The IMS viewer stretches its IMSRadar overlay between these Leaflet bounds.
WEST, EAST = 31.7662931774178858, 37.864813247553009
SOUTH, NORTH = 29.4468656950938161, 34.5318966003582659

IMAGE_SIZE = 940
OVERLAY = dict(west=WEST, east=EAST, north=NORTH, south=SOUTH, image_size=IMAGE_SIZE)


def radar_cell(latitude, longitude):
    if not (SOUTH < latitude <= NORTH and WEST <= longitude < EAST):
        return None

    def mercator(lat):
        return math.asinh(math.tan(math.radians(lat)))

    x = int((longitude - WEST) / (EAST - WEST) * IMAGE_SIZE)
    y = int((mercator(NORTH) - mercator(latitude)) / (mercator(NORTH) - mercator(SOUTH)) * IMAGE_SIZE)
    return x, y
