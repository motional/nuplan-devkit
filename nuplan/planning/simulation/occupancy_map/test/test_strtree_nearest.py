import unittest

from shapely.geometry import box

from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap


class STRTreeNearestTests(unittest.TestCase):
    """Tests that nearest-entry lookup ignores an id by equality."""

    def test_substring_ids_do_not_hide_the_nearest_geometry(self) -> None:
        """car_1 is not skipped when the query id is car_10."""
        occupancy = STRTreeOccupancyMap(
            {
                "car_1": box(10, 0, 14, 2),
                "car_10": box(0, 0, 4, 2),
                "car_2": box(30, 0, 34, 2),
            }
        )

        nearest_id, _, _ = occupancy.get_nearest_entry_to("car_10")

        self.assertEqual("car_1", nearest_id)

    def test_nearest_when_only_one_other_geometry_remains(self) -> None:
        """A query still returns the other geometry when its id is a substring."""
        occupancy = STRTreeOccupancyMap({"car_1": box(10, 0, 14, 2), "car_10": box(0, 0, 4, 2)})

        nearest_id, _, distance = occupancy.get_nearest_entry_to("car_10")

        self.assertEqual("car_1", nearest_id)
        self.assertGreater(distance, 0.0)
