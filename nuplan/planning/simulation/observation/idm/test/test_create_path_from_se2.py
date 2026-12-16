import unittest

from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2


class CreatePathFromSE2Tests(unittest.TestCase):
    """Tests that path construction keeps the final waypoint."""

    def test_keeps_the_last_waypoint(self) -> None:
        """A path of distinct states includes the last one."""
        states = [StateSE2(0.0, 0.0, 0.0), StateSE2(10.0, 0.0, 0.0), StateSE2(20.0, 0.0, 0.0)]
        path = create_path_from_se2(states)

        self.assertEqual(20.0, path.get_sampled_path()[-1].x)
        self.assertEqual(20.0, path.get_end_progress())

    def test_two_points_make_a_path(self) -> None:
        """A segment given by its endpoints is a valid path."""
        path = create_path_from_se2([StateSE2(0.0, 0.0, 0.0), StateSE2(10.0, 0.0, 0.0)])

        self.assertEqual(10.0, path.get_sampled_path()[-1].x)
        self.assertEqual(10.0, path.get_end_progress())

    def test_drops_a_repeated_state_but_keeps_the_end(self) -> None:
        """A state that did not move is skipped, and the real end remains."""
        states = [
            StateSE2(0.0, 0.0, 0.0),
            StateSE2(0.0, 0.0, 0.0),
            StateSE2(10.0, 0.0, 0.0),
            StateSE2(20.0, 0.0, 0.0),
        ]
        path = create_path_from_se2(states)

        self.assertEqual([0.0, 10.0, 20.0], [state.x for state in path.get_sampled_path()])
        self.assertEqual(20.0, path.get_end_progress())
