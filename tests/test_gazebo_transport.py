from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from diam20k.gazebo_transport import _native_pose_sender


class GazeboPoseSenderTest(unittest.TestCase):
    def test_reuses_node_and_sends_model_pose(self):
        def pose_type(**fields):
            return SimpleNamespace(position=SimpleNamespace(), orientation=SimpleNamespace(), **fields)

        node = Mock()
        node.request.return_value = (True, SimpleNamespace(data=True))
        node_type = Mock(return_value=node)
        boolean_type = object
        modules = {
            "gz.transport": SimpleNamespace(Node=node_type),
            "gz.msgs.pose_pb2": SimpleNamespace(Pose=pose_type),
            "gz.msgs.boolean_pb2": SimpleNamespace(Boolean=boolean_type),
        }
        service = "/world/diam20k/set_pose"
        with patch("diam20k.gazebo_transport.importlib.import_module", side_effect=modules.__getitem__):
            send = _native_pose_sender(service, "diam20k_aircraft")
        send((0., 2., 3., 4., 0., 0., 0., 1.))
        send((.1, 5., 6., 7., .1, .2, .3, .4))

        node_type.assert_called_once_with()
        self.assertEqual(node.request.call_count, 2)
        endpoint, pose, request_type, reply_type, timeout = node.request.call_args.args
        self.assertEqual(endpoint, service)
        self.assertEqual(pose.name, "diam20k_aircraft")
        self.assertEqual(vars(pose.position), {"x": 5., "y": 6., "z": 7.})
        self.assertEqual(vars(pose.orientation), {"x": .1, "y": .2, "z": .3, "w": .4})
        self.assertIs(request_type, pose_type)
        self.assertIs(reply_type, boolean_type)
        self.assertGreater(timeout, 0)
        node.request.return_value = (True, SimpleNamespace(data=False))
        with self.assertRaisesRegex(RuntimeError, service):
            send((0., 0., 0., 0., 0., 0., 0., 1.))

    def test_missing_bindings_returns_none(self):
        with patch("diam20k.gazebo_transport.importlib.import_module", side_effect=ImportError):
            self.assertIsNone(_native_pose_sender("/service", "aircraft"))
