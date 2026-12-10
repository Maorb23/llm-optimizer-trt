"""Real socket regression checks for worker port availability."""

import socket
import unittest

from llm_optimizer.experiment.multi_gpu_checks import available_ports


class AvailablePortsTests(unittest.TestCase):
    def test_active_listener_is_rejected(self):
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", 0))
            server.listen()
            with self.assertRaises(OSError):
                available_ports((server.getsockname()[1],))

    def test_closed_server_connection_is_reusable(self):
        with socket.socket() as server, socket.socket() as client:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
            server.listen()
            client.connect(server.getsockname())
            connection, _ = server.accept()
            # The server closes first, leaving its port in TIME_WAIT after
            # the client closes. No process is listening on that port.
            connection.close()
            self.assertEqual(client.recv(1), b"")
        available_ports((port,))


if __name__ == "__main__":
    unittest.main()
