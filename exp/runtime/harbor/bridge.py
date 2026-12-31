"""Local-only connection to a single trial's mounted socket inside a Linux sandbox."""

import select
import socket
import socketserver
import sys


class _Bridge(socketserver.StreamRequestHandler):
    """Connect one verifier HTTP request to the bounded host-side chat transport."""

    def handle(self) -> None:
        """Forward bytes until either end closes or the verifier's deadline passes."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
            endpoint.connect("/run/exp/session.sock")
            peers = (endpoint, self.connection)
            while True:
                ready, _, _ = select.select(peers, [], [], _IDLE_TIMEOUT)
                if not ready:
                    return
                for source in ready:
                    chunk = source.recv(65536)
                    if not chunk:
                        return
                    target = self.connection if source is endpoint else endpoint
                    target.sendall(chunk)


if __name__ == "__main__":
    _IDLE_TIMEOUT = float(sys.argv[1])
    with socketserver.TCPServer(("127.0.0.1", 8031), _Bridge) as server:
        server.serve_forever()
