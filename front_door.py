"""
The port phones connect to. HTTPS is passed on to the app's server; a plain http:// visit (an
address typed without "https://") is redirected to the https:// address instead of being dropped.

    door = FrontDoor(port=7860, backend_port=7862, certfile=..., keyfile=...)
    door.start()          # background thread

The phone's TLS connection ends here (with the app's certificate) and its bytes go to the server
on 127.0.0.1 unchanged - over TLS again when `backend_tls` (Gradio: it then builds links with the
phone's own address and https), or plain. Over plain http:
  * /ca downloads this PC's CA certificate (`ca_bytes`), which a phone can install to trust the
    app without warnings (see local_https.py);
  * with `local_plain`, a browser on this PC (127.0.0.1) is served over plain http - browsers
    treat http://localhost as secure, so the camera works there without a certificate;
  * everything else is redirected to https://.
"""
import asyncio
import socket
import ssl
import threading

HEAD_LIMIT = 16384
TIMEOUT_S = 20
CA_PATHS = ("/ca", "/ca.crt", "/ca.pem")


class FrontDoor:
    def __init__(self, port, backend_port, certfile, keyfile, host="0.0.0.0", backend_tls=True,
                 local_plain=False, ca_bytes=None):
        self.host, self.port, self.backend_port = host, port, backend_port
        self.backend_tls, self.local_plain, self.ca_bytes = backend_tls, local_plain, ca_bytes
        self.server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.server_ctx.load_cert_chain(certfile, keyfile)
        self.client_ctx = None
        if backend_tls:
            self.client_ctx = ssl.create_default_context()
            self.client_ctx.check_hostname = False
            self.client_ctx.verify_mode = ssl.CERT_NONE   # our own server on 127.0.0.1
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        self.sock.bind((host, port))   # fails here (OSError) if the port is taken
        self.sock.listen(128)
        self.sock.setblocking(False)

    def start(self):
        threading.Thread(target=self._run, name="front-door", daemon=True).start()

    def _run(self):
        loop = asyncio.SelectorEventLoop()   # add_reader (to peek) needs a selector loop
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._serve())

    async def _serve(self):
        loop = asyncio.get_running_loop()
        tasks = set()   # the loop only keeps weak references: unreferenced tasks get collected mid-way
        while True:
            conn, addr = await loop.sock_accept(self.sock)
            conn.setblocking(False)
            task = loop.create_task(self._handle(conn, addr[0]))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    async def _peek(self, conn):
        """First byte the client sent, without taking it off the socket."""
        loop = asyncio.get_running_loop()
        while True:
            try:
                return conn.recv(1, socket.MSG_PEEK)
            except (BlockingIOError, InterruptedError):
                ready = loop.create_future()
                loop.add_reader(conn.fileno(), lambda: ready.done() or ready.set_result(None))
                try:
                    await ready
                finally:
                    loop.remove_reader(conn.fileno())

    async def _handle(self, conn, peer):
        loop = asyncio.get_running_loop()
        try:
            first = await asyncio.wait_for(self._peek(conn), TIMEOUT_S)
        except (asyncio.TimeoutError, OSError):
            conn.close()
            return
        if not first:
            conn.close()
            return
        reader = asyncio.StreamReader(limit=HEAD_LIMIT * 4)
        proto = asyncio.StreamReaderProtocol(reader)
        tls = first == b"\x16"   # a TLS handshake starts with record type 22
        try:
            transport, _ = await loop.connect_accepted_socket(
                lambda: proto, conn, ssl=self.server_ctx if tls else None,
                ssl_handshake_timeout=TIMEOUT_S if tls else None)
        except (OSError, ssl.SSLError, asyncio.TimeoutError):
            conn.close()   # e.g. the phone hasn't accepted the certificate yet
            return
        writer = asyncio.StreamWriter(transport, proto, reader, loop)
        if tls:
            await self._proxy(reader, writer)
        else:
            await self._plain(reader, writer, peer)

    async def _proxy(self, reader, writer, head=b""):
        try:
            b_reader, b_writer = await asyncio.open_connection("127.0.0.1", self.backend_port, ssl=self.client_ctx)
        except OSError:
            writer.close()
            return
        if head:
            b_writer.write(head)
        await asyncio.gather(_pipe(reader, b_writer), _pipe(b_reader, writer))

    async def _plain(self, reader, writer, peer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), TIMEOUT_S)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
            writer.close()
            return
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        path = parts[1] if len(parts) > 1 and parts[1].startswith("/") else "/"
        if self.ca_bytes and path.split("?")[0] in CA_PATHS:
            await _respond(writer, "200 OK", self.ca_bytes, "application/x-x509-ca-cert",
                           'Content-Disposition: attachment; filename="RingTryOn-CA.crt"\r\n')
            return
        if self.local_plain and peer in ("127.0.0.1", "::1"):
            await self._proxy(reader, writer, head)
            return
        host = next((l.split(":", 1)[1].strip() for l in lines[1:] if l.lower().startswith("host:")), "")
        host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
        location = f"https://{host or 'localhost'}:{self.port}{path}"
        body = (f'<html><body>This page needs a secure connection: '
                f'<a href="{location}">{location}</a></body></html>').encode()
        await _respond(writer, "302 Found", body, "text/html", f"Location: {location}\r\n")


async def _respond(writer, status, body, content_type, extra=""):
    try:
        writer.write(f"HTTP/1.1 {status}\r\n{extra}Content-Type: {content_type}\r\n"
                     f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()


async def _pipe(reader, writer):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (OSError, ssl.SSLError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass
