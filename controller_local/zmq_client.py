import zmq
import json
import time

class ZmqClient:
    def __init__(self, rep_addr="tcp://127.0.0.1:5557", sub_addr="tcp://127.0.0.1:5556"):
        self.ctx = zmq.Context.instance()

        self.rep = self.ctx.socket(zmq.REQ)
        self.rep.connect(rep_addr)

        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.connect(sub_addr)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"camera")

        self.poller = zmq.Poller()
        self.poller.register(self.sub, zmq.POLLIN)

    def call(self, op, data=None, timeout_s=5.0):
        self.rep.send_json({"op": op, "data": data or {}})
        if self.rep.poll(int(timeout_s * 1000)) == 0:
            raise TimeoutError(f"REP timeout op={op}")
        return self.rep.recv_json()

    def recv_frame(self, timeout_ms=50):
        socks = dict(self.poller.poll(timeout_ms))
        if self.sub not in socks:
            return None
        topic, meta_b, jpg_b = self.sub.recv_multipart()
        meta = json.loads(meta_b.decode("utf-8"))
        return meta, jpg_b
