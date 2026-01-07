import time
import math
import io
from PIL import Image
import numpy as np

from zmq_client import ZmqClient

def main():
    cli = ZmqClient()

    # Expect: {"ok": true, ...}
    r = cli.call("ping")
    print("[local] ping:", r)

    # Turn on streaming at 5 FPS
    r = cli.call("set_stream", {"fps": 5, "jpeg_quality": 80})
    print("[local] set_stream:", r)

    # Reset episode (randomized poses)
    r = cli.call("reset_episode", {"seed": int(time.time()) % 100000})
    if not r.get("ok"):
        print("[local] reset failed:", r)
        return
    print("[local] reset:", r)

    # Trivial controller for pipeline validation:
    # - drive forward for 2s, then stop
    # (replace later with vision-based controller)
    t0 = time.time()
    last_cmd = 0.0

    latest_meta = None

    while True:
        # Read frames (optional)
        out = cli.recv_frame(timeout_ms=50)
        if out is not None:
            meta, jpg = out
            latest_meta = meta
            # decode just to prove the bytes are valid
            img = Image.open(io.BytesIO(jpg))
            arr = np.array(img)
            # you can add your vision here
            # print occasional status
            if int(meta.get("t_sim", 0) * 10) % 10 == 0:
                print(f"[local] frame ep={meta.get('episode_id')} t_sim={meta.get('t_sim'):.2f} shape={arr.shape}")

        # Check metrics occasionally
        if time.time() - last_cmd > 0.1:
            last_cmd = time.time()
            elapsed = time.time() - t0
            if elapsed < 2.0:
                v, w = 0.6, 0.0
            else:
                v, w = 0.0, 0.0

            cli.call("set_cmd", {"lin_vel": v, "ang_vel": w}, timeout_s=2.0)

            m = cli.call("get_metrics", timeout_s=2.0)
            if m.get("ok") and m["metrics"].get("done"):
                print("[local] done:", m["metrics"])
                break

        # Safety stop (wall time)
        if time.time() - t0 > 10.0:
            print("[local] stopping (wall timeout)")
            cli.call("stop", timeout_s=2.0)
            break

if __name__ == "__main__":
    main()
