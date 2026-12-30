"""Local-only disarmed SITL comparison. No serial ports or flight commands."""
import pathlib
import subprocess
import tempfile
import time

from pymavlink import mavutil

root = pathlib.Path("artifacts/sitl-stable").resolve()


def run(fault):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = pathlib.Path(tmp)
        (path / "params.parm").write_text("FRAME_CLASS 1\nLOG_DISARMED 1\nAHRS_EKF_TYPE 3\nEK3_ENABLE 1\n")
        link = mavutil.mavlink_connection("udpin:127.0.0.1:0")
        port = link.port.getsockname()[1]
        with (path / "console.txt").open("w") as console:
            p = subprocess.Popen([str(root / "ArduCopter.exe"), "-M", "quad", "-s", "2",
                                  "--defaults", "params.parm", "--serial0", f"udpclient:127.0.0.1:{port}",
                                  "--serial1", "none", "--serial2", "none"],
                                 cwd=tmp, stdout=console, stderr=console)
            try:
                start = time.monotonic()
                sent = False
                while time.monotonic() - start < 100 and p.poll() is None:
                    m = link.recv_match(type=["HEARTBEAT", "ATTITUDE"], blocking=True, timeout=1)
                    if "PANIC:" in (path / "console.txt").read_text():
                        raise RuntimeError((path / "console.txt").read_text()[-500:])
                    if m is None:
                        continue
                    if m.get_type() == "HEARTBEAT":
                        link.mav.request_data_stream_send(1, 1, mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 5, 1)
                        continue
                    if fault == "drift" and m.time_boot_ms >= 55000:
                        offset = min(10, (m.time_boot_ms - 55000) * 0.0004)
                        link.mav.param_set_send(1, 1, b"SIM_GPS1_GLTCH_X", offset / 111320,
                                                mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
                    elif m.time_boot_ms >= 55000 and not sent:
                        link.mav.param_set_send(1, 1, b"SIM_GPS1_ENABLE", float(not fault),
                                                mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
                        sent = True
                        print("trigger", m.time_boot_ms, flush=True)
                    if m.time_boot_ms >= 90000:
                        break
                else:
                    raise RuntimeError((path / "console.txt").read_text()[-700:])
            finally:
                p.terminate()
                p.wait()
                link.close()
        import shutil
        target = root / ("drift.BIN" if fault == "drift" else "outage.BIN" if fault else "control.BIN")
        target = target.with_name("repeat-" + target.name)
        shutil.copyfile(next((path / "logs").glob("*.BIN")), target)
        print(target.name, target.stat().st_size)


if __name__ == "__main__":
    for outage in (False, True, "drift"):
        run(outage)

