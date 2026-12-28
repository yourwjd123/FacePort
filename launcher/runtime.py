"""Loopback service owned by the FacePort tray application."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import ctypes
import os
import sys
import threading


def main():
    if sys.version_info[:2] != (3, 12) or not __debug__:
        raise RuntimeError('FacePort 需要启用断言的 Python 3.12。')
    if sys.stdin is None or sys.stdout is None:
        raise RuntimeError('请双击 FacePort.exe 启动工作台。')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.chdir(root)
    from integrity25 import check_resources
    check_resources()
    import workbench as app

    import msvcrt
    from subprocess import STD_INPUT_HANDLE
    # The tray's private input pipe stays attached to sys.stdin in this
    # process only. An inherited synchronous ReadFile can otherwise block
    # the next pythonw.exe in CRT initialization until the tray is closed.
    with open(os.devnull, 'rb') as null, ThreadingHTTPServer(('127.0.0.1', 0), app.Handler) as server:
        handle=ctypes.c_void_p(msvcrt.get_osfhandle(null.fileno()))
        if not ctypes.windll.kernel32.SetStdHandle(STD_INPUT_HANDLE,handle):
            raise ctypes.WinError()
        app.host = '127.0.0.1:' + str(server.server_port)
        app.url = 'http://' + app.host
        app.projects.sweep(app.engine.ROOT)

        def watch_parent():
            try:
                # Both normal shutdown and a lost launcher close the private pipe.
                sys.stdin.readline()
            finally:
                # Never interrupt a pending save/export or start a new job on exit.
                app.lock.acquire()
                server.shutdown()

        if '--probe' in sys.argv:
            if ctypes.windll.kernel32.GetConsoleWindow() or Path(sys.executable).name.lower() != 'pythonw.exe':
                raise RuntimeError('控制台或解释器类型不符合要求。')
            print('WORKER', os.getpid(), flush=True)
        print('READY', server.server_port, flush=True)
        threading.Thread(target=watch_parent, daemon=True).start()
        server.serve_forever(poll_interval=.15)
        # watch_parent has acquired the job lock. No save or export can race the sweep.
        app.close_model()


if __name__ == '__main__':
    main()
