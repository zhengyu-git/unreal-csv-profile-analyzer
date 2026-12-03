import ctypes
import sys
import traceback

from profile_i18n import tr


def launch() -> int:
    try:
        from app import main

        return main()
    except Exception:
        details = traceback.format_exc()
        ctypes.windll.user32.MessageBoxW(
            None,
            tr("ProfileAnalyzer 启动失败。若提示缺少依赖，请在程序目录运行 py -m pip install -r requirements.txt。\n\n{0}", details[-4000:]),
            tr("ProfileAnalyzer 启动失败"),
            0x10,
        )
        return 1


if __name__ == "__main__":
    sys.exit(launch())
