"""在隔离的 Bash 中检查实际启动片段；替代 systemctl，不操作真实服务。"""

from pathlib import Path
import subprocess
import unittest


class StartupTests(unittest.TestCase):
    def run_startup(self, failed_vnc=False, enable_fails=False, reload_fails=False):
        script = Path(__file__).with_name('install.sh').read_text()
        begin = script.index('systemctl --user daemon-reload\n')
        end = script.index("printf '%s\\n' '等待桌面就绪", begin)
        # 模拟本次的状态：noVNC 单元已卸载；VNC 可能仍处于 failed。
        harness = r'''
set -Eeuo pipefail
units=(isaaclab-vnc.service isaaclab-novnc.service)
stop_failed_services() { echo CLEANUP; }
systemctl() {
    case "$*" in
        '--user daemon-reload') return "$reload_fails" ;;
        '--user is-failed --quiet isaaclab-vnc.service')
            [[ $failed_vnc == 1 ]] ;;
        '--user is-failed --quiet isaaclab-novnc.service') return 4 ;;
        '--user reset-failed isaaclab-vnc.service')
            [[ $failed_vnc == 1 ]] || return 1
            echo RESET_VNC ;;
        '--user reset-failed isaaclab-novnc.service'|\
        '--user reset-failed isaaclab-vnc.service isaaclab-novnc.service')
            echo 'Unit isaaclab-novnc.service not loaded.' >&2
            return 1 ;;
        '--user enable --now isaaclab-vnc.service isaaclab-novnc.service')
            echo ENABLE
            return "$enable_fails" ;;
        *) echo "Unexpected systemctl arguments: $*" >&2; return 99 ;;
    esac
}
'''
        settings = (
            f'failed_vnc={int(failed_vnc)}\n'
            f'enable_fails={int(enable_fails)}\n'
            f'reload_fails={int(reload_fails)}\n'
        )
        return subprocess.run(
            ['bash', '-c', settings + harness + script[begin:end] + '\necho CONTINUED\n'],
            text=True, capture_output=True,
        )

    def test_unloaded_unit_does_not_prevent_startup(self):
        result = self.run_startup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ENABLE\nCONTINUED', result.stdout)
        self.assertNotIn('RESET_VNC', result.stdout)

    def test_resets_failed_vnc_without_resetting_unloaded_novnc(self):
        result = self.run_startup(failed_vnc=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('RESET_VNC\nENABLE\nCONTINUED', result.stdout)

    def test_real_start_failure_still_stops_services(self):
        result = self.run_startup(enable_fails=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ENABLE\nCLEANUP', result.stdout)
        self.assertNotIn('CONTINUED', result.stdout)

    def test_reload_failure_does_not_attempt_start(self):
        result = self.run_startup(reload_fails=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('ENABLE', result.stdout)


if __name__ == '__main__':
    unittest.main()
