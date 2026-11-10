"""隔离测试用户服务管理，不启动/停止宿主服务。"""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).parent.resolve()
MANAGER = ROOT / 'tools/novnc.sh'


class ManagementTests(unittest.TestCase):
    def run_manager(self, action, failed_vnc=False, start_fails=False, inactive_novnc=False,
                    bus_denied=False):
        self.assertTrue(MANAGER.exists(), '管理入口尚未实现')
        harness = r'''
set -Eeuo pipefail
source "$1"
systemctl() {
    case "$*" in
        '--user show-environment') return "$bus_denied" ;;
        '--user is-failed --quiet isaaclab-vnc.service') [[ $failed_vnc == 1 ]] ;;
        '--user is-failed --quiet isaaclab-novnc.service') return 4 ;;
        '--user reset-failed isaaclab-vnc.service') echo RESET_VNC ;;
        '--user reset-failed isaaclab-novnc.service') return 1 ;;
        '--user start isaaclab-vnc.service isaaclab-novnc.service')
            echo START
            return "$start_fails" ;;
        '--user stop isaaclab-novnc.service isaaclab-vnc.service') echo STOP ;;
        '--user is-active isaaclab-vnc.service') echo active ;;
        '--user is-active isaaclab-novnc.service')
            if [[ $inactive_novnc == 1 ]]; then echo inactive; return 3; fi
            echo active ;;
        *) echo "Unexpected systemctl: $*" >&2; return 99 ;;
    esac
}
journalctl() { echo LOGS; }
check_desktop() { echo CHECK_PASSED; }
main "$2"
'''
        flags = (
            f'failed_vnc={int(failed_vnc)}\nstart_fails={int(start_fails)}\n'
            f'inactive_novnc={int(inactive_novnc)}\nbus_denied={int(bus_denied)}\n'
        )
        return subprocess.run(['bash', '-c', flags + harness, 'test', str(MANAGER), action],
                              capture_output=True, text=True)

    def test_start_verifies_both_services_without_stopping_existing_desktop(self):
        result = self.run_manager('start', failed_vnc=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('RESET_VNC\nSTART\nCHECK_PASSED', result.stdout)
        self.assertNotIn('STOP', result.stdout)

    def test_stop_closes_both_services(self):
        result = self.run_manager('stop')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('STOP', result.stdout)
        self.assertNotIn('START', result.stdout)

    def test_restart_stops_before_starting(self):
        result = self.run_manager('restart')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(result.stdout.index('STOP'), result.stdout.index('START'))

    def test_start_failure_does_not_claim_ready_or_stop_existing_session(self):
        result = self.run_manager('start', start_fails=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('CHECK_PASSED', result.stdout)
        self.assertNotIn('STOP', result.stdout)
        self.assertIn('LOGS', result.stdout)

    def test_status_requires_both_services_active(self):
        result = self.run_manager('status', inactive_novnc=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('inactive', result.stdout)

    def test_help_and_connection_do_not_require_service_access(self):
        for action in ('help', 'connection'):
            result = self.run_manager(action, bus_denied=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn('START', result.stdout)
            self.assertNotIn('STOP', result.stdout)

    def test_unknown_action_returns_error(self):
        result = self.run_manager('typo')
        self.assertEqual(result.returncode, 2)

    def test_bus_denial_prevents_service_mutation(self):
        result = self.run_manager('start', bus_denied=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('START', result.stdout)
        self.assertNotIn('STOP', result.stdout)
        self.assertIn('普通 SSH', result.stderr)

    def test_install_tools_creates_executable_manager_without_changing_source(self):
        installer = ROOT / 'install_tools.sh'
        self.assertTrue(installer.exists(), '工具复制入口尚未实现')
        with tempfile.TemporaryDirectory(prefix='novnc-tools-test-') as folder:
            target = Path(folder) / 'folder with spaces' / 'noVNC'
            for _ in range(2):
                result = subprocess.run(['bash', str(installer), str(target)], text=True,
                                        capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            installed = target / 'novnc.sh'
            self.assertEqual(installed.read_bytes(), MANAGER.read_bytes())
            self.assertTrue(installed.stat().st_mode & 0o100)
            result = subprocess.run(['bash', str(installed), 'connection'], text=True,
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('-p 24022', result.stdout)
            self.assertIn('view_only=0', result.stdout)
            self.assertEqual({path.name for path in target.iterdir()}, {'novnc.sh', 'README.md'})


if __name__ == '__main__':
    unittest.main()
