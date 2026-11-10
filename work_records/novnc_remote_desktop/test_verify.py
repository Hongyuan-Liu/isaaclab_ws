"""离线验证部署检查器的失败条件；不启动服务或使用网络。"""

import importlib.util
import configparser
import io
import json
from pathlib import Path
import shlex
import subprocess
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).with_name("verify.py")


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODULE_PATH.exists():
            raise AssertionError("部署验证器 verify.py 尚未实现")
        spec = importlib.util.spec_from_file_location("novnc_verify", MODULE_PATH)
        cls.verify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.verify)

    def test_accepts_only_local_listeners(self):
        self.verify.check_listeners(
            "LISTEN 0 5 127.0.0.1:5901 0.0.0.0:*\n"
            "LISTEN 0 5 [::1]:5901 [::]:*\n"
            "LISTEN 0 100 127.0.0.1:6080 0.0.0.0:*\n"
        )

    def test_rejects_any_public_listener_even_with_local_listener(self):
        for address in ("0.0.0.0", "[::]", "*", "172.16.32.109"):
            with self.subTest(address=address), self.assertRaises(RuntimeError):
                self.verify.check_listeners(
                    "LISTEN 0 5 127.0.0.1:5901 0.0.0.0:*\n"
                    "LISTEN 0 5 127.0.0.1:6080 0.0.0.0:*\n"
                    f"LISTEN 0 5 {address}:6080 0.0.0.0:*\n"
                )

    def test_rejects_missing_listener(self):
        with self.assertRaises(RuntimeError):
            self.verify.check_listeners("LISTEN 0 5 127.0.0.1:6080 0.0.0.0:*\n")

    def test_rejects_x11_tcp_listener(self):
        with self.assertRaises(RuntimeError):
            self.verify.check_listeners(
                "LISTEN 0 5 127.0.0.1:5901 0.0.0.0:*\n"
                "LISTEN 0 5 127.0.0.1:6080 0.0.0.0:*\n"
                "LISTEN 0 5 0.0.0.0:6001 0.0.0.0:*\n"
            )

    @unittest.skipUnless(Path('/usr/share/perl5/TigerVNC/Config.pm').exists(), '需要本机 TigerVNC 包')
    def test_service_arguments_select_local_display_in_real_tigervnc_parser(self):
        config = configparser.ConfigParser(interpolation=None)
        config.read(MODULE_PATH.with_name('isaaclab-vnc.service'))
        arguments = shlex.split(config['Service']['ExecStart'])[1:]
        # 只调用官方参数解析器，不调用 getConfig/startVncServer，不读密码或创建会话。
        code = (
            'my $o = {wrapperMode => "tigervncserver", src => {}, vncServerExtraArgs => []};'
            'my $ok = TigerVNC::Config::parseCmdLine($o);'
            'print encode_json({ok => $ok, remote => $o->{remote}, display => $o->{displayNumber},'
            'localhost => $o->{localhost}, port => $o->{rfbport}, security => $o->{SecurityTypes},'
            'extra => $o->{vncServerExtraArgs}});'
        )
        result = json.loads(subprocess.check_output(
            ['perl', '-MJSON::PP', '-MTigerVNC::Config', '-e', code, '--', *arguments], text=True
        ))
        self.assertTrue(result['ok'])
        self.assertFalse(result['remote'], result)
        self.assertEqual(result['display'], '1')
        self.assertEqual(result['localhost'], 1)
        self.assertEqual(result['port'], '5901')
        self.assertEqual(result['security'], 'VncAuth')
        self.assertEqual(result['extra'], [])

    def test_requires_vnc_password(self):
        self.verify.check_security_types(io.BytesIO(b"\x01\x02"))
        for data in (b"\x01\x01", b"\x02\x01\x02", b"\x00", b"\x01"):
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                self.verify.check_security_types(io.BytesIO(data))

    def test_detects_truncated_protocol(self):
        with self.assertRaises(RuntimeError):
            self.verify.read_exact(io.BytesIO(b"RFB"), 12)

    def test_window_manager_accepts_nonzero_window_id(self):
        self.verify.check_window_manager("_NET_SUPPORTING_WM_CHECK(WINDOW): window id # 0x0400002\n")
        for output in ("no such atom", "window id # 0x0\n"):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                self.verify.check_window_manager(output)

    def test_websocket_must_forward_real_vnc_banner(self):
        header = (
            b"HTTP/1.1 101 Switching Protocols\r\n"
            b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n"
        )
        good_frame = b"\x82\x0cRFB 003.008\n"
        cases = (
            (header + good_frame, True),
            (header + b"\x02\x04RFB \x80\x08003.008\n", True),
            (b"HTTP/1.1 200 OK\r\n\r\n" + good_frame, False),
            (header.replace(b"s3pPLM", b"xxxxxx") + good_frame, False),
            (header + b"\x82\x0cNOT A SERVER", False),
            (header + b"\x82\x0cRFB", False),
        )
        for response, accepted in cases:
            with self.subTest(response=response):
                connection = mock.MagicMock()
                connection.__enter__.return_value = connection
                connection.makefile.return_value = io.BytesIO(response)
                with mock.patch.object(self.verify.socket, "create_connection", return_value=connection), \
                     mock.patch.object(self.verify.os, "urandom", return_value=b"the sample nonce"):
                    if accepted:
                        self.verify.check_websocket()
                    else:
                        with self.assertRaises(RuntimeError):
                            self.verify.check_websocket()


if __name__ == "__main__":
    unittest.main()
