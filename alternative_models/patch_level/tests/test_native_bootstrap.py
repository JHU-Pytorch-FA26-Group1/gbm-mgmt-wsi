"""Bootstrap behavior with stand-in imports/package manager; never calls real apt."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1]/'bootstrap_native.sh'


class NativeRuntime(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root/'bin'
        self.bin.mkdir()
        self.record = self.root/'receipt'
        self.env = dict(os.environ, PATH=str(self.bin)+':'+os.environ['PATH'],
                        NATIVE_FIXTURE=str(self.root))
        self.fake('python-probe', '''#!/usr/bin/env bash
cat >/dev/null
if [ "${ALWAYS_FAIL:-0}" = 1 ]; then echo 'ImportError: libxcb.so.1'; exit 1; fi
if [ ! -f "$NATIVE_FIXTURE/installed" ]; then echo 'ImportError: libxcb.so.1'; exit 1; fi
echo 'Native imports passed'
''')
        self.fake('apt-get', '''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$NATIVE_FIXTURE/apt-calls"
if [ "${APT_FAIL:-0}" = 1 ]; then echo 'repository unavailable'; exit 1; fi
case " $* " in *' install '*) touch "$NATIVE_FIXTURE/installed";; esac
''')
        self.fake('id', '#!/usr/bin/env bash\necho "${FIXTURE_UID:-0}"\n')
        self.fake('dpkg-query', '#!/usr/bin/env bash\nprintf "libxcb1\\tfixture-version\\n"\n')

    def fake(self, name, content):
        path = self.bin/name
        path.write_text(content)
        path.chmod(0o755)

    def invoke(self, **overrides):
        return subprocess.run(['bash', str(SCRIPT),str(self.bin/'python-probe'),str(self.record)],
                              env=dict(self.env, **overrides),capture_output=True,text=True)

    def test_missing_library_installs_and_rechecks_then_records_versions(self):
        result = self.invoke()
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        calls=(self.root/'apt-calls').read_text()
        self.assertIn(' update',calls)
        self.assertIn(' install ',calls)
        self.assertIn('libxcb1',calls)
        self.assertNotIn('pip',calls)
        self.assertTrue((self.record/'native-imports.ok').exists())
        self.assertIn('fixture-version',(self.record/'native-packages.tsv').read_text())
        self.assertIn('libxcb.so.1',(self.record/'native-before.log').read_text())

    def test_healthy_container_does_not_install_anything(self):
        (self.root/'installed').touch()
        result = self.invoke()
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertFalse((self.root/'apt-calls').exists())

    def test_persistent_import_error_never_writes_success(self):
        result=self.invoke(ALWAYS_FAIL='1')
        self.assertNotEqual(result.returncode,0)
        self.assertFalse((self.record/'native-imports.ok').exists())
        self.assertIn('smoke and full CV will not start',result.stdout)

    def test_package_install_failure_is_visible_and_stops(self):
        result=self.invoke(APT_FAIL='1')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('repository unavailable',result.stdout)
        self.assertFalse((self.record/'native-imports.ok').exists())

    def test_non_root_container_stops_without_attempting_install(self):
        result=self.invoke(FIXTURE_UID='1000')
        self.assertNotEqual(result.returncode,0)
        self.assertFalse((self.root/'apt-calls').exists())


if __name__=='__main__':
    unittest.main()
