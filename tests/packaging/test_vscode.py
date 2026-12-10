"""Check the VS Code Python handoff without configuring or compiling the project."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
NODE = os.environ.get('TORCHFEA_TEST_NODE') or shutil.which('node')
CMAKE = shutil.which('cmake')


@unittest.skipUnless(NODE and CMAKE, 'VS Code handoff tests require Node and CMake script mode')
class VSCodeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='torchfea vscode ')
        self.addCleanup(temporary.cleanup)
        self.m_root = Path(temporary.name).resolve()
        self.m_vscode = self.m_root / '.vscode'
        self.m_vscode.mkdir()
        shutil.copy2(ROOT / '.vscode/python.cmake', self.m_vscode / 'python.cmake')
        self.m_cache = self.m_root / 'build/vscode-python.cmake'
        self.m_selected = self.m_root / 'selected.txt'

    def select(self, p_name):
        python = self.m_root / p_name / 'python.exe'
        python.parent.mkdir(parents=True, exist_ok=True)
        python.touch()
        subprocess.run([NODE, str(ROOT / '.vscode/select_python.cjs'),
                        f'"{python}"', str(self.m_cache)], check=True, capture_output=True, text=True,
                       env=dict(os.environ, ELECTRON_RUN_AS_NODE='1'))
        return python.as_posix()

    def load_selection(self):
        script = self.m_root / 'read_selection.cmake'
        script.write_text(
            'set(Python3_EXECUTABLE "stale-interpreter" CACHE FILEPATH "" FORCE)\n'
            'include("${CMAKE_CURRENT_LIST_DIR}/.vscode/python.cmake")\n'
            'file(WRITE "${CMAKE_CURRENT_LIST_DIR}/selected.txt" "${Python3_EXECUTABLE}")\n',
            encoding='utf-8')
        return subprocess.run([CMAKE, '-P', str(script)], capture_output=True, text=True)

    def test_missing_selection_explains_extension_and_manual_task_requirements(self):
        result = self.load_selection()
        self.assertNotEqual(result.returncode, 0)
        message = ' '.join(result.stderr.split())
        self.assertIn('CMake Tools 1.24 or newer', message)
        self.assertIn('Tasks: Run Task', message)
        self.assertIn('TorchFEA: Select Python for CMake', message)
        self.assertNotIn('Not a file:', result.stderr)

    def test_quoted_unicode_path_and_cmake_bracket_characters_survive_handoff(self):
        expected = self.select('Python 环境 ]==]')
        result = self.load_selection()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.m_selected.read_text(encoding='utf-8'), expected)

    def test_changing_interpreter_overrides_cached_python(self):
        self.select('old environment')
        expected = self.select('new environment')
        result = self.load_selection()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.m_selected.read_text(encoding='utf-8'), expected)

    def test_settings_use_a_tracked_initial_cache_and_matching_task(self):
        settings = json.loads((ROOT / '.vscode/settings.json').read_text(encoding='utf-8'))
        tasks = json.loads((ROOT / '.vscode/tasks.json').read_text(encoding='utf-8'))['tasks']
        self.assertEqual(settings['cmake.cacheInit'], '${workspaceFolder}/.vscode/python.cmake')
        task = next(task for task in tasks if task['label'] == settings['cmake.preConfigureTask'])
        self.assertEqual(task['args'][-1], '${workspaceFolder}/build/vscode-python.cmake')


if __name__ == '__main__':
    unittest.main()
