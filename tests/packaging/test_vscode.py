"""Check the VS Code Python handoff without configuring or compiling the project."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv


ROOT = Path(__file__).resolve().parents[2]
CMAKE = shutil.which('cmake')


@unittest.skipUnless(CMAKE, 'VS Code handoff tests require CMake script mode')
class VSCodeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='torchfea vscode ')
        self.addCleanup(temporary.cleanup)
        self.m_root = Path(temporary.name).resolve()
        self.m_vscode = self.m_root / '.vscode'
        self.m_vscode.mkdir()
        shutil.copy2(ROOT / '.vscode/python.cmake', self.m_vscode / 'python.cmake')
        shutil.copy2(ROOT / '.vscode/select_python.cmake', self.m_vscode / 'select_python.cmake')
        self.m_cache = self.m_root / 'build/vscode-python.cmake'
        self.m_selected = self.m_root / 'selected.txt'

    def select(self, p_name):
        environment = self.m_root / p_name
        venv.create(environment, with_pip=False)
        python = environment / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
        tasks = json.loads((ROOT / '.vscode/tasks.json').read_text(encoding='utf-8'))['tasks']
        task = next(task for task in tasks if task['label'] == 'TorchFEA: Select Python for CMake')
        arguments = [argument.replace('${workspaceFolder}', str(self.m_root)).replace(
            '${command:python.interpreterPath}', f'"{python}"') for argument in task['args']]
        result = subprocess.run([CMAKE, *arguments], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('CMake Python:', result.stdout)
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
        self.assertEqual(task['command'], '${config:cmake.cmakePath}')
        self.assertIn('-DTORCHFEA_PYTHON_CACHE:FILEPATH=${workspaceFolder}/build/vscode-python.cmake', task['args'])
        self.assertEqual(task['args'][-1], '${workspaceFolder}/.vscode/select_python.cmake')


if __name__ == '__main__':
    unittest.main()
