// Persist VS Code's selected interpreter for CMake without invoking a shell.
// tasks.json keeps execPath then workspaceFolder as its first two variables:
// Python's interpreter command reads the workspace from that task context.
const fs = require("node:fs");
const path = require("node:path");

const [selectedPython, cacheFile] = process.argv.slice(2);
const python = selectedPython?.replace(/^"(.*)"$/, "$1");
if (!python || !path.isAbsolute(python) || !fs.existsSync(python) || !cacheFile) {
    console.error("Select a Python interpreter with Python: Select Interpreter before configuring CMake.");
    console.error(`Received interpreter: ${JSON.stringify(selectedPython ?? "")}`);
    console.error(`Cache destination: ${JSON.stringify(cacheFile ?? "")}`);
    process.exit(1);
}

// Python's command can quote paths containing spaces. CMake bracket arguments
// retain the resulting path literally, including Windows drive letters.
const cmakePython = python.split(path.sep).join("/");
let equals = "==";
while (cmakePython.includes(`]${equals}]`)) {
    equals += "=";
}
fs.mkdirSync(path.dirname(cacheFile), { recursive: true });
fs.writeFileSync(cacheFile,
    "# Generated from VS Code's selected Python.\n" +
    `set(Python3_EXECUTABLE [${equals}[${cmakePython}]${equals}] ` +
    'CACHE FILEPATH "Python selected in VS Code" FORCE)\n',
    "utf8");
console.log(`CMake Python: ${python}`);
