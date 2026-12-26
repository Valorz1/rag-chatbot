"""Frontend checks run with Node: the page script parses, and citation linking
skips code and array indexing. Skipped when Node is not installed."""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")


def extract(name):
    m = re.search(rf"^( +)function {name}\(.*?^\1\}}$", HTML, re.S | re.M)
    assert m, f"function {name} not found in index.html"
    return m.group(0)


def run_node(code):
    return subprocess.run([NODE, "-e", code], capture_output=True, text=True, timeout=30)


@unittest.skipUnless(NODE, "node not installed")
class Frontend(unittest.TestCase):
    def test_page_script_has_no_syntax_errors(self):
        script = HTML.split("<script>")[1].split("</script>")[0]
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(script)
        try:
            r = subprocess.run([NODE, "--check", f.name], capture_output=True, text=True, timeout=30)
        finally:
            Path(f.name).unlink()
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_citations(self):
        cases = {
            "prose": "<p>Transformers use attention [1].</p>",
            "stacked": "<p>Claim [1][2].</p>",
            "inline_code": "<p>Use <code>tensor[1]</code> here [1].</p>",
            "block_code": '<pre><code class="language-py">x = a[1]\ny = [1]\n</code></pre>',
            "indexing": "<p>Read tensor[1] directly.</p>",
            "unknown": "<p>Claim [7].</p>",
        }
        code = (
            extract("escapeHtml") + "\n" + extract("applyCitations") + "\n"
            "const map = {1: 1, 2: 3};\n"
            "const refs = {1: {file: 'doc.txt'}, 3: {file: 'Turing test', url: 'https://en.wikipedia.org/wiki/Turing_test'}};\n"
            f"const cases = {json.dumps(cases)};\n"
            "const out = {}; for (const k in cases) out[k] = applyCitations(cases[k], map, refs);\n"
            "console.log(JSON.stringify(out));"
        )
        r = run_node(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)

        self.assertIn('<sup class="cite"><a href="#ref-1"', out["prose"])
        self.assertIn('href="#ref-1"', out["stacked"])
        self.assertIn('href="https://en.wikipedia.org/wiki/Turing_test"', out["stacked"])
        # Code and indexing stay exactly as they were.
        self.assertIn("<code>tensor[1]</code>", out["inline_code"])
        self.assertEqual(out["inline_code"].count("<sup"), 1)
        self.assertEqual(out["block_code"], cases["block_code"])
        self.assertEqual(out["indexing"], cases["indexing"])
        self.assertEqual(out["unknown"], cases["unknown"])


if __name__ == "__main__":
    unittest.main()
