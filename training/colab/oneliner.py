"""Print a single-line exec() wrapper for a script so it can be typed into a Colab cell
without the editor's auto-indent mangling it."""
import base64, sys, zlib
src = open(sys.argv[1], encoding='utf-8').read().encode()
b = base64.b64encode(zlib.compress(src, 9)).decode()
print(f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{b}')).decode())")
