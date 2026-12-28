"""Symbol and call-site extraction across languages (grammars from tree-sitter-language-pack)."""

import pytest

from repo_assist.ingest import code

CASES = {
    "server.go": (
        "package web\n\ntype Server struct {\n\taddr string\n}\n\n"
        "func (s *Server) Serve(port int) error {\n\treturn s.listen(port)\n}\n\n"
        "func NewServer() *Server {\n\treturn &Server{}\n}\n",
        {"Server": "type", "Server.Serve": "method", "NewServer": "function"},
        {("listen", "Server.Serve")},
    ),
    "Client.java": (
        "package a;\n\npublic class Client {\n  public Client() { init(); }\n"
        "  public Response send(Request r) {\n    return transport.handle(r);\n  }\n}\n",
        {"Client": "class", "Client.Client": "method", "Client.send": "method"},
        {("init", "Client.Client"), ("handle", "Client.send")},
    ),
    "lib.rs": (
        "pub struct Pool { size: usize }\n\nimpl Pool {\n    pub fn new(size: usize) -> Self {\n"
        "        Self::validate(size);\n        Pool { size }\n    }\n}\n\nfn helper() {}\n",
        {"Pool": "impl", "Pool.new": "method", "helper": "function"},
        {("validate", "Pool.new")},
    ),
    "pool.cpp": (
        "class Pool {\n public:\n  void drain();\n};\n\nvoid Pool::drain() {\n  release(42);\n}\n",
        {"Pool": "class", "Pool.drain": "function"},
        {("release", "Pool.drain")},
    ),
    "client.rb": (
        "module Http\n  class Client\n    def get(url)\n      request(:get, url)\n    end\n  end\nend\n",
        {"Http": "module", "Http.Client": "class", "Http.Client.get": "method"},
        {("request", "Http.Client.get")},
    ),
    "store.go": (
        "package web\n\ntype Cache[K any] struct{}\n\nfunc (c *Cache[K]) Get(key K) {\n\tc.lookup(key)\n}\n",
        {"Cache": "type", "Cache.Get": "method"},
        {("lookup", "Cache.Get")},
    ),
    "client.py": (
        "class Client:\n    def get(self):\n        return self.send()\n\n\ndef build():\n    return Client()\n",
        {"Client": "class", "Client.get": "method", "build": "function"},
        {("send", "Client.get"), ("Client", "build")},
    ),
    "client.js": (
        "class Client {\n  get() { this.send(); }\n  close = () => { stop(); };\n}\n"
        "Client.prototype.put = function () { store(); };\nexports.create = function () { return make(); };\n",
        {"Client": "class", "Client.get": "method", "Client.close": "method", "Client.put": "method",
         "create": "function"},
        {("send", "Client.get"), ("stop", "Client.close"), ("store", "Client.put"), ("make", "create")},
    ),
    "client.ts": (
        "export interface Options { limit: number }\nexport class Client {\n  private run = async () => { go(); };\n"
        "  get(): void { this.send(); }\n}\n",
        {"Options": "interface", "Client": "class", "Client.run": "method", "Client.get": "method"},
        {("go", "Client.run"), ("send", "Client.get")},
    ),
    "App.tsx": (
        "export const App = () => {\n  useThing();\n  return <Page />;\n};\n",
        {"App": "function"},
        {("useThing", "App")},
    ),
    "Client.kt": (
        "package a\n\ninterface Transport {\n    fun send()\n}\n\nclass Client {\n    fun get() {\n        transport.handle(1)\n    }\n}\n\n"
        "object Registry {\n    fun load() {\n        scan()\n    }\n}\n\nfun String.shout() {\n    upper()\n}\n",
        {"Transport": "interface", "Client": "class", "Client.get": "method", "Registry": "class",
         "Registry.load": "method", "String.shout": "method"},
        {("handle", "Client.get"), ("scan", "Registry.load"), ("upper", "String.shout")},
    ),
    "point.c": (
        "typedef struct {\n  int x;\n} Point;\n\nstruct Node {\n  int y;\n};\n\nstatic int *find(int a) {\n  return walk(a);\n}\n",
        {"Point": "type", "Node": "type", "find": "function"},
        {("walk", "find")},
    ),
    "Client.cs": (
        "namespace Web {\n  interface ITransport { void Send(); }\n  class Client {\n    public Client() { Init(); }\n"
        "    public void Get() { transport.Handle(); }\n  }\n}\n",
        {"Web.ITransport": "interface", "Web.Client": "class", "Web.Client.Client": "method", "Web.Client.Get": "method"},
        {("Init", "Web.Client.Client"), ("Handle", "Web.Client.Get")},
    ),
    "Client.php": (
        "<?php\nclass Client {\n  public function get() { $this->send(); }\n}\nenum Level: string {\n  case Low = 'low';\n}\n"
        "function build() { make(); }\n",
        {"Client": "class", "Client.get": "method", "Level": "enum", "build": "function"},
        {("send", "Client.get"), ("make", "build")},
    ),
    "Client.swift": (
        "protocol Transport {\n  func send()\n}\nclass Client {\n  init() { setup() }\n  func get() { transport.handle(1) }\n}\n"
        "extension Client {\n  func put() { store() }\n}\nenum Level { case low }\n",
        {"Transport": "interface", "Client": "class", "Client.init": "method", "Client.get": "method",
         "Client.put": "method", "Level": "enum"},
        {("setup", "Client.init"), ("handle", "Client.get"), ("store", "Client.put")},
    ),
    "Client.scala": (
        "class Client {\n  def get(): Unit = { send(1) }\n}\nobject Registry {\n  def load(): Unit = scan(2)\n}\ntrait Transport { def handle(): Unit }\n",
        {"Client": "class", "Client.get": "method", "Registry": "class", "Registry.load": "method", "Transport": "trait"},
        {("send", "Client.get"), ("scan", "Registry.load")},
    ),
}


def test_every_symbol_language_is_covered():
    """The README's language list is a claim; this keeps it true."""
    assert {code.language_for(path) for path in CASES} == set(code.SYMBOL_LANGUAGES)


@pytest.mark.parametrize("path", sorted(CASES))
def test_symbols_and_calls(path):
    source, expected_symbols, expected_calls = CASES[path]
    parsed = code.parse_file(path, source.encode())
    symbols = {s.qualified_name: s.kind for s in parsed.symbols}
    for name, kind in expected_symbols.items():
        assert symbols.get(name) == kind, (name, symbols)
    calls = {(c.callee, c.caller) for c in parsed.calls}
    assert expected_calls <= calls, calls
    for chunk in parsed.chunks:  # every chunk cites exact lines that exist in the file
        assert chunk.ref == f"{path}:{chunk.start_line}-{chunk.end_line}"
        assert 1 <= chunk.start_line <= chunk.end_line <= source.count("\n") + 1


def test_languages_without_a_spec_are_indexed_as_windows():
    source = "\n".join(f"local x{i} = {i}" for i in range(100)) + "\n"
    parsed = code.parse_file("init.lua", source.encode())
    assert parsed.symbols == []
    assert parsed.chunks and parsed.chunks[0].start_line == 1 and parsed.chunks[-1].end_line == 100


@pytest.mark.parametrize("path, indexable", [
    ("cmd/server/main.go", True),
    ("src/lib.rs", True),
    ("app/models/user.rb", True),
    ("scripts/build.lua", True),
    ("README.md", False),            # docs have their own chunker
    ("package.json", False),         # data/config: grep covers it
    (".github/workflows/ci.yml", False),
    ("server_test.go", False),       # tests: reachable via grep/read_file
    ("src/test/java/AppTest.java", False),
    ("vendor/github.com/x/y.go", False),
    ("assets/app.min.js", False),
])
def test_indexable_source(path, indexable):
    assert code.is_indexable_source(path) is indexable
