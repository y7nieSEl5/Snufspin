"""Install the experimental module into an isolated git archive of the physics crate."""
from pathlib import Path
import sys

src = Path(sys.argv[1]) / "src"
main = src / "main.rs"
ode = src / "two_arc_ode.rs"
entry = "fn main() -> Result<()> {"
text = main.read_text()
if "two_arc_ode::rally::run" not in text:
    assert text.count(entry) == 1
    main.write_text(text.replace(entry, entry + """
    if std::env::args().nth(1).as_deref() == Some("rally") {
        return two_arc_ode::rally::run();
    }"""))
    # Only the joint rescue arm opts into two well-spaced rebound samples.
    text = ode.read_text()
    start = "fn new(case: &Case) -> Result<Self, &'static str> {"
    assert text.count(start) == text.count("outgoing.len() < 4") == 1
    text = text.replace(start, start + """
        Self::with_minimum(case, 4)
    }
    fn with_minimum(case: &Case, minimum: usize) -> Result<Self, &'static str> {""")
    ode.write_text(text.replace("outgoing.len() < 4", "outgoing.len() < minimum")
                   + '\n#[path = "rally.rs"] pub(crate) mod rally;\n')
(src / "rally.rs").write_bytes(Path(__file__).with_name("rally.rs").read_bytes())
