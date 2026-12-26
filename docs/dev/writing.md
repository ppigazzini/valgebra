# Writing rules

These govern the shipped prose — this set, `README.md`, `CONTRIBUTING.md`,
`AGENTS.md`, the user guide under `docs/` — and the comments in the source. They
live here, in the set that ships, because a rule nobody can read is a rule nobody
can follow.

A second surface is untracked: the engineering contract, the operator prompt, the
milestone backlog, user-requested analyses. **Do not converge the two.** A
shipped page must not carry campaign history; an untracked note must not be the
only place a shipped fact lives. And a shipped file must not name that surface's
**location** — it is gitignored, so the reference dangles for every reader but
its author. `scripts/docs_lint.py` sweeps every tracked file for it, prose and
source alike, since a dangling reference costs a reader the same either way.

## The rules

**State the page contract first.** The shortest accurate sentence saying what the
page covers. A reader who is on the wrong page should learn it in one line.

**Say what a schema means as a set of values.** A combinator, a node, or an
annotation form may not appear without its denotation. "Works like some other
library" is not a denotation, and neither is a list of examples.

**Rest a claim on the theory, never on a package built on valgebra.** No page,
comment, docstring, test, changelog entry or commit message names such a package,
or takes its schemas, its studies or its figures as evidence. A gap or a defect
found while working on one is written as what it is here: the two sets, the
relation that stays `undecided` or the value admitted wrongly, and the result
that settles it, cited from [the theory page](theory.md). Its figure is measured
on a shape this tree holds. A reader can check a set and a theorem, and cannot
check what another package asked; and what that package needs is [no argument for
the algebra](schema-ir.md#arguments-for-the-carrier-change-and-why-each-fails).

Two kinds of library are named. One is compared with valgebra to say what
valgebra is, as pydantic is. The other is a test oracle, pydantic-core or
jsonschema, which judges an answer without going through the code under test.

`scripts/docs_lint.py` refuses the names, `BUILT_ON` there, over every page,
comment and docstring, and `tests/test_commit_messages.py` over every unreleased
message. Neither sees a claim that rests on such a package and leaves the name
out: that one is a reviewer's to refuse.

**Separate a verified fact from a valgebra decision.** "pydantic-core builds a
validator once and reuses it" is checkable against a checkout. "valgebra exposes
typing annotations as the primary notation" is a policy choice. Blur them and
nobody can tell what they are allowed to change.

**Describe a gap as a gap, never as a design.** Framing a hole as a decision is
what keeps it alive — nobody fixes a design. Say unimplemented, say what the
absence costs today, and say which kind it is: not yet built, or ruled out with a
reason.

**Never rationalize a defect into a convention.** The same rule one level down.
When you find yourself writing the sentence that makes the odd thing sound
intended, stop and check whether it is.

**Name the owner and the invariant, not just the mechanism.** Say which file and
symbol owns the behavior and what must stay true about it. "The pool holds the
literals" is accurate and useless; what a reader needs is that four index spaces
address that one pool, so a payload used against the wrong kind retrieves a real
object of the wrong kind. Write the sentence a reader needs before they delete
your line.

**Verify the claim against the tree; run it when it is behavioral.** Not "read
it carefully" — `grep -n` for the symbol, `python scripts/perf_gate.py --against
HEAD` for a count, `uv run --no-sync pytest -k` for a behavior. Claims that
took seconds to disprove have shipped in documentation sets.

**A claim about *meaning* is not behavioral, and running it does not check it.**
What a schema denotes is stated by the variant's doc comment in
`crates/valgebra-core/src/ir.rs`. A `Validator` probe shows what the walk does,
and the walk can agree with the denotation by accident — a node that refuses a
value because its carrier is wrong looks exactly like one that refuses it because
the structure is wrong. So:

| the claim is about | check it against |
|---|---|
| what a schema admits, in this build | a probe, a test |
| what a node *denotes* | the doc comment in `ir.rs` |
| whether a set is expressible at all | the node set, and [the schema IR page](schema-ir.md)'s admission test |

The failure this prevents has a shape: arguing from **behavior** or from **what
the implementation computes internally** to **what the algebra denotes**. A
REPL check cannot see a denotation, so a false claim of that shape survives
one.

**Never pin a number a gate computes.** The instruction budgets, a mutation
score, a test count, a line count. Quote the file or the gate that owns it.
`scripts/docs_lint.py` fails on a budget number copied into prose, because a
stale number is worse than an absent one: it tells a reader to hold the wrong
invariant.

**Never pin a list a gate owns, either.** The jobs in CI, the commands in the
local gate, the divergences from a differential oracle. A list that drifts by one
entry reads exactly like one that has not, and the lint cannot count. Name the
file that owns the list beside it.

**State the limit.** A page that omits its own boundary invites over-trust. Say
what the thing does *not* cover: a coverage floor cannot see a wrong answer; a
mutation score is a statement about one test command; a gate that could not run
has proven nothing.

**Show the command.** "It is faster" is not a claim; an instruction count with
the command that produced it is. A performance or behavior claim ships with what
produced it, so the next reader re-runs it instead of trusting you.

**No history in shipped prose.** "It used to be X", "this was fixed in Y", "we
tried Z" is out of date the day after it is written. The before-and-after belongs
in the commit message, which is the durable per-task record. A page states what
is true **now**.

`scripts/docs_lint.py` holds a narrow list of those words, `HISTORY`, over
every tracked page, every line comment in the sources `COMMENTED_SOURCES` names
and every docstring of the Python ones, and the comment fields of the baselines
`COMMENTED_BASELINES` names, all three in that script. A comment ages exactly
as a page does and is read by fewer people, which is why it is in the sweep. The
list is narrow on purpose: `no longer` states a rule a reader applies to a run
-- a baseline entry that is no longer a survivor fails -- and a sweep refusing
it would be one nobody could keep. The changelog is a record of releases and is
exempt, as are the files that spell the words to forbid them: this page, the
lint and its test, which `HISTORY_EXEMPT` in `scripts/docs_lint.py` names.

A measurement is the exception, and only as a rule: where a number explains why
the code has its shape — the walk mode's discriminant order in
[the type design page](type-design.md) — write it as the rule a reader applies
now, and let the number be the evidence.

**One example beats three paragraphs**, and **pair every prohibition with an
alternative.** "Do not pin the budget" leaves a reader stuck; "do not pin the
budget — name `scripts/perf_budget.json`, which owns it" does not.

**An example runs as written and reads clean.** Every fenced `python` block on
a tracked page runs with its own imports (`scripts/run_doc_examples.py`), and
is read by ty, mypy, pyright and ruff at the newest supported release
(`scripts/check_doc_examples.py`), because a reader copies it into a project
that runs them. A diagnostic that *is* the example -- the wrong argument a page
shows refused, a forward reference the frontend does not resolve, a validator
inside `list[...]` -- is a row of that script's ledger with its reason, never
an ignore comment in the block: a reader copies the block and not the reason,
and an ignore written for one checker is noise to the other three.

**A diagram is a `mermaid` block, never an image.** It is text the page carries,
which the site and GitHub draw alike and grep reads, where an image stops tracking
what it pictured and no lint reads it. A diagram shows which part reads or decides
what, never a number, and each node names a function, a form or a set the text
beside it states. On a published page it sets no colors of its own: the site draws
it in its palette, light or dark. Parse it with Mermaid 11, the major version the
site loads, before it lands, since a block that does not parse is drawn as an
error box and the build passes it.

**Cut anything that does not help implement or verify.** Background a reader
could get from the typing spec belongs in [the references page](references.md) as
a link. Length is not thoroughness; it is where rot hides. This binds a generated
page exactly as it binds a hand-written one: add no section that exists to look
complete — a summary restating the section above it, a recap of what a gate
prints, a next-steps list nobody asked for.

**The nav is the one list of the site's pages.** `mkdocs.yml`'s `nav` orders
them, and no page keeps a table of them: the sidebar and `llms.txt` are the
index. The manifest's sections repeat the nav in its order, which
`scripts/docs_lint.py` holds, the build fails on a page the nav leaves out, and
`scripts/run_doc_examples.py` finds every page by glob, so a page added to the
nav needs no other edit. The developer set, which GitHub renders and nothing
publishes, is listed by `docs/dev/README.md` in the order to read it.

**A link says what the reader finds there.** Its text is the page's topic, or
the heading its anchor names: "[the decision page](decision.md)",
"[where new work goes](architecture.md#where-new-work-goes)", never the file
name, which the target already carries. `scripts/docs_lint.py` refuses a page's
file name as link text. A published page links a developer page by its GitHub
address, and a file read off the tree, the README on PyPI, links the site.

## Hot and cold

These pages do not age alike, and treating them the same is why they rot. A page
is **hot** when it describes code that moves, **cold** when what it describes
barely does.

**Change hot code, fix its page in the same commit.** A doc is wrong from the
moment the code lands, and nobody knows which claim broke better than the person
who broke it.

| Page | Temperature |
|---|---|
| [The architecture map](../../ARCHITECTURE.md) | cold — a map with no claim of its own: a claim that lands there belongs on the page owning its zone |
| [The architecture page](architecture.md) | hot — every production source file is a row of its zone table, so a file added or moved is an edit there |
| [The schema IR page](schema-ir.md) | hot — a node added here is an edit there |
| [The decision page](decision.md) | hot — the decided fragment grows |
| [The frontend page](frontend.md) | hot — every new annotation form lands here |
| [The walk page](walk.md) | hot — where soundness is decided |
| [The errors page](errors.md) | warm — the codes are API and move slowly |
| [The type design page](type-design.md) | warm — a type added without a row makes the page wrong |
| [The tooling and CI page](tooling-ci.md) | hot — a gate added here is a page edit there |
| [The testing page](testing.md) | warm |
| [The releasing page](releasing.md) | warm — a change to the release workflow's inputs makes the page wrong |
| [The theory page](theory.md) | warm — a theorem does not expire, and every `HELD-BY` name is held to a test that can be renamed |
| [The references page](references.md) | cold |
| this page | cold |
| [The glossary](glossary.md) | warm — every entry names an owner, and a rename dates it |

Cold does not mean unowned. It means the claim outlives a release, so when it
*is* wrong it has usually been wrong for a long time.

## Code comments

Same rules, plus these. Rust states more in the types than most languages can — a
slice carries its length, a `Result` carries its error set — so a comment that
restates the signature earns nothing. What it must carry is what the type cannot.

**Imperative mood, leading with a verb.** "Return the set of…", not "This
function returns…".

**Write only the constraint the code cannot show.** Never restate the next line.
Never say where the change came from or why it is right — that is the commit
message's job, and it is noise the moment the commit merges.

**Name the invariant, and what breaks without it.** "Build the index once" says
nothing; "keyed by the address of each record's own buffer, so a copied validator
never inherits another's index" survives a refactor.

**Give a denotation where a node has one.** A `Schema` variant's comment says
which set of values it admits. That is the comment the whole design rests
on and it is not optional.

**Keep the integer-semantics comments.** Where a line relies on saturation or on
a checked operation, that note is the whole reason it looks the way it does.

**No history, no meta.** Not "was a bool", not "changed in the type campaign",
not "the following block does". A comment describes the code as it is, to someone
who has never seen it.

## Citing a paper

**Cite a result by its label and its place.** `[Cas23, (22)]`,
`[FCB08, Lem. 6.5]`, `[Cas23, §4.4, fn. 15]`: a label from the table on
[works cited by label](theory.md#works-cited-by-label), then a locator -- `(n)` for
an equation or a rule tag as printed, `§`, `Def.`, `Thm.`, `Lem.`, `Prop.`,
`Cor.`, `Rem.`, `Fig.`, `Alg.`, `App.` or `fn.`, and `p.` or `l.` after one of
those. Neither stands alone: a bare `Lemma 4.7` leaves a reader to guess whose,
and a bare `[Cas23]` is a link rustdoc cannot resolve. The label is not a link,
because the table is the one place a work's identifier is written.

**Every item that implements a result cites it.** A function, type or module
whose correctness is a numbered result of a work in the table carries the
citation of each result it implements, and a line that takes a distinct step of
a result carries it in the `//` comment above: the guard of a formula and its
branches, one disjunct, one rule of an algorithm. A line that applies its
item's own result again carries nothing. An item that departs from the result
cites it and names the departure beside it; one that refuses an input the
theory excludes cites what excludes it. Cite the work the table says owns the
surface, and a second one only for a step the first does not state. The
citation is written with the code, in the commit that writes the code: the
ledger below reads a citation once it is there, and no check can tell that one
is missing.

**Put it after the summary, at the clause it supports.** Directly after the
clause and before its punctuation; two results behind two clauses are two
citations. It never opens a comment or a paragraph, because the summary says
what the item does, and never stands before a colon, because
`[Cas23, (12)]: meet` is a Markdown link definition, which rustdoc and the
site's renderer delete. A summary carries one only when the result is what it
is about.

**The theory page names the item.** Under the claim citing the result, an
`IMPLEMENTED-BY:` line beside the claim's `HELD-BY:` line names each item that
implements it -- `decision/records.rs::phi`, `decision/records.rs::Slot::below`,
or a module alone -- and the claim cites in its own paragraph every result an
item it names cites. So the page says which code rests on which result, and a
reader auditing either starts from the other.

`tests/test_citation_ledger.py` holds the form, the place and the table over
every tracked file of the kinds its `SCOPE` names, less the ones its `_UNREAD`
gives a reason for. Where the papers are at hand, it holds each number to a
statement the paper prints. It holds the two lists alike: every item a line
names cites what its claim cites, every citing item is named, and every claim
citing a result has its line.

## The gate, and what it cannot see

```bash
python scripts/docs_lint.py
```

It reads every tracked Markdown file with every rule, and every tracked file for
a reference into the untracked surface, a history word or a package built on
valgebra in a comment, and a British spelling, and fails on the mechanical half
of documentation rot: a dead internal link, a named path that does not exist, a
reference into the untracked surface, a gate's number quoted in prose, and a
hand-written index that disagrees with the tree in either direction, among
others. The script's own docstring holds every rule — a second copy here would
drift.

A path `.gitignore` names is exempt from the second rule, because the repository
decided not to carry it and a page naming one is usually documenting the tool
that writes it. **The exemption is asked of git rather than of the filesystem**,
so the answer is the same on a fresh clone and on a machine that has run that
tool: a check whose verdict changes with local build output is measuring the
machine rather than the tree.

That exemption is also what makes the third rule necessary. The untracked working
area is gitignored, so every reference into it would be exempt from the path
check by design; the rule that sweeps for it by name is what covers the class the
exemption creates.

**Three classes stay out of its reach, and they are the common ones:**

- a real symbol attributed to the **wrong file**;
- a list with the wrong **count or order** — the jobs in CI, the commands in the
  local gate. Each lints perfectly clean;
- a behavior or flag described as absent from a build that has it.

### It cannot tell you a sentence is false

That is the whole point of this section. A page can link cleanly, name only real
paths, quote no budget — and still describe code replaced three commits ago, or
frame an unbuilt capability as a design decision. Neither is mechanically
detectable.

The gate buys the mechanical half so review can spend its attention on the half
that needs a reader. Prefer the claim that stays true: name the owner and the
invariant, name the file that owns the number, and say what the thing does not
cover.
