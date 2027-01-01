# The membership walk

`crates/valgebra-py/src/check/walk.rs` decides whether a value belongs to a
schema's set. It is where soundness is decided, and it is the file to read first
when an accept looks wrong.

## One walk, two input paths, and its modes

There is **one** `member` function, parameterized by mode rather than a fast one
and an explaining one side by side. Two walks drift, and the defect that follows
is an answer that depends on which of them ran. Below it, a reading that would
cost one mode what the other needs has a reader per mode -- a list of scalars
(`list_explained`), a tuple of one kind (`homogeneous_tuple_explained`), a
record's undeclared keys (`undeclared_explained`) -- and each pair is a second
walk in small. What holds a pair to one verdict is a test, not the
construction: the `decide` harness in `check/walk/interpreter.rs` runs each
case in both modes and asserts they agree, with a violation for a refusal and
none for an admission, and `tests/test_equivalence.py` draws schemas and values
for the same assertion.

It runs over a `Value`, which is either a borrowed Python object or a borrowed
parsed JSON value. That is what keeps the object path and the in-place JSON path
membership-equivalent by construction rather than by a test that compares them.

**Only `is_valid_json` takes the in-place path.** `validate_json` and `load`
parse the document into Python objects and then run the *object* walk over them,
because both hand back something a caller reads — `load` the value itself, and
`validate_json` a report whose `value` summaries are reprs of Python objects. So
a `Value::Json` is never explained: the explaining arms of the JSON walk are
unreachable by construction, and a document reaches the same codes with the same
`loc` a Python value reaches, which is what
[the error model page](../guides/error-model.md) promises. The in-place path exists for
the question whose answer is no object, the one that answers a `bool`. It builds
the object `json.loads` would give only for a node that reads one -- an instance
or attribute check, a refinement's constraint, a literal beside an array, an
object or an integer past a machine word -- and only where no reading of the
parsed value settles it first. A literal beside any other scalar is compared where
the value lies (`parsed_literal_matches`). A bound is asked of a parsed number that fits
a machine word or a double and of a parsed text in the same way (`parsed_bounds_hold`):
order bounds with their operands, length bounds with the text's count of code points,
which is the length of the `str` it loads to, and one pattern with the text. A length
bound on an array or an object compares nothing: an array's items and an
object's distinct keys are counted where they lie
([below](#a-narrow-object-is-covered-where-it-lies)). A step, a bound whose operand is
no exact number, and a predicate are asked of the object.

**A streaming check is refused.** Reading the document with jiter's pull
parser instead of its tree saves at most the tree's construction and drop, and
nothing where a node reads its value again -- a union reads it per branch, a
meet per member, a complement and a refinement after their inner schema. A
stream is read once, so it cannot be a `Value`: it would be the second walk this
page refuses, and it answers differently from the tree on documents the tests
hold. `next_skip` does not check UTF-8 in a value the schema never reads
(`test_invalid_utf8_in_an_unread_value_is_not_a_document`); every jiter
iterator call starts a fresh nesting budget where the tree counts from the root
(`test_the_nesting_limit_counts_from_the_root`); and a predicate would run on
values of a document that turns out malformed, or on a key the document repeats
(`test_a_predicate_sees_only_what_a_parsed_document_holds`). The three are in
`tests/test_json.py`, and each passes because the check reads a finished parse.

`WalkMode` names what the walk is for:

| Mode | Reports |
|---|---|
| `Fast` | membership only: no violation or path built, every composite short-circuits; storage a reading needs for itself is allocated where the reading says why |
| `Explain` | a violation for each independent failure — every field, element and entry |
| `ExplainLimited` | the same, up to `WalkState::limit()` violations: a composite stops once its report holds that many, each report a prefix of the full one |
| `ExplainFailFast` | the first violation only |
| `Settle` | membership only, for a complement's inner walk: a stop answers `true` with its code in the stop cell, read in Kleene's strong logic |

Five modes, and the type says five: the four a caller asks for, and `Settle`,
which only a complement's inner walk runs in. The pair of independent booleans
the explaining modes and `Fast` replace would admit a combination -- fail-fast
without explaining -- that means nothing, and the type leaves it unnameable. The
limited report is a mode of its own rather than the full one with a count read
beside it, so the full report reads no count: read at every failing child, the
count cost a refused list of ten thousand integers an instruction an element,
its loop laid out around the read. The discriminants are ordered so the
predicates the walk asks per node are each a single comparison, and a test pins
them over every variant — that order is load-bearing and measured, not cosmetic
([the type design page](type-design.md)).

## The comparison-raises policy

Membership reads a value through Python operations that can raise: `__eq__` for a
literal, a rich comparison for a bound, `isinstance` for a class, `getattr` for
an attribute, `%` for a multiple-of (the operand's `__rmod__` where the value's
type does not know it), `__len__` for a length.

**One rule across every such site: a value whose comparison, instance check or
attribute access raises an ordinary exception is a non-member.** A value that
cannot answer "are you in this set?" is not in it. This matches pydantic-core.

The one carve-out is a **user predicate**, whose raised error surfaces as a
distinct `predicate_error` rather than folding, so a buggy predicate is visible
instead of silently rejecting everything.

A predicate's answer is the truth of what it returns, and a computation still to
run has none: a coroutine, a generator or a `Future` is true whatever it goes on to
say, so the walk stops there with `predicate_error` (`has_still_to_run` in
`check/walk/scalar.rs`). An awaitable whose class defines `__bool__` or `__len__`
does answer, and so does an iterator that is no generator: `open` in a predicate's
place says that the path opens. What was returned is neither run, closed nor
awaited, since it may be the caller's, and since the interpreter's own warning about
a coroutine nobody awaited is the one word `is_valid` leaves on the cause.

## The one error never folded

A **fatal interpreter signal** is not an answer to "are you in this set?" — the
interpreter is unwinding. `is_fatal` classifies it as two disjoint cases:

- a base exception that is not an ordinary exception: `KeyboardInterrupt`,
  `SystemExit`, `GeneratorExit`;
- `MemoryError` and `RecursionError`, which **are** ordinary exceptions, so the
  base-exception test alone misses them, and which mean the interpreter cannot
  continue.

The first such signal is recorded; the walk then short-circuits — every later
`member` call returns at once — and the entry point re-raises it. A `Cell` mirror
of "has a signal been seen" is read per node with a plain load, so the fast path
does not take a `RefCell` borrow on every step.

**Every site that catches a Python error asks the classifier before it answers.**
A membership probe folds through `fold`; a reading whose failure has a safe side
-- a type's slot, a key's field name, a copy of a value -- takes that side and
records a fatal signal through `record_if_fatal`. A key's `__eq__` or a
metaclass runs caller code exactly as a predicate does, and a signal raised
there is re-raised the same way.

**A message is such a reading.** Explaining a failure renders the value, the
constant a literal names, the bound or step a value missed, a key the path
names by its repr, and a class's name, and each of those runs caller code.
`summarize_in` and `class_label_in` in `check/violation.rs` are the walk's two
ways to render one: an ordinary exception reads as `<unrepresentable>`, and a
fatal signal is recorded for the entry point to raise. The `summarize` and
`class_label` in `errors.rs` are the same reading for the build and `repr`,
where no walk runs: they return the signal rather than record it.

Each disjunct needs its own test case: a mutation collapsing the classifier to
one of them is invisible to a corpus that only raises `KeyboardInterrupt`.

## A stop is not a non-member

Five refusals say the *walk* stopped rather than that the value is outside a
set: the depth bound (`member`'s level, and the reference trail in
`check_ref`), a value inside itself (`check_ref`), a value that moved while it
was read (`mutated`, and the record's deciding pass where it answers a move
before the explaining pass names it), a predicate that raised, and a
`recursive` placeholder met before its builder returned (`unresolved`), whose
definition does not exist yet. Each
answers `false` outside a complement, as a non-member does, and each also
records its code in a second cell beside the fatal one (`record_stop`), in
every mode. Unlike a fatal signal a stop does not unwind the walk: a union
branch beside it may still decide the value.

`check_complement` reads its inner walk in Kleene's strong logic, where a stop
is the third value. The inner walk runs in `WalkMode::Settle`, the fast mode
under another name, and in it a stop answers `true` (`stopped`) with its code in
the cell. A conjunction then reads past a stop under the short circuit it
already takes on a refusal, so a part that refuses decides it whatever order
the parts are read in, and one that holds only stops answers `true` with a
code: the third value. A union reads each branch with the cell cleared
(`settled_union`): the first branch that admits with no stop answers and the
stops beside it are dropped, and with none the branches' stop is the answer.
The complement admits on its inner walk's refusal, refuses on a member, and
refuses with the code on a stop, which it puts back so a complement above
reads it too. A settling walk takes an answer from the memo where it has as
much of each bound left as the kept walk used (`Answer::answers`), and a stop only
where a settling walk kept it (`Kept::settled`): a stop any other walk kept was
met by a walk that ended its scan there, where reading past it may find a part
that decides, and a settling walk read past every stop it met. Its stop answers
a settling walk with no more room on either count, as the walk that kept it
ended -- `true`, with the stop -- since a walk with less room stops at least
where that one did. Taking none, past its bound a complement over a definition
two members share walks each pair once per path, doubling with each level above
the stop; `assert_a_settling_walk_costs_what_a_deciding_walk_does` in
`memo_tests.rs` holds it to the deciding walk's count.

**Every stop answers through `stopped`.** One that answered `false` in a
settling walk would read as a decided refusal, and the complement over it would
admit the value; `a_complement_reads_its_inner_walk_in_kleenes_strong_logic`
in the corpus holds each site. A move is the one stop that ends its scan as a
refusal does: `record_move` counts it, and the complement refuses whatever the
rest decided, since the value it read is not the one it holds. A move is what a
scan's count read again finds changed; a record's field read by name that finds
its key gone is a missing key, not a move, so a predicate that pops a sibling
field leaves the record refusing with `missing_key` and its complement
admitting.

Two clauses of a map reading one entry are read by the first that answers, a
stop included, rather than as a union. Their order is the schema's canonical
order, not the value's, so the answer stays a function of the value, and a stop
there refuses a value a later clause would admit cleanly: a refusal, never an
admission. Read as the union is, the clause check would no longer inline
into the scan that reads every entry through it, and a map of one clause,
every `dict[K, V]`, would pay a call an entry for a case it never meets.

**Both modes stop at the same level.** A shortcut that answers for a level the
walk would open asks whether the level is free first (`room_to_descend`), so a
deciding walk and an explaining one refuse at one depth. The literal-union
table is such a shortcut, in `literal_union` and in `literal_list_matches`
alike, and it answers for the union's branches, so it asks for the branch's
level too: the list's reader, which the union's level is not open for yet,
asks for both (`room_for`, of the `levels` its plan holds: a pattern opens two, its
own and its `str`'s). A list whose union of literals sits at the
bound, its branches one level past it, is refused by `is_valid` and `validate`
alike, as the scan refuses it, though the union's table would ask nothing. A shortcut that cannot open the level declines to the walk rather
than refusing: `scalar_member`, the type test a union's scalar branch and a
record's scalar field are asked, answers nothing where no level is free, and a
mapping of scalars declines to the scan there (`scalar_map_matches`), so
`member` refuses there and records the stop. Refused as `false`, the scalar
would read as a decided refusal, and a complement over it would admit the
value.

## What runs a predicate is asked last

A predicate is a caller's Python, so the walk asks one only where no set beside
it has settled the value.

A union and a meet denote one set in any order, so the order is the schema's to
choose, and `impl Ord for Schema` puts every member that asks a predicate of the
value (`Schema::asks_a_predicate`) after every member that asks none, a
reference among them. `Constraint` declares `Predicate` last for the same
reason. A deciding walk stops at the first member that settles the value, so it
calls Python only where none did.

**A meet asks a predicate only of a value its other members admit.**
`check_intersection` skips a member asking one once a member before it has
refused the value, in the explaining modes too, where the meet otherwise reads
past a failure inside the value to collect every member's. The rule would read
the parts the refusing member was there to guarantee, and a raise there is a
stop naming the rule where the record named a missing key. A refinement is the
meet of its constraints and keeps the same rule: past a failure
`constraints_hold` reads the constraints before the first predicate and no
other.

**The order reads the value, not its parts.** `asks_a_predicate` reads the last
member of each list on its way down, which the order makes exact, and stops at a
part of the value and at a reference. So a rule on an element, or behind a
definition, is asked where its container or its reference stands, and a
refinement's base comes before its constraints whatever the base runs. Reading
the whole tree below each member would cost every comparison of a sort the size
of its schemas.

`a_meet_asks_its_predicate_only_of_a_value_the_rest_admits`,
`a_meet_asks_its_predicate_after_every_other_member`,
`a_refinement_asks_its_predicate_only_of_a_value_the_rest_admits` and
`a_union_asks_its_predicate_only_where_no_other_branch_admits` in the corpus hold
the walk, and `the_order_puts_what_asks_a_predicate_last` in `laws.rs` holds the
order.

## The union reports the closest branch

When no branch of a union matches, dumping every branch's errors buries the one
the value was closest to. The walk instead reports the branch that **descended
furthest** into the value before failing, measured as the path depth, past the
union's own location, of the branch's **first** failure -- the first violation
its walk records -- with a tie keeping the earliest branch so the choice is
deterministic. When no branch makes progress — every branch a flat type mismatch
— it falls back to one union error.

**How far is counted only between two branches that went past the location.** A
first failure whose path is longer than the union's location goes at least one
level past it, since a key's `Entered` mark follows the key, so a union with one
such branch reads no path and moves that branch into its report, as it moves the
branch it keeps for stopping. Counted, or copied, at every union, a refusal under
a union at each of its levels -- `int | list[T]` refused at the depth bound --
would read its path once a level, the square of its depth.

**The union is decided before it is explained.** `explain_union` decides every
branch before it explains any -- each branch one test decides ahead of the rest
(`explain_past_one_test`), and every other after
(`refused_branches`), none of them twice (`Asked`), since a class may answer
`isinstance` with code of its own
(`test_a_report_asks_a_class_its_instances_as_often_as_before_it_walks`) -- a
record branch by its own deciding pass, which keeps where it stopped, and any
other on the fast path -- and a value one of them admits returns with no branch
explained. A fatal signal a branch raises while they are decided unwinds the
walk before any is explained. A tagged union's record that its tag names is
decided before the rest (`named_record_decided`), so a member costs `validate`
the tag and one record, as it costs `is_valid`, rather than each record before
its own and a table of their refusals; a record it refuses is kept in its place,
decided once (`an_explained_tagged_union_decides_the_named_record_first`).
Explaining a branch renders the value, which runs its `__repr__`, so deciding
first is what keeps a member from running one -- and a repr raising
`MemoryError` from making `validate` raise for a member. What it costs a refused
value is one fast walk of each branch that is not a record, beside the
explaining one; a record branch's deciding pass is the one it takes in any case.
Each branch is asked what it answers without a walk first, and where one branch
is left to walk, deciding it first protects no other branch, so it is explained
once: decided and then explained, a union over a recursive branch, `int |
list[T]`, would walk the levels below every level it explained, and a refused
chain would cost the square of its depth
(`a_union_explains_a_lone_walked_branch_once`). That one branch is decided by the walk
that explains it (`Refused::Alone`). Any other has refused the value already, so where
the second walk admits it the value has answered two ways, and the branch reports
`mutated_during_validation` as a record's explaining pass does
(`a_value_a_union_refused_is_not_admitted_by_the_walk_that_explains_it`).

**A branch left alone answers for the union.** A value lies outside every atom of
another kind than its own, so the test of its kind, or of its class, refuses every
branch of `T | None` but one, and the value is in the union where it is in that
branch. `explain_past_one_test` walks it once, in the caller's mode, as a field of
the type `T` is walked, and enters nothing a report needs unless it refuses. It
does so only where the branch's failure is the one the union reports
(`tells_its_own_failure`): any for a value that is no dict, but a failure where the
union stands, which the union names itself, and for a dict the one record of a
union that holds no meet, whose tags say nothing. A refusal is the branch's where
it lies inside the value or says the walk stopped, and the union's label otherwise
(`refused_alone`).
`a_branch_left_alone_answers_where_its_failure_is_the_unions` holds which unions
are read so, and each report is the one the search among the branches makes.

**A branch the walk could not answer for keeps its own report.** A branch whose
first failure says the *walk* stopped -- `recursion_limit`, `recursion_loop`,
`mutated_during_validation`, `predicate_error` or `unresolved_recursion`, the
codes `walk_declined` names -- fails at the union's own location too, so the
progress rule would fold it into the union error and drop the one sentence that
says what to do about it. Where no branch makes progress, the first such branch is reported in place
of the summary. The search reads at most `CLOSEST_BRANCH_PROBE_LIMIT` branches;
past it a branch is only decided, so a union that wide reports the closest of
the branches it read, or the summary, or the record the value's tag names.

**A branch whose failure no report reads is not explained.** A scalar kind, a
literal, and any branch whose kind refuses the value before its constraints or
contents are read fail at the union's own location with a mismatch, and such a
failure reaches a report only as the union's label. `decided_quietly` settles
those branches without explaining them, so a refused value builds no violation
for them and runs no `__repr__` the report would discard. It holds each level
the branch's own walk would enter, so at the depth bound the branch is
explained and reports the bound, which a report does read.

A bound fails at the union's own location as well, so a refinement of a scalar
kind by order bounds, lengths, steps and patterns is such a branch, and so are
the complement and the meet of tests of this kind (`is_one_test`): a value eight
patterns refuse is summarized once, for the union, where each branch explained
would summarize it and name its pattern a second time. A predicate is not decided
so, since it would be called before a record that admits the value, and neither is a
refinement of any other base, whose walk asks the base again. A meet holding any other member is decided
by its first class alone, as below, so no member that runs a caller's code is
asked twice. `a_branch_decided_quietly_fails_where_its_union_does` holds each
answer to the branch's own walk, and each refusal to the value itself and to a
mismatch.

**A branch that is walked to be decided is explained only where the union does not
tell of it.** A branch built of tests of the value itself (`fails_where_it_stands`) --
scalar kinds, literals, classes, their refinements by any constraint, complements,
and unions and meets of these -- fails where the union stands, so what its report
would hold is the union's label, unless its walk stopped: a predicate that raised, a
depth bound. The stop cell tells the two apart, cleared before the deciding walk and
read after it, so a predicate that refuses is called once, no violation is built and
dropped for it, and one that raises is explained and named. The branch is read
to `CLOSEST_BRANCH_PROBE_LIMIT` parts, and past them it is explained as any other.

**A predicate a branch asks of the value itself is asked once** (`ruled`), whatever the
branch is a refinement or a meet of. A refinement is its base narrowed by its
constraints [JV20, §3.2], and the order puts what asks a predicate last, so where one
refuses, everything before it has admitted the value: the failure is that refusal, where
the union stands, and the deciding walk already knows it. The union's label tells it, and
where the value's tag names the branch the report is written from the predicate
(`refused_by_predicate`), with neither it nor the container it guards read again. It
is one walk's own answer carried to its report and not a memo: nothing is kept past the
union. A union inside a meet of the branch, and a definition a reference names, are walked
as before. `a_rule_over_a_container_is_asked_once_by_a_refused_union` counts the calls.
A dict keeps every refused branch, since the report reads off them which may hold its
tags, and one the union tells of is explained only where a tag names it.

A class is such a branch: its walk is one `isinstance`, which `decided_quietly`
asks in its place. So is a class met with the attributes it declares -- a
dataclass -- whose class refuses the value, because the meet stops at a member
that refuses the value itself; but only where the class's metaclass is `type`.
The meet's walk asks the class again where it admits, and `isinstance` against
a class `type` made reads nothing of a value it admits, where another
metaclass's `__instancecheck__` is code that would then run twice.

**One record branch is explained.** A record's walk is two passes already, one
that decides and one that explains, resuming where the first stopped, and its
failure lies inside the value, where a report does read it. `explain_union`
asks each record branch's deciding pass beside the other branches, and explains
one of them. Where the value's tag names a branch it is that one
(`read_the_tags`, in `walk/tags.rs`): a key every record of the union pins to constants or to the
words of a pattern, whose entry in the value one branch alone holds. Every other
branch refuses that entry whatever the rest of the value is, so no change that keeps the tag makes the value a
member of it. It is read off the members once the union has refused, since a
`TaggedPlan` stands only for three records or more with no other branch beside
them, and a member pays nothing for it. A key one record leaves free names none:
the value may be meant for the record that reads it as anything. A rule over the
record named refuses at the union's own location, and counts as having got to its
tag, so it is reported as a refusal at a field is, where a branch no tag names is
folded into the union's summary.
`a_union_reports_the_record_the_tag_names` and
`a_key_that_tells_no_record_apart_names_none` hold the two sides.

**A union's records are those its branches' dicts are in** (`Records`). A rule or a
meet over a record is a record branch, since every value of `R & P` is one of `R`
(`in_its_records`), and a tag met with its type is a tag (`pinned_to`). A definition is
its body, a union inside the union is its members, and a definition met inside its own
body adds nothing, so a union written as unions of its records, named or recursive,
under a rule or in a meet, reports what it does written flat, which
`test_a_union_inside_another_reports_as_the_one_they_are` draws. The branch named reads
the tag again among its own members. `pydantic` flattens a tagged union inside another,
and reads a definition's tags, the same way. One report unfolds `DEFINITIONS_UNFOLDED`
definitions, and a branch past them may hold any dict.

**Each branch is asked what it keeps at the key** (`Keeps`), its projection there
[Cas23, (14)]. A record keeps the constants it pins, `None` among them: it is a set of
one value as a literal is. A mapping, a keyed map that names
no field, pins no key and keeps at each the values of the clauses that claim it, so
`dict[str, int]` refuses a tag that is a text. It is asked by the kinds of its clauses
alone (`by_its_kind`), so reading a tag calls no predicate and walks no container; where
a kind does not answer, the mapping may hold the entry, and it is explained beside the
branch the tag names. A record that pins no key and has clauses, `{"v": int, str: int}`,
tells a key it does not name the same way where its clauses refuse the entry, and
otherwise tells nothing.

A meet lies in each of its members, so it keeps no more at a key than any of them does:
the first that refuses the entry refuses it for the meet, and what that one keeps is what
the report names. `dict[str, int] & dict[str, Any]` refuses a text as `dict[str, int]`
does, in either order. Where a member is records that each pin a key, those alone are
asked: a mapping beside them can refuse a key that is no tag of the meet, and the
report would name a branch by it. `a_meet_tells_what_one_of_its_members_refuses` and
`a_meet_is_told_by_its_records_before_its_mappings` hold the two readings.

A branch that is one record or mapping, as most are, is asked where it stands in the
union, and a meet of mappings with one record that pins a key is told as that record.
Only the sets another branch lies in are listed, and the constants refused at a key are
gathered once no branch is found to hold it. A closed record that pins no key leaves
every key free, so where one stands before any record with a tag, no key is looked up.
`a_tag_is_looked_up_only_where_a_record_may_be_told` holds these readings, whose reports
are those of the general one.

**A tag no record holds is the report.** The least field type a union of records
keeps at a key is the union of its records' fields there [Cas23, (14)], so a union
whose records all pin a key is inside the record that holds the key under all
their constants, and a value outside that record is refused whatever its other
fields hold. `read_the_tags` reports it as that record does: one failure at the
key naming every constant, and every value a mapping keeps there, or `missing_key` where
the value leaves out a key every branch requires. A record's own report would hold the
value to fields its tag does not ask for. `pydantic-core`'s tagged union reports one
error naming its tags, and `msgspec` one at the tag. Every such key is reported, and a
key that names a branch is read before any of them. The union is inside the joined record only where every
branch that may hold the dict is in records: beside one that may hold a dict outside them, as a
complement may, the tag may be that branch's, and the report is chosen
as with no tag. A branch refused by its kind alone, as `None` or a list refuses a
dict, holds no tag and changes nothing. `a_key_no_record_holds_is_the_report` and
`a_tag_is_read_through_what_stands_for_records` hold it,
and `test_a_tag_no_record_holds_is_the_whole_report` draws unions and asks the decider
that each is below its joined record, whose report the union's is.
`test_a_meet_of_mappings_tells_the_tags_none_of_its_dicts_holds` draws meets of mappings
beside tagged records and asks the decider whether any dict of the union holds the entry:
the tag is the whole report exactly where none does.

With no tag to read it is the one whose deciding pass admitted the most before refusing --
fields, in the order the plan reads them, or entries where the record is read
by scanning its entries -- then one that refused inside a structured field's
value before one that refused at a field, the earliest on a tie
(`chosen_record`, `Decided::progress`). Explaining every branch would walk
every field of each, a branch refused at its tag walking its recursive child
all the same, so a refused chain of a union of records would double per level.
The chosen branch's report then stands beside the other
branches' by the progress rule above. A fatal signal raised while one branch is
explained stops the explaining of the rest, as it stops every later walk.
`a_refused_union_reports_what_its_chosen_branch_reports_alone` in
`check/walk/interpreter.rs` holds the report to the chosen branch's own, and
`a_union_explains_the_record_branch_that_got_furthest` and
`a_branch_read_by_its_entries_ranks_by_how_far_it_got` the choice, by keys and
by entries.

**A record read among alternatives reads its fields cheapest first.** A record
holds where every field does, so the order its fields are read in changes no
answer, and it is what a refusal costs: the walk stops at the first field that
refuses, and every field read before it was read for nothing. A record a union
chooses among refuses every value another branch takes, and so does one under a
complement, under a clause of a map that has more than one, or anywhere below
one of them; the index marks those records (`order_alternatives`). The record
plan holds the order such a record's deciding pass reads its fields in
(`RecordPlan::ahead`, where `RecordPlan::ordered` is set): the fields decided by
their own value (a scalar, a literal, a union of them), then the others by the
node count of their schema, smallest first, and last the ones that reach a
reference, whose one node is a whole definition; each group keeps the declared
order. Both input paths read it, each field once, and its reader is inlined
always (`fields_hold_in_order`): the profile-guided build trains no union of
records and leaves the call out of line, where the values drawn for six corpus
schemas whose records are read among alternatives read 1.6% to 5.0% more
instructions. In a record that reads another field before its references and
holds no tag (a required field decided by its own value), the keys of the
required references are asked for first (`RecordPlan::asked_first`), wherever
the walk keeps no count of how far it got: a value without one is refused before
any field is read, which is what tells apart most of the records of a JSON
Schema's `oneOf`. A tag is read first and refuses a value without its key for
the same lookup, so a record holding one asks for nothing first.

Every other record refuses only a value the whole schema refuses, and reads its
declared order after its early fields (`RecordPlan::ahead`): each field decided
by its own value and declared after one that is not, such as a tag `type` sorted
after a recursive `left`, which the declared loop reads again. Read in the
declared order alone, a value the tag refuses would walk the whole child first.
A record whose cheapest order is the declared one has no order of its own, and
one that declares its tags first has no early fields; each reads the declared
loop alone. The order and the early fields are one slice of the plan, the fields
read ahead of the declared loop, and the flag that tells the two apart is read
only where the slice holds a position, so a record reading neither tests one
length before its loop: tested for the flag as well, a list of records reads
0.56% more instructions (`--binding-record-list`). The declared loop walks the
fields themselves: a slice chosen between them and nothing hides their length
from it and reads 0.85% more. A refusal in the plan's order or among the early
fields read no declared prefix, so the explaining pass starts at the first
field; a refusal in the declared loop resumes where it stopped, and the report
keeps the declared order. How far a refusal got counts the fields read before
it, in the order they were read
(`a_record_read_among_alternatives_reads_its_smaller_fields_first`,
`a_record_read_among_alternatives_asks_first_for_the_keys_it_reads_last`,
`a_record_reads_its_own_order_only_among_alternatives`).

**Each branch is walked in the caller's mode.** The choice reads the first
failure only, which a walk stopped there has measured, so under fail-fast a
branch is walked to its first failure and no further: the report costs a
fail-fast walk of each branch, not the size of the value it refuses. The full
report walks every branch whole and chooses the same branch, so the one
violation fail-fast reports is the one the full report leads with.
`explain_union` in `check/walk.rs` owns both. Choosing by the deepest failure
anywhere in a branch would need every branch walked whole in every mode, and a
fail-fast report would then cost the size of the value.

A predicate is asked again wherever the walk reads a value twice, and the walk
keeps no memo over its answers: what it keeps is the answer of a definition at a
value ([below](#a-definition-is-walked-once-at-a-value)), and the predicates the
definition reaches are asked once with it. An explaining walk reads each branch a refused
union has to walk twice -- once to decide whether any branch admits the value,
once to explain it, unless the union's own error tells what the first found -- and a
union left with one branch to walk once. It reads
twice a keyed map that fails: a record read by its keys re-reads the field its
deciding pass stopped at and everything beneath it, and none of its fields
where an undeclared key refused it, a map read by a scan re-reads every entry
up to the refused one (`resume` in `Decided` is `None` there), and either walks
a clause once more against an undeclared key it does not cover, to report it. A
keyed map
that is a union's branch takes the second read only where the union refuses the
value, since its explaining pass waits for that. A predicate
is user code, so each occurrence the walk reads is a call. The refinements page states the count a caller sees; a predicate
that must run once per value is memoized on the caller's side, where the key is
the caller's to choose.

## What is precomputed, and what correctness may not depend on

Seven per-validator indexes -- `ValidatorIndex` in
`crates/valgebra-py/src/check/index.rs` -- are built once on first use, six keyed
by the address of a node's own buffer and the seventh by a definition's place in
its table:

- declared-field lookups and interned keys per record;
- interned attribute names per attribute record;
- value sets for unions whose members are all literals or patterns that list
  their words, one for the integers, one for the texts and one for the floats,
  with the addresses of the pooled constants behind them;
- the record each constant names, for unions of at least three records that
  each, or the record each narrows, require one key pinned to `int`, `float` or
  `str` constants, or to the words a pattern lists, no two records sharing one,
  with the addresses of the pooled `str` and `int` constants (`TaggedPlan`; two
  records read in turn cost less than the tag read twice, and so do three told
  apart by `float`s alone, which no address finds);
- compiled patterns per pattern constraint;
- the memo's plan: the unions, meets and clause lists two of whose members reach
  a definition in common, and which definitions hand a value to another
  (`MemoPlan` in `check/memo.rs`);
- what each leaf a list holds, or the walk meets by itself (`LeafIndex`), answers
  for each exact builtin type, and each definition read as a tree of scalars
  (`LeafPlan` and `TreePlan`,
  [below](#a-leaf-is-decided-by-a-values-type-and-number)), beside a mark on
  each list of a tagged union (`ListPlan`).

Beside them stands one table the walk fills as it refuses, the text each union and
each pattern refuses by (`RefusalTexts`, [the errors page](errors.md)). No answer
reads it.

**A pattern's program answers one question**, whether a whole text is in its
language (`check/pattern.rs`). It is built from the parsed pattern for that
question alone: any text at an end, the `(?s:.*)` a search is spelled with, is
an end left open rather than a loop the engine runs, together with what may be
empty beside it; no group is recorded; and the engine scans for no literal ahead
of itself, which pays on long texts only. A pattern whose language is every text
reads none, and one class repeated between two counts, the commonest pattern of
real schemas, is a table of its ASCII bytes read no further than the most it
holds, with the engine asked only of a character past ASCII and only where the
class holds one. A pattern that lists its words, as `^(?:red|green)$` does, is a
hash table of them, and an exact `str` or a subclass is looked up by its text.
The tree is the one the deciders read (`parsed_pattern` in the core's
`pattern.rs`), so a class is one set to both. The words are read off it
(`words_listed` in the core's
`descr/regular.rs`), where they are written in eight bytes for each byte of the
pattern's text (`LISTED_PER_BYTE`): every alternation of words is, and
`[a-z]{4}` is not. A search for an anchored list, `(?s:.*)(?:^(red|green)$)(?s:.*)`,
lists the same words, since what may be empty ahead of a `^` is empty there.
`regex-syntax`'s own literal extractor would give them too, looking through its
whole sequence again for each branch, so ten thousand words take it 155 ms
against 0.6. `a_program_matches_the_language_its_pattern_is_written_as` holds
every program to the anchored pattern `regex` compiles, over 9,261 patterns. A
pattern open at both ends that may read no character, `(?-u:\B)|é`, is searched
for its leftmost match (`Plain::Leftmost`): the engine asked only whether one
exists stops at an empty match between two bytes of a character, drops it, and
loses the one that begins before it.
Every program reads a text in time linear in its length: `regex` guarantees it
of the engine's every search, and the table reads a byte at most once. So a text
a pattern refuses at its last character costs what one it admits does, where
`re` backtracks
(`test_a_pattern_re_backtracks_on_is_matched_in_time_linear_in_the_text`). On
the profiled CPython 3.15 wheel the instruction gate's `pattern` shape, a list
of strings under `[0-9a-f]{8}`, reads 45.65% fewer instructions than through the
engine, and a pattern the engine answers pays one test more.

A thread that finds another building them waits **detached** from the
interpreter. The build interns strings, and on a free-threaded interpreter that
can wait on a lock and let a stop-the-world pause begin, which a waiter still
attached would never reach. Once built, the read is the same load either way.

**A verdict never depends on one being present.** A node absent from an index
falls back to building the map, scanning the branches, or reading the pattern's
program by its text -- which only the relation oracle's walk meets, over schemas
no validator built an index for (`matches_unindexed`). A query looks a text up
once, among the programs the live validators hold (`program`), and compiles it
where none does. A schema a query builds is made of its validators' own
patterns, so it compiles none of them: `str` met with eleven patterns, each in
or complemented, is 2,048 schemas over eleven programs. An oracle that walked
nothing touches no thread-local when it goes (`walked`). The literal-union plan
answers for an exact int, str or float, for `None` and for a boolean either way, and
for any other object only where it is one of the constants: a `str` subclass equals no
literal and is in a pattern's language by its text, so its members are read in turn
(`test_a_pattern_listing_its_words_holds_each_and_no_other`). A float is looked up by
its bits, the two zeros under one name since they are equal (`float_name`), and a `nan`
among the constants is held by none, since it equals no value
(`union_plan_decide_agrees_with_the_linear_scan`). The tagged plan
answers only for an exact dict whose tag is an exact int, float or str: the tag
names the one record the dict can belong to, or none, a number by its type and its
value, since `1` and `1.0` are two constants
(`test_a_number_tags_its_record_in_each_spelling_the_record_pins`), and the deciding
walk walks that record alone where the scan reads the tag once a record -- a lookup and then one
branch, the shape of `pydantic-core`'s tagged union. The explaining walk takes
only its *yes*: the record the tag names is decided first, and one that admits
the dict answers for the union with no other branch decided; one that refuses it
keeps its refusal in that record's place, and the scan decides and reports the
rest, so every report is the scan's. The literal plan's deciding walk takes its
answer either way; the explaining walk takes only its *yes*, for the elements of
a list of the union (`literal_list_matches`), and walks every other element. A
parsed JSON string, float, or integer that fits a machine word, is the exact `str`,
`float` or `int` `json.loads` builds of it, and a `null` or a boolean the one object of its
value, so the deciding walk asks the literal plan of it as of that object
(`UnionPlan::decide_parsed`), and the explaining walk scans it; in a parsed
array of the union the deciding walk finds the plan once for the array and asks
it of each item (`literal_array_matches`), where the union's level and its
branch's are free, and walks an item it does not decide. A non-literal union,
another value type, any other parsed value and a parsed object under a tagged
union all fall through to the linear scan, which stays the one source of truth
for behavior, but for an element of a parsed array or a list of a tagged union:
the deciding walk reads the array's objects at the key, the last of a repeated
key's values winning as `json.loads` keeps it, and walks the one record each
names (`tagged_array_matches`), reads a list's exact dicts at it as the union
reads them (`tagged_list_matches`), and walks to the union any item the plan
cannot say for. The list's reader is found among the leaves' readings, a mark
the index holds for the list's element (`ListPlan::Tagged`), so a list of any
other union asks the one lookup it asked; the explaining walk declines it after
that lookup, since the union's own explaining walk keeps the named record's
decision for its report, and a record that refuses would be decided a second
time, its predicates run a third. A **report** does depend on one: a record the
index holds a plan for is read by its keys, and one it holds none for by its
entries, which decides how far a deciding pass gets and so which branch of a
union of records is explained ([the error model
page](../guides/error-model.md)). So the traversal that builds the index
descends into every node a record can sit under.

**The constant itself is found by its address.** A literal a program spells in
its own source is usually the object it validates: a string constant is
interned and a small integer cached. The pool holds each constant for the life
of the validator, so no other object has its address meanwhile, and an exact
`str`, `int`, `bool` or `bytes`, or `None`, is equal to itself. So the plan
answers an address it holds without decoding or hashing the text, and a single
literal answers its own constant without the type reads and the comparison
(`is_the_constant`): a thousand-element `list[Literal["a", "b", "c", "d"]]`
costs 37% fewer instructions. A float is not among the types -- the same `nan`
is not equal to itself -- and neither is a class with an `__eq__` of its own,
whose answer is its own and whose running is a call. A class that takes `==` from
`object`, `str` or `int`, as an enumeration does, runs no Python to compare
(`compares_without_python`), so which constant is asked first is nothing a program
sees: the plan holds the addresses of such constants apart, and asks one it finds its
own `==`, which a program may have replaced since the validator was built. Read by the
scan, a member of an enumeration was compared with each before it
(`a_union_plan_answers_its_other_constants_where_they_are_the_value`,
`test_a_union_of_constants_holds_each_and_no_other`).

The plan asks an address before the value's type, since the object at a pooled
address is of a builtin type whose every object equals itself, and asks it as a
tagged union's plan asks a tag: up to eight addresses (`UNION_POOLED_MAX`) are
held in the plan itself beside the bit each sets (`Pooled` in
`crates/valgebra-py/src/check/index.rs`), so a value whose bit is clear is none
of them with nothing compared -- as a string `json.loads` built usually is --
and one whose bit is set is compared with each in turn. Past eight the bits are
mostly set and the comparisons many, and the addresses are a hash set behind the
same bits (`a_union_plan_asks_an_address_its_bit_and_then_compares`). Held in a
set alone, every element paid a hash and a probe to find one address among four.
The addresses are in the plan rather than in a slice beside it because a slice
leaves the heap otherwise than the set did, and the JSON parser's allocations
that follow the plan's build moved with it: the gate's document of literals read
0.85% more, all of it in `malloc`.

The deciding walk's
reader of a list of the union asks the plan of each element's object
(`UnionPlan::decide_object`) and makes a `Value` of it only for an element the
plan leaves to the walk: made for each, it was three stores an element and one
more register the loop held.

## Where the walk lives

`crates/valgebra-py/src/check/walk.rs` holds the dispatcher `member` and the
arms that read a value as a union, a meet, a complement, a class or a
reference. What the dispatcher descends into, and what it stops at, have a
module each, because what each shares with the rest is the dispatcher and
little else; so has a definition read as a tree of scalars, `walk/tree.rs`,
which the reference's arm asks.

Two files beside them are read by every arm. `crates/valgebra-py/src/input.rs`
is the `Value` above — the two input paths and the decoders that produce them.
`crates/valgebra-py/src/check/index.rs` is the precompute the section above is
about: the record-field lookups, the attribute names, the literal-union tables
(their texts in `check/by_text.rs`), the compiled patterns and the memo's plan, built on the validator's first use
(`Validator::index` in `crates/valgebra-py/src/validator.rs`) and read by the
walk that uses them. `crates/valgebra-py/src/check/memo.rs` is the memo
([below](#a-definition-is-walked-once-at-a-value)): the plan, and what one call
keeps.

`walk/scalar.rs` answers what a value is **without descending into it**: a
scalar kind, a literal, and the constraints that narrow one. A container's
length is answered there too, for the same reason -- `MinLen` counts what a
value holds without reading any of it -- and it is asked where a fixed shape
asks its arity: after the kind test the container's walk makes first, and before
any element. `Annotated[list[int], MinLen(1)]` and `[int, int, ...]` are one
set, so the two are refused at the same step, and a bound that fails ends the
walk of the value as a wrong length does. A constraint's operand is borrowed out
of the pool for as long as the walk runs, so a check that passes takes no
reference to it: on a free-threaded interpreter a reference is an atomic write
to a counter every thread sharing the validator touches.

`walk/record.rs` reads a value as a **keyed map or an attribute record**: the shape
whose membership is a question per key rather than per position -- which keys the
value carries, which of them the schema declares, and what a key the schema does not
declare is covered by. A keyed map is read one of three ways. **By its keys**
(`keyed_map_asks_for_its_keys`): one probe per declared field, through the record's
`RecordPlan` in the index, and a count of the entries found against the entries the
value holds -- a value holding exactly its declared keys has no undeclared key for
any clause to govern. The count is kept as the optional fields the value lacks,
which only a missing key moves, so the loop over the fields carries no count across
the lookup of each: one it carried read a record of fifty fields 0.49% more
instructions on the build without a profile, and a list of records 0.28% more
(`--binding-record`, `--binding-record-list`). The explaining pass resumes from that
count, and an undeclared key after a missing optional field is reported from it
(`test_an_extra_key_is_reported_after_an_optional_field_is_missing`). A record read
in its plan's order keeps the same count in that reading (`fields_hold_in_order`),
so a value lacking an optional field holds and one carrying an undeclared key in its
place is refused
(`a_record_read_in_its_order_counts_the_optional_keys_a_value_lacks`). **By a scan**
(`keyed_map_scan`): every entry of the value, each key resolved as the dict resolves
it -- an exact `str` by its text, any other key as the declared name its hash and
`==` reach (`declared_position`), where the dict answers that name with this entry
(`the_entry_a_name_finds`) -- and each undeclared key read against the clause that
covers it: a mapping, a record its plan holds no interned key of every field for,
and a record whose probe raised an error that is not a fatal signal. **Explaining**
(`keyed_map_explain`): the scan that reports every violation rather than the first.
A list of records reads its node's plan and clauses once (`RecordReading` in
`walk/record.rs`). What a record read by its keys asks of the keys it does not
declare is `Undeclared::of` reading its clauses: an undeclared key is *refused* (no
clause), *admitted* (the top clause), *admitted when it is a string*
(`str: anything`, which is what a `TypedDict` builds), or *read* (any other clause).
The by-keys path never probes an undeclared key. The first three readings state the
clause's verdict on one without its value -- refused is `False`, admitted is `True`,
a string clause is `isinstance(key, str)` over every key, with a key of another type
asked whether it reaches a declared name -- and a clause that reads a key together
with its value, as `str: J` does, is asked of each key a scan resolves to no
declared name, after the probes (`undeclared_held`): a declared key is skipped,
since the probes read its field, and a field read twice runs a predicate on it
twice. All the readings, and the explaining one, resolve a key alike, or the
explaining walk, which asks the dict, finds nothing to report against a value a scan
refused and names a mutation of a value nothing moved. The JSON reading takes the
plan for an open record too, since a document's keys are strings by the grammar.
`walk/sequence.rs` reads one as a run of **elements** -- a list, a tuple, a parsed
array, a set, a frozenset -- which differ in how an element is reached and agree on
what each must be, and which share an arity, a count taken once and compared again,
and the snapshot a list is read through where a test settles every element -- one
scalar kind, a union of them, one class, a union of literals, a tuple of scalars, a
named tuple of them.

All three read the same `Frame`: where the walk is in the value, what it has
found there, and the context it may look things up in. The context is seven
words -- the pool, the definitions, and one reference each to the validator's
index and the call's state -- so a table or a cell is read with the loads a
reference of its own would take, and a level that hands the context on copies
seven words (`Ctx` in `check/ctx.rs`, which also gives the two-word form it
refuses). A walk needing a different frame -- a union explaining a branch into
a buffer of its own, a clause pair deciding on the fast path inside an
explaining walk -- builds it from the parts it keeps. A fast walk writes neither of a frame's buffers, so where the
walk is fast already it asks in the frame it holds: `a_walked_branch_admits` walks
each branch in the union's frame, a mapping's scan keeps one fast frame for every
entry `covered` asks of its clauses, and a record's deciding pass reads in its
caller's frame, set to the fast mode for the reading and set back after
(`keyed_map_asks_for_its_keys`): in a walk that explains nothing that frame is
the fast one field for field, and a frame of its own copies the context at every
record, which reads a list of records 0.85% more instructions
(`--binding-record-list`). Each buffer is a value with a destructor,
and a pair built and dropped per branch is a tenth of what a recursive schema's
walk costs (`--binding-memo`). Where a fast walk has no frame to borrow --
the entry points `is_valid` and `is_valid_json`, a mapping's scan, a parsed object, a
complement's inner walk -- it takes an `Unwritten` pair (`walk.rs`), whose
buffers are never dropped: they never own anything, and dropping an empty
location buffer is a call into drop glue written out of line.

## A container is read against a count taken once

Membership runs arbitrary Python at almost every entry — a predicate, an
`__eq__`, an `isinstance` hook — and a free-threaded interpreter lets another
thread write to the container meanwhile. Every container the walk does not own
is therefore read against a count taken at entry. `scan_dict` over entries and
`scan_list` over positions take it themselves and re-read it before each step
and after the last; `scan_set` leaves it to the builtin set iterator, which
raises when the set changes size, and reads that raise as the move. A reading
that moved covers no state the value was ever in, so the scan answers
`Scan::Unreadable` and the caller reports `mutated_during_validation` rather
than answering from the part it saw.

**On a free-threaded build a scan holds the container's critical section once.**
`PyO3`'s list and dict iterators take the container's section around every step
they are asked for, and inside the one the scan already holds each step is a
re-entry: a call into the interpreter, a compare-and-swap that fails, a second
call that finds the section held, and a third to end it. Their `find_map` takes
the section once and steps inside it, so on the free-threaded build each scan is
spelled through it, as `scan_held_list` and `scan_held_dict`. Under a global
lock the section is no lock, and both scans keep their hand-stepped loops: the
list's count check lets the compiler drop the iterator's own bound, which
`find_map` does not, and the record walk a dict scan is inlined into lays out
worse around `find_map`. What each spelling costs is in the doc comments on the
four.

The sequence case is the one that argues for all of them. A list is walked *by
position* against a length read once, so a list that grows hides its new items
from the walk and one that shrinks leaves the walk answering about items that
are gone — and in both directions a walk answering from that reading calls a
value a member that is not one. A **tuple** cannot be resized, so its arm keeps
the plain iterator; a JSON array is owned by the parser and cannot move at all.

**A tuple's length comes from the storage, and which reading gives it depends
on the interpreter.** CPython's `PyTuple_GET_SIZE` and `PyTuple_GET_ITEM` read
the storage whatever the type overrides, so there every tuple, subclass or not,
is read where it lies and its type is asked nothing. PyPy's `cpyext` goes
through the object's own `__len__`, so a subclass that *overrides* `__len__`
answers the C accessor with whatever it likes — and a walk indexing against
that answer reads past the end of the allocation and takes the process down.
There such a value is copied through the base type's own slot and the copy is
walked.

On PyPy a subclass that **inherits** `tuple.__len__` is not copied, because
there is nothing to distrust: the overridden answer and the base's answer are
the same function. That is every `NamedTuple`, which is the tuple subclass a
program is most likely to hold, and the walk tells the two apart by asking the
type whether its `__len__` *is* the base's -- not whether it is exactly a tuple,
which would copy every `NamedTuple`. The method is found where Python's
special-method lookup finds it, in the first namespace along the type's own
order that holds the name (`special_lookup` in `oracle.rs`), never through
`getattr`, which asks the metaclass first and so can report a method other than
the one `len` and `iter` call. CPython's tuple walk does not ask, since the
answer changes nothing it reads: the lookup is a quarter of walking a list of
`NamedTuple`s, 798 instructions an element against 581 without it. A length
bound asks it on every interpreter, because `stored_len` counts what the value
holds rather than what an override answers.

**On PyPy a subclass's contents come through its own methods too.** `cpyext`
fills a tuple subclass's C-level items from its own `__iter__`, and answers a
dict subclass's length through its own `__len__` and each value `PyDict_Next`
yields through its own `__getitem__`. So there a tuple subclass is read where it
lies only if it inherits `tuple.__iter__` as well as `tuple.__len__`, and a dict
subclass only if it inherits `dict.__len__` and `dict.__getitem__`. Any other is
copied through `tuple.__iter__` or `dict.copy`, and the copy is walked: read in
place, a tuple subclass whose `__iter__` yields one item over two takes
`validate` down, and a dict subclass overriding `__len__` is refused by a closed
record it belongs to. One whose `__iter__` yields *more* than it stores never
reaches the walk: `cpyext` refuses it at the call. CPython reads the storage in
every case, and asks the type nothing. `scan_dict` reads its entries from a copy
on PyPy for a reason of the same kind: a key swapped for another while the scan
runs Python makes `cpyext`'s `PyDict_Next` fail fatally rather than report it,
and the copy is a dict nothing else can reach.

**On PyPy a dict's entries are read from `items`.** `PyDict_Next` answers each value with a
lookup of its key there, so where two keys reach one name, both read the value the lookup
finds and the other's is never seen, and a key's own `__hash__` runs. Read that way `{str:
int}` admitted `{Plain("a"): "s", Folded("A"): 1}`. So `scan_dict` reads `dict.items` of its
copy, a list of a tuple per entry: 6% more over a dict of a thousand entries and half a
microsecond over three, on PyPy alone, which a record's fields, read by lookup, do not pay.

**On PyPy no reading survives a subclass whose `__len__` raises,** and the walk
does not try one. `cpyext` shows an extension an object by attaching it, and
attaching an instance of a `dict`, `tuple` or `bytes` subclass calls its own
`__len__`, at every read that hands the walk an element. Each was built and run
on PyPy 3.11 against `[D()]` and `{"a": D()}`, `D` a `dict` subclass whose
`__len__` raises. `PyList_GET_ITEM` hands back a null, and the process ends
where the walk takes it. `PyList_GetItem` reports the exception, and leaves the
list's C-level storage holding the null: the next Python code to ask reads a
length of 4,294,968,136, and the next item read ends the process, so the
checked read moves the crash past the call rather than ending it.
`PyIter_Next`, which reads a set, and `PyDict_GetItemWithError`, which reads a
record's field, raise where `cpyext` declares no exception, which it reports as
a fatal error and ends the process inside the call. A reading around the attach
would ask the type of every element from Python before the walk read it, a pass
over each container on every PyPy walk for a value `cpyext` shows no extension.
`docs/get-started/installation.md` states the behavior, and
`test_a_subclass_whose_len_raises_is_read_by_its_storage` holds CPython's half.

**Every container the walk reads answers this way, and for one reason.** A
schema over a container denotes what the value *holds*, so the reading of it
cannot be a method the value chooses: a `str`, `bytes`, `list`, `tuple`, `set`,
`frozenset` or `dict` subclass that overrides `__len__` is counted through its
base type's slot, and a `set` or `frozenset` subclass that overrides `__iter__`
is walked through its base type's iterator. Believing an override admits a value
whose storage the schema excludes — `set[int]` would hold a subclass whose
storage carries a `str`, and `MinLen(3)` one character — which is an accept no
value supports. The exactness test comes first at every one of them, so an exact
container and an inheriting subclass keep the reading their storage already
gives.

The two slots are asked of the base type rather than through a C accessor for
the reason the tuple paragraph gives, and the iterator the base returns is the
builtin one, so a set that changes size during the scan still raises where the
scan expects it to.

The cost is one length read per element, which is a pointer dereference.

**A bound and a step read a value the same way.** `held` in `walk/scalar.rs`
gives an order bound and a `MultipleOf` the builtin value a subclass's instance
holds, so an `int` whose `>=` answers `True` to everything satisfies no bound
its number does not. A number or a text is read so whether or not its class
writes the operator, because an operand reads the value through what the class
overrides: `Fraction`'s reflected comparison asks an `int` for its `numerator`.
A container is copied only where its class writes the operator asked, since a
copy costs what the container holds. The readings of a machine number
(`machine_word`, the ranges of `walk/sequence.rs`) take it off a subclass's
instance as off the builtin's, and copy nothing. A value of no builtin kind has
nothing to read past its operator, and answers for itself;
`test_a_bound_and_a_step_read_what_a_value_of_a_subclass_holds` holds the rule
over every kind.

## A list a test settles is read through a snapshot of it

Reading an element out of a list hands back an *owned* handle: a reference count
written when the handle is made and again when it drops, on an object the walk
only type-tests. Copying the list into a tuple pays the same two counts inside
the interpreter, in two loops carrying no dependent work between them, and the
tuple is frozen -- so its elements are read borrowed and the walk pays neither.
On the free-threaded build an owned handle pays each count through a call into
the interpreter, where the copy writes both inline. The readers of a list whose
every element one test settles take that copy where it pays: one scalar kind and
a union of them here, one class, a union of literals, a tuple of scalars and a
named tuple of them below. What each reading costs per element, in place and
through the copy on each interpreter, is measured in the doc comment on
`SNAPSHOT_BAND` in `crates/valgebra-py/src/check/walk/sequence.rs`, the one
place those figures live.

Which reading is cheaper is a property of the **interpreter**, so the walk asks
one. CPython 3.14 with its global lock makes the count pair cheap enough that
the copy is pure cost, and the walk reads in place there; the free-threaded
build pays the pair through those calls, and takes the copy on every release.
Asking requires the interpreter's own flags, which reach the crate that emits
them and no other, so `crates/valgebra-py/build.rs` re-emits them; without it
such a question reads "an older interpreter" against every interpreter,
silently, and the fast path is taken everywhere.

Two widths bound the copy, `SNAPSHOT_MIN_ELEMENTS` and `SNAPSHOT_MAX_ELEMENTS`
in `crates/valgebra-py/src/check/walk/sequence.rs`: below the first it cannot
pay for its own allocation under a global lock, above the second walking it
costs more cache than the counts it avoids, and the transient stops at two
mebibytes. The free-threaded build takes the copy at every width up to the
second, since the calls it saves per element outweigh the allocation. Both are
in the bounds table of [the architecture page](architecture.md), and neither
changes an answer.

The band is a rule about length, measured on distinct integers, and the walk
asks nothing about what a list holds before choosing. A list of objects the
interpreter keeps immortal -- `None`, a small integer -- pays the copy without
the counts it saves: `validate` on a thousand elements two thirds `None` reads
10% slower through the snapshot on 3.12 than in place. The explaining walk
reads a list that belongs the way the deciding walk does, band and all, so
`validate` and `is_valid` cost alike on the same list.

The contract of the section above is kept: the copy answers about the list as it
was when the copy was taken, so the count is compared again afterwards and a
value that moved reports the move. Before 3.12 allocating the copy may run a
collection inside it, and a finalizer the collection runs may write to the list
the copy is reading -- empty it, and the copy reads memory the list freed -- so
on those releases the copy holds the collector off for its own length;
`snapshot_of` in the same file says what that costs. The **instruction** count moves the other way
-- the copy is instructions and the stall it removes is not, so a sixty-four
element walk executes 47% more of them. The walk's budget in
`scripts/perf_budget.json` is recorded on CPython 3.14, which reads the list in
place, so the snapshot's instructions are a cost the budget does not see;
`scripts/perf_gate.py --against` on 3.12 reads them.

## A scalar is its type test wherever the walk asks one

The walk reaches a scalar through `member`, which takes a level, reads the
fatal-signal flag and dispatches, all around the one type test the schema is.
These positions ask that question often enough for the frame around it to be
most of what they cost, and each asks the test directly:

- **A sequence of one scalar kind.** `list[int]` and `tuple[str, ...]` read the
  kind once for the sequence and test each element against it
  (`homogeneous_scalar`), the list through the snapshot above where one pays
  (`scalar_list_matches`). A list's loop is one per kind, its test a constant
  inside it, so no element pays the dispatch on the kind: with the dispatch in
  one shared loop, the PGO wheel laid it out an instruction an element dearer,
  which the instruction gate's plain workloads, building without a profile, do
  not see. The
  explaining walk's reader takes the same test per kind: with the kind matched
  at every element, `validate` on a `list[int]` read in place, as 3.14 and
  3.15 read one, costs a fifth more than `is_valid`.
- **A union's branch.** `int | str | None` tries its branches in order, and a
  scalar branch is its type test (`scalar_member` in `walk/scalar.rs`). A
  string checked against that union costs 18% fewer instructions, and the
  recursive walk of the binding gate 8.7% fewer. A float under order bounds
  -- JSON's numbers, `int | Annotated[float, Ge(-inf)]`, which leave NaN out
  -- is walked as any other branch, and reading it as its comparisons is
  refused. On profile-guided CPython 3.15 builds, asked in the scan, the
  reading read a float of that union in 220 instructions where the walk reads
  248, and one of JSON's recursive union in 666 where it reads 756, and every
  union's walk dearer, the scan being inlined into each: `int | str | None`
  +2.96%, a recursion through `int | list[T]` +2.76%, a list nested
  twenty-five deep +2.38%, though none of them asks it. Asked from
  `scalar_member`, the compiler stopped inlining that at every record field
  (`--binding-record` +3.5%). Asked inside `check_refine`, the reading costs
  the union's float 286 instructions, more than the walk's constraint loop,
  which `floats_compared` already makes two `f64`s.
- **A sequence whose element is a union of scalars.** `list[int | None]` is read
  the way `list[int]` is, above, with a test per branch
  (`homogeneous_scalar_union`): a thousand elements cost 87% fewer
  instructions, and a tuple of them 90%. A list of one scalar kind or `None`
  -- the `Optional` of a builtin -- has a loop per kind besides, both tests
  constants inside it, as a single kind has (`nullable_list_matches`), where
  the loop over the branches matches each branch's kind at every element: a
  thousand of them cost a further 80% fewer instructions on 3.14 and 3.15,
  under `is_valid` and `validate` alike, and 72% on 3.12, which reads the list
  through a snapshot. A union of two kinds neither of which is `None` keeps
  the loop over its branches: a loop for each such pair is ten loops more a
  mode.
- **A set of one scalar kind.** `set[str]` and `frozenset[int]` read the kind
  once for the set, and each element is the kind's test, a scan per kind with
  the test a constant inside it, in the deciding walk (`elements_admitted` in
  `walk/sequence.rs`) and the explaining one (`explain_elements`), reading
  once for the scan whether the level every element sits at is free. The
  explaining scan's sort and report are one function beside the scans
  (`elements_reported`), so a kind adds a scan and no second copy of the sort.
  A set of a thousand strings costs 10% fewer instructions to accept that way,
  and 28% fewer to `validate` (`--binding-set`).
- **A parsed array.** A document's array of one scalar kind, or of a union of
  them, is one test an element, an array of a union of literals the union's
  table asked of each item (`literal_array_matches`), and an array of records is
  each record's check, inlined, with the level the walk opens for an element
  held across the array (`json_array_read`, `record_array_matches`). They are out of line behind a
  test of the element's tag in `json_array_matches`, which `member` inlines: a
  reading added there laid out its loop over scalars anew, two instructions an
  element of a `list[int]` document, and with the whole function out of line a
  nested document pays a call at every level, 5.5% more instructions for one
  nested twenty-five deep. Behind the test, a document of two hundred records
  costs 2.2% fewer instructions on the profiled 3.12, 3.14 and 3.14t wheels and
  a refused array of a thousand integers 2% fewer. The union's and the record's
  readings are functions of their own that `json_array_read` reaches by a jump
  (`union_array_matches`, through `leaf_array_read`, which reads a union no
  plan holds by it), so the reader of a scalar array saves no register
  and builds no stack frame, which costs a document of two hundred records
  0.6% where it does. No entry explains a document, so the readers record
  nothing, and an explaining walk, which only the walk's own tests run over a
  document, is declined in `json_array_read` rather than tested at every level:
  tested there, it costs the document nested twenty-five deep 0.5%.
- **A mapping of scalars.** `dict[str, int]` -- one clause whose key and value
  are each a scalar kind -- is two type tests an entry (`scalar_map_matches`):
  the kinds, the level and the fatal-signal flag are read once for the dict, no
  key is read as a field name, since a mapping declares none, and a `str` key
  with an `int` value is a loop of its own, as a list of one kind is. A hundred
  entries cost about forty-five fewer instructions an entry than through
  `covered` on the profiled wheels, and the binding gate's sixty-four 43% fewer
  in all on the build without a profile (`--binding-mapping`). A `str` key with
  a `str` value is a loop of its own too, out of line (`text_map_loop`), where
  the loop over any two kinds tests each half through a jump table on its kind:
  a hundred-entry `dict[str, str]` costs 14.72% fewer instructions on the
  profiled 3.15 wheel (`--binding-mapping-text`). A map of several
  such clauses -- `{str: int, int: bool}` -- asks each clause's two tests in
  turn, an entry belonging where one admits both its halves
  (`scalar_clauses_match`), and arms no memo for the clauses after the first,
  where `covered` arms one, since no clause reaches a definition: a hundred
  entries of two clauses cost 41% to 42% fewer instructions on the profiled 3.12
  and 3.14 wheels, and 35% on 3.14t. A clause that is not two scalars, the
  walk's bound and a recorded signal decline to the scan, which asks both halves
  of each entry in `covered` as a record asks a field. A key narrowed by a pattern
  or a length is such a clause, since a refinement is no scalar: its text is read
  once an entry, where the type test it narrows reads none. One pattern, beside
  any length bounds, over a scalar value is read apart (`narrowed_key_read`): the
  program and the lengths are found once for the dict, and an exact `str` key is
  its length and its text matched, as a list of such strings reads its elements,
  where the scan walks each key through the refinement and finds the pattern by
  its address. Sixty-four entries cost about 415 instructions an entry, against
  640 through the scan and 90 for `dict[str, int]` (`--binding-narrowed-key`). A
  key that is no exact `str`, or holds a lone surrogate, is walked through its
  clause as the scan walks it, and
  `a_mapping_of_patterned_keys_reads_as_its_scan_reads_it` holds the two
  readings to one over the patterned list's corpus, and
  `a_mapping_of_patterned_keys_is_refused_at_the_bound_as_its_scan_is` at the
  bound.
- **A mapping of `str` keys to any other value.** `dict[str, list[int]]`,
  `dict[str, Movie]` -- one `str` clause whose value no type test, leaf or
  reference reads -- is each key's type test and its value's walk
  (`str_keyed_dict_read`), where `covered` matched each half's kind as a
  field's and read the clause count and the level again at every entry around
  the walk. The binding gate's sixty-four `list[int]` values cost 13.6% fewer
  instructions in all on the build without a profile
  (`--binding-mapping-lists`), and on the profiled CPython 3.15 wheel a
  hundred entries of ten integers 16.1% fewer and a hundred `TypedDict`s 8.2%
  fewer. A union's deciding pass in a walk that explains keeps how many
  entries each refused branch admitted, to rank the branches by, and the reader
  counts them as the scan does. It declines a mapping with no level free, where
  the scan refuses the key at the bound.
  `a_mapping_of_str_keys_walks_each_value` holds it to the walk in both modes
  and where it declines, `a_mapping_of_told_values_keeps_how_far_it_was_admitted`
  the count, and `a_branch_read_by_its_entries_ranks_by_how_far_it_got` the
  ranking.
- **A map whose clauses part its keys.** A kind of key beside its complement,
  `{str: int, complement(str): anything}`, is one type test a key, which finds the one
  clause that governs the entry (`parted_by_kind`): `covered` asks that clause's
  value alone, for a mapping, a record, a parsed object and a report alike, and a
  mapping open to its other keys has a reader (`opened_map_read`) that asks each
  value as `dict[K, V]`'s does. A clause over the complement of the other keys'
  union, `{P: int, Q: str, complement(union(P, Q)): anything}`, is found by the index
  (`rest_of`), and `asked_once` asks each other key schema once: a key every one
  refused is the last clause's, and one that some held is not. A refusal is read as
  an answer where no walk recorded a stop, and where one did the complement is
  walked, so it refuses with the stop's code. At the bound this decides entries the
  clauses in turn stop at, since a key held and a value refused settle an entry
  before the complement's walk, a level deeper, is begun; it never answers where they
  decide otherwise. One pattern beside its complement is read by its program
  (`narrowed_keys_read`). A union's deciding pass counts the entries a branch
  admitted, so only the readings that keep the count answer it.
  `an_open_mapping_reads_as_its_clauses_in_turn`,
  `a_key_is_asked_once_of_each_clause_beside_the_rest` and
  `a_parsed_object_reads_the_one_clause_its_keys_reach` hold the readings to the
  clauses in turn over keys and values of every kind, in each mode and at every
  depth up to the bound.
- **A tuple whose every position is a scalar.** `tuple[int, str, float]`, and a
  `NamedTuple` of builtin fields, is a type test a position
  (`scalar_positions_tuple_matches`): a thousand such tuples cost 37% fewer
  instructions.
- **A refinement's base.** `Annotated[int, Ge(0)]` asks its base before its
  constraints, and a scalar base that admits the value is its type test
  (`check_refine` in `walk/scalar.rs`); a base that refuses is walked, which
  records the mismatch an explaining walk reports. An order bound over an exact
  `float`, whose operand a float holds exactly, is the two floats compared
  (`floats_compared`): the operand is read once a validator (`float_operand` in
  `check/index.rs`), an `int` past `2^53` is no float and a subclass may answer with
  code of its own, so each is the rich comparison's, and a slot the index does not
  hold reads as one the comparison answers, so no verdict depends on the table.
  `an_order_bound_over_a_float_reads_as_the_comparison_reads_it` holds the two.
  A float those two floats admit is admitted where the constraint is read
  (`check_constraint`), with no call into `order_bound`, which a refusal, for
  its report, and every other value still take: a record of three refined
  fields reads 0.7% to 1% fewer instructions on the profiled wheels than the
  0.0.30 wheels, as `scripts/perf_inspect.py count` reads its `refined_fields`
  shape.
  Under the standard library's `Decimal`, which the index marks, the float is
  compared as the `Decimal` it equals (`compared`): Python's comparison of
  the two reads the thread's `decimal` context, whose `FloatOperation` trap
  makes it raise, and a raise refuses the value. A slot the index does not
  hold asks the operand's class, so a transient probe's empty index answers
  alike (`a_float_meets_a_decimal_bound_as_the_decimal_it_equals`). The constraints read the
  value the walk holds rather than a handle of their own, so a passing check
  writes no reference count on it: refined integers cost 8% fewer instructions
  on the binding gate (`--binding-refined`), and strings matched against a
  pattern 5% (`--binding-pattern`). A constraint is decided apart from what its
  failure says: `check_constraint` reads the operand and nothing it would name,
  and `explained` builds the code and the expectation only for a failure a walk
  that explains records. The context is read through the frame rather than
  copied out of it, since a copy handed by value to a function left out of
  line is written to the stack once per constraint, on the path every passing
  value takes. Refined integers cost 5% fewer instructions again on the binding
  gate on 3.12 and 3.14, and a pattern 1.9%; a thousand integers under two
  bounds cost 11% fewer on 3.12 and 3.15, and a thousand strings under two
  length bounds 17%.
- **A record's field.** A field that is a scalar -- most of a `TypedDict` -- is
  its type test in the deciding walk (`field_holds`), read by keys, by the scan
  and in both JSON readings: the binding gate's fifty-field record costs 7%
  fewer instructions, 10% with interned keys. Read by keys and by the plan, a
  field builds the value its walk reads only where the field is walked
  (`py_field_holds`, `json_field_holds`): built before the type test, the value
  is written to memory at every field for the one call out of line that reads
  it, and the fifty-field record reads 2.1% more instructions, a JSON union of
  records 0.60% more (`--binding-json-union`). A dataclass's attribute is walked
  in the caller's mode, so it takes the explaining walk's quiet admit, below, in
  either mode: a list of dataclasses costs 8% fewer, and 19% under `validate`.
  A scalar attribute asks its type test in the record's own loop, with the
  level read once for the record, and any other attribute asks
  `admitted_quietly`, which is out of line and would be a call a field. A
  refused `TypedDict` is explained from the field its deciding walk refused on
  (`keyed_map_explain`), and each field from there is read the same way: one
  the walk would admit quietly is its test, with no location pushed, so the
  binding gate's fifty-field record refused at its thirty-second field costs
  10% fewer instructions to explain (`--binding-explain`).
  `a_record_explains_each_field_as_the_field_walked_at_its_key` holds the
  report to each field walked alone at its key, at free levels and at the
  bound.

The two readings agree because the fast walk answers a scalar as three
questions: whether a level is free under it, whether a fatal signal has been
recorded, and the type test. The direct reading asks the same three, so it
refuses at the bound and after a fatal signal exactly where `member` does, and
`a_scalar_is_answered_as_the_walk_answers_it` holds that for every scalar schema
against every kind of value.

**What an explaining walk admits, it records nothing of.** `validate` explains
as it decides, in one walk, so it is the mode a value that belongs is read in. A
scalar records only a mismatch, and a union returns at the first branch that
matches, keeping nothing of the branches before it, so an element that passes
its test leaves nothing behind, and the sequence readings serve the explaining
walk too: each element is its test, and one that fails is walked at its own
location, which records what the walk records of it (`list_explained`,
`tuple_explained`). No element can raise before the one that fails -- a test
runs no Python, and only a failing element's summary can, which fails the
sequence first. A list is read through the deciding walk's snapshot where one
pays: a snapshot every element passes is the whole answer, and one holding an
element its test refuses names where the walk is needed. Nothing has run before
that element -- a test runs no Python -- so the list is read in place from it,
against the snapshot's count (`refused_past`, `scan_list_from`), and each
element from there as the list holds it when the scan reaches it: a write a
summary or an `isinstance` hook makes to the list is read as the general walk
reads it, and a list that moves reports the move. A list refused at its first
element is the general scan's from the start. Read in place from the start, a
list of ten thousand integers refused at its last element cost `validate` 68%
more instructions on CPython 3.12, the elements before the failure read twice.
Walking only the elements the snapshot refused, and taking the rest as the
copy holds them, reads fewer elements still, and is refused: the walk of an
element the test refuses runs Python, and an element the copy passed may no
longer be one. An `isinstance` hook that admits its element and writes a
non-member past it leaves `validate` admitting a list `is_valid` refuses,
which `a_refused_list_is_explained_where_it_fails` holds.
Read in place, the list that belongs
costs `validate` twice what `is_valid` takes on 3.12, for fewer instructions: an
owned handle per element is a reference count written on a different object each
time. A tuple whose every position is one scalar kind is read with that kind's
test a constant, as a list of one kind is (`homogeneous_tuple_explained`),
rather than asking each position which schema it holds and matching its kind:
`validate` on a thousand-element `tuple[int, ...]` costs 46% fewer instructions
that way. A parsed array is never explained, and its readings refuse the mode.

`validate` on a thousand-element `list[int]` that belongs costs 72% fewer
instructions than it does with every element taken through the explaining
walk's dispatch and location push, and on a list of `tuple[int, str, float]`
22%. Where no reading applies, an element
that `admitted_quietly` answers -- a scalar whose test passes, a union
of scalars one of whose tests does, at free levels and with no fatal signal
recorded -- is passed without the push and the dispatch. A list of records names an
element at its index only where the record's deciding pass refuses it: that
pass writes no location and reads none, so the list's reader hands the index
to the record's check, which puts it on the location for the explaining pass
alone (`check_keyed_map`). `validate` on two hundred records that belong reads
9.8% fewer instructions on the profiled 3.15 wheel, and a record whose two
passes disagree is reported at its element
(`test_a_record_whose_passes_disagree_in_a_list_is_named_at_its_index`).

The level is read and not held. An element sits one level below its sequence and
a branch one below its union, so a sequence of a union of scalars needs two free
levels, and `homogeneous_scalar_union` holds the union's while it asks for the
branch's -- what the walk does with each element -- and declines to the general
path wherever either is missing, which then refuses at the bound.

**A class is its type pointer for its own instances.** `isinstance(obj, C)`
with `type(obj) is C` answers yes before it asks `C`'s `__instancecheck__` --
CPython's `PyObject_IsInstance` makes that test first, on every supported
release and the current branch -- so `check_instance` reads it off the type pointer (`is_exactly_a`),
and asks `isinstance` only of a subclass instance or another value. A list of
`date`, or of one enumeration, costs 29% fewer instructions. A union asks a class
among its branches the same way before it walks it (`class_branch`). PyPy implements
`isinstance` otherwise, and there the call answers.

**What admits a container's values is read once for the container.** A set, a
tuple of any length and a mapping of `str` keys ask each value the test its
schema has (`Settled`): the table of a union of literals, the type of a class's
own instance, that or `None`, the tests of a union of classes and scalar kinds,
the bounds of one kind. A list of a union of classes asks it too
(`class_union_list_matches`). The schema's node, the levels the walk would open
and the table, the class or the bounds are read once, and a value the test
admits runs no Python and leaves no violation. It says nothing of any other:
that value is walked, so a container with no such test pays one question.
Reading the test costs what it saves on a few values, so a tuple of one value
and a mapping of two walk them, a mapping's bounds excepted. A union's branches
are asked in the order the walk asks them, and past a class that may answer for
another's instance with code of its own the walk answers, so that code runs as
often as it did. `a_container_of_told_values_answers_as_the_walk_of_each` holds
verdicts, stops, signals, reports and those runs to the walk of the same values
one by one.

**A list of one class, of a union of literals, of a tuple of scalars or of a
named tuple of them has a reader of its own.** Each element is the pointer test,
the union's table found once for the list, a type test of an exact tuple, its
arity and a test per position, or the pointer test of the named tuple's class
and the same tests of its storage (`instance_list_matches`,
`literal_list_matches`, `tuple_list_matches`, `named_tuple_list_matches`), and
an element the test does not settle -- a subclass instance, a value the table
does not decide, a tuple subclass -- is walked, which may run Python; so a list
is read in place, unless a snapshot the test admits entirely settles it. A
pair's two kinds are read once for the list, and each tuple reader lays out a
loop for pairs beside the one for every other arity (`tuples_listed`). The
general loop pays a call, a dispatch and, for the union, a lookup of its table
at every element, for the tuple the tuple's own arm and a reading of each
position's schema, and for the named tuple a call into the meet and one into
each of its two conjuncts, so the readers cost a thousand `date`s 76% fewer
instructions, a thousand literals 62%, a thousand `tuple[int, str]` 61% and a
thousand `NamedTuple`s of two scalar fields 76% (81% under `validate`). No shape
of the instruction gate builds such a list, so a reader that stopped firing
would move no gated count: these figures, and the dataclass reader's below, are
readings taken against the general loop, the profile-guided wheel's training
(`scripts/pgo_workload.py`) is what reads the readers, and their corpus cases
hold each to its answers. A list of dataclasses, each element the meet of its
class and the record of its fields, has a reader too
(`class_record_list_matches`): an element of exactly the class is walked as its
record, with the meet's level and the record's held around it as the walk holds
them and the record's interned names found once for the list
(`attr_record_holds`), and any other element is walked whole, as is every
element once a fatal signal is recorded, so that no class's code runs after it.
A record is read by `getattr`, which may run Python, so that list is always read
in place, and a hundred five-field dataclasses cost 12% fewer instructions than
with the meet, the class and the record each dispatched. The tuple reader needs
the two levels below the list free, the tuple's and its positions', as the union
of scalars needs the union's and its branch's; the named-tuple reader needs the
meet's as well. A list of refinements has a reader too (`refined_list_matches`),
which calls each element's own check directly and holds the level the walk opens
for an element across the whole list. Each element is checked once, in the
walk's own mode, and named at its index as the walk names it. Without a call
into `member`, its depth guard and its dispatch at every element, a thousand
integers under two bounds cost 12% fewer instructions on 3.12 and 3.15, and a
thousand strings under two length bounds 19%. `validate`, which explains as it
decides, reads such a list by each element's reading first
(`refined_list_explained`, below): sixty-four bounded integers that belong cost
83% fewer instructions than through each element's check
(`--binding-refined-explain`). A deciding walk over a base of `int`, `float` or
`str` reads the base's kind once for the list (`refined_scalar_list`), and each
kind has a loop of its own, whose element is its type test and then its
constraints (`constraints_hold`). Where every constraint of an `int` is an order
bound whose operand is an exact `int` a machine word holds, the bounds are one
inclusive range read once for the list (`machine_range`), and an exact `int`
that fits a word needs no comparison (`machine_range_list`): the two numbers are
what the comparison reads, and it runs no Python on them. Any other element -- a
`bool`, a subclass, a value of another type, one past the word -- is the
element's own check, which asks the comparisons, and the first value past the
word, whose read raises, ends the range for that list, so a list of them pays
one raise. Read for one value, with no list to hold the operands across, the
range would be a read per operand and a raise per value past the word, which
`Comparing an order bound` under [Measured and not
taken](../guides/performance.md#measured-and-not-taken) counts.
`a_list_of_bounded_integers_reads_as_the_comparisons_read_it` holds the range to
the comparisons at every edge of the word. Where every constraint of a `float`
is an order bound whose operand the index holds as a float, the bounds are one
interval read once for the list, each end open or closed (`float_range`), and an
exact `float` is its two comparisons (`float_range_list`), where an element's
own check goes through the constraints' loop and reads its operand from the
index each time: a thousand floats under one bound read 43% to 49% fewer
instructions on the profiled wheels than the 0.0.30 wheels, which read every
element so, as `scripts/perf_inspect.py count` reads its `refined_float` shape.
A float is a field read off the object, so the read cannot raise, as an integer
past the word's does.
`a_list_of_floats_under_bounds_reads_as_each_element_reads` holds the interval
to each element's own reading over every pair of bounds, two at one operand
among them. Where every constraint of a `str` is a length bound, the bounds are
one inclusive range of lengths read once for the list (`length_range`), and an
exact `str`'s length, its count of code points, is compared with it
(`length_range_list`): a lone surrogate and a character past the basic plane
count one each, as `len` counts them, and a subclass, whose length the walk
reads by its storage, is the element's own check.
`a_list_of_bounded_strings_reads_as_the_bounds_read_it` holds the range to the
bounds. Where one constraint of a `str` is a pattern the index compiled and
every other is a length bound, the compiled pattern is read from the index once
for the list (`pattern_range`), where an element's own check finds it there by
the pattern's address each time, and an exact `str` holding no lone surrogate is
its text matched against it, with its length against the range where a bound
stands (`pattern_list`): two hundred strings under one pattern read 15% fewer
instructions on the profiled CPython 3.12 wheel than with the pattern found at
each element, as `scripts/perf_inspect.py count` reads its `pattern` shape. A
string holding a lone surrogate, which has no text to match, a subclass and a
value of another type are the element's own check, and so are two patterns, or a
pattern beside a bound of another kind.
`a_list_of_patterned_strings_reads_as_its_constraints_read_it` holds the list to
the walk of a tuple of the same elements. A walk that explains asks the same
four readings first (`refined_list_explained`), since `validate` reads a list
that belongs in that mode: an element a reading admits is one its own check
admits, which runs no Python and records nothing, so it is read no further, as a
scalar list's explaining reader reads an element its test admits
(`list_explained`), and any other element is its own check at its index, which
records why it is refused. Sixty-four integers under one bound cost `validate`
83% fewer instructions (`--binding-refined-explain`).
`an_explained_list_of_refinements_reports_as_the_walk_does` holds each report to
the walk of a tuple of the same elements in the full report, the first failure
and a count of two, and each reading's own answer to its bounds. A meet of `int`,
`float` or `str` and refinements by such bounds, of the kind itself or of the top
beside it, is one range too (`kind_of_a_meet`, read by `bounded_meet_list` where
the three levels below the list's to the kind's type test are free, whatever
other reading the index holds): JSON Schema's `minLength` beside `maxLength` is
one such meet, and `intersection(int, Annotated[object, Ge(0)])` another. The
meet keeps its members, since one refinement in their place loses answers
([the schema IR page](schema-ir.md#refused-and-the-test-each-one-fails)), and
the reader reads their bounds together, `⟦b⟧ ∩ ⟦c1⟧ ∩ ⟦c2⟧` being one refinement
of the kind [JV20, §3.2]. A machine word, an exact `float` and an exact `str` are read against
the range, a `str` against one pattern beside its lengths too, and any other element is
walked whole from the list's level. The kind is chosen once a list and each has a loop of
its own: chosen at each element, sixty-four words cost `validate` 41% more instructions. A walk
that explains reads the list through `list_explained` with the same test, so
`validate` reads such a list that belongs by its range, where it walked every
element through the meet: sixty-four words cost it 92% fewer instructions
(`--binding-text-meet-explain`).
`a_list_of_a_meet_of_bounds_is_read_as_the_walk_reads_it` holds it to the walk
of a tuple of the same elements, in every mode from starts near the depth bound,
alone and beside a reading;
`an_explained_list_of_a_meet_of_bounds_reports_as_the_walk_does` holds the
report in the full report, the first failure and a count of two, and
`a_list_of_a_meet_of_bounds_is_read_by_its_range` the range's own answer. A
list of records is read so too (`record_list_matches`): each element
is its record's check, inlined into the reader, with the level held across the
list, and the fatal-signal flag read at every element, as `member` reads it,
since a record that declares no field reads nothing that would refuse on it. Two
hundred records of three fields cost 7.5% fewer instructions on 3.12 and 3.14,
and 5.7% on 3.14t. The list arm hands every kind of tail to one reader
(`element_list_matches`) behind its one tag test, which asks the whole run of
tags from a keyed map to a refinement, a complement and an attribute record
among them though the reader declines both: asked as only the tags the reader
takes, the test costs a list nested twenty-five deep 1.25% more instructions,
and asked as the run, 0.03%. The readers cost the PGO wheel's walk of a nested
list 3% more instructions with the training workload reading lists of each kind,
6% without it.

**Where a question is asked is part of what it costs.** The walk is one
recursive function under fat LTO, with the arms of `member` inlined into it, so
a test added to an arm moves the register allocation of every shape that crosses
the arm. Asked inline in `check_seq`, the union question costs a list nested
twenty-five deep 4%; a one-comparison shortcut for `dict[str, int]` inside the
record scan costs the closed record 5% and the nested list 7%, though neither
reads a mapping. So the sequence readings of a union are out of line behind a
test of the tail's tag, which the nested list pays at 1.4%, and a mapping's
reader is asked where a record's reading starts, behind the test that the record
declares no field (`keyed_map_matches_py`), where the closed record, the list of
records, the fifty-field record and the nested list read within 1.1% of the walk
without it on every interpreter the wheels ship. The reader of several clauses
is a call from the reader of one (`scalar_clauses_match`). The readings of a
mapping are inlined into a record's check, so code added beside them lays out
the record's own loop over its fields anew: with the readings out of line as a
whole, the plain build's fifty-field record read three instructions more a
field, past the merge gate's ceiling. Behind its own call the reader costs the
record shapes up to 1.2% of their instructions in the profiled 3.12 and 3.14
wheels, and moves no shape that reads neither by more than 0.02%. A record's own
check is a call from `member`'s arm (`check_keyed_map_apart`), so a change to it
leaves the walk laid out as it was: inlined there, it took the list nested
twenty-five deep 10% more cycles than behind the call in the profiled 3.14
wheel, and 16% more in the 3.12 one. A literal's check is a call for the same
reason (`check_literal`): a relation walks a literal's constant, so a profile
reads it as hot, and inlined there its explaining half puts 300 instructions and
48 bytes of frame in every node, which reads that list 1.2% dearer in
instructions and 4.2% in cycles. A record the walk reaches alone pays the
call, and the buffers its deciding pass borrows pay it back: a three-field
record reads one instruction more than with the check inlined. The reader of a list of records, out of line itself, inlines the check, which
called would cost the list 6.5% to 7% of its instructions. Even the
order of that test's cases is a cost: without a profile the compiler tests first
the tags a case covers most of, so the union and the meet are tested before a
nested list's tag, which costs the plain build's nested list 1.86%. Marking the
reader `element_list_matches` cold restores the order there and costs the PGO
wheel the release ships more -- a list of lists 4.4% of its instructions, lists
of refined values 1.6% to 3.5% -- so the reader is not marked, and the plain
build pays. The branch test is paid by every branch that is not a scalar too,
eight instructions each, which is 1% on a union of twenty record kinds.

**An error the walk answers with is dropped out of line.** PyO3 asks, when an
error is dropped, whether the thread is attached to the interpreter, and that
answer is a thread-local, which the extension reaches through a call into the
dynamic linker. The compiler reads the address as free to compute, so where a
drop sits inlined in a loop it takes the address ahead of the loop, on the path
where nothing raises: inlined into `check_refine`, that is a call for every
refined value, and into `check_attr_record`, one for every record. So the
errors those loops answer with are dropped in functions of their own --
`set_aside` and `predicate_raised` in `walk/scalar.rs`, `attribute_missing` in
`walk/record.rs` -- and in the extension, refined integers cost 2.8% fewer
instructions that way and a list of dataclasses 1.2%. The instruction gate
cannot read this, as [the tooling
page](tooling-ci.md#what-each-instrument-cannot-see) says, so a change that
moves a drop into a loop is read off the built extension.

## The explaining walk resumes where the deciding one stopped

A keyed map that fails is walked twice: once to decide, once to say which field.
Both walks resolve the declared keys in the same order, and a probe is the dear
half — through the interpreter it is about 143 instructions, against a handful
for the check that follows. Starting over, a fifty-field record refused at the
thirty-second position repeats thirty-one probes and thirty-one checks for
nothing, because a field the deciding walk **passed** has no violation to report.

So the deciding walk hands over where it stopped, and the explaining walk starts
there. What it hands over is a few integers and no allocation (`Decided` in
`walk/record.rs`): the three the resumption reads -- the entry count the dict
held, the position, and how many declared keys had been found by then --
beside how far the walk got, which a union reads to choose the record branch it
explains. The found count travels because
it is load-bearing — a record holding exactly the keys it declares skips the
scan for undeclared ones, and a walk that resumed without it would fall into a
scan that finds nothing.

Three things bound it.

The **entry count** guards the resumption. A field's schema can run Python — a
predicate, an `__eq__`, an `__instancecheck__` — and that can change the dict it
is being read out of, so a value whose size moved between the two walks is read
from the start. A value that changed without changing size is what the mutation
report is for: the explaining walk then finds nothing and says the value moved,
which is a truer answer than a violation about a value that has.

The **count must be exact**, not merely different. What the early return compares
is a sum, so a count too high by `n` skips the scan on a record carrying exactly
`n` undeclared keys and behaves on every other. The rows ask one extra key and
two for that reason.

And the resumption is **only ever a saving**. Starting over answers the same
thing more slowly, which is why a mutant that always starts over is excused in
`.cargo/mutants.toml` with the instruction count beside it rather than chased
with a test. The direction that can be wrong — resuming where the walk did not
stop, or with a count it did not have — is killable and is killed.

## A narrow object is covered where it lies

A parsed JSON object's keys that no field declares are covered by the default
clauses, and `json.loads` semantics say a repeated key means its **last** value.
Answering that for a whole object by collapsing it to a table of last values is
linear with a hash per key, and it allocates: the free-form section of a record
is written `dict[str, V]` and usually carries a handful of keys, so the table
would be built for objects of one and two entries.

Up to `SMALL_OBJECT` entries the same question is asked in place. An entry is the
one the document means exactly when no entry *after* it repeats the key, which is
a look forward over entries already in hand. The two readings answer alike by
construction, so the boundary between them may show in what a walk costs and
never in what it answers -- which is why the rows that hold it run either side of
the bound and across it, and why flipping the comparison is an equivalent mutant
the sweep excuses with that argument.

The look forward passes over the entries a field declares, and the record's own
reading has already found them. A record that searches the object for each field
keeps where each field's entry lies, and one that resolves the object's keys
through its plan asks the plan's map of each key once (`named_entries`). Either
way, the entries come to the look forward as a mask, bit `i` for entry `i`. No key
is compared with the names a second time, and the loop that asks the clauses holds
no comparison loop beside the value's test inlined in it. The search marks only
the last entry of a repeated name, the one its value is read from, and an earlier
one is a repeat the look forward passes over anyway, so the two marks answer alike
(`a_parsed_object_reads_its_repeats_alike_at_every_width` asks both records).

A clause whose value is no scalar takes a loop of its own, out of line
(`walked_covered`, over `narrow_covered`'s body, which a scalar's test reads
inline). It walks each value and asks no scalar's test first: the test declines
such a value, and inlined beside the look forward it held the registers the
walk's call keeps across it, so the loop saved and restored them around every
call and read each key's length again. Inline, the walk's loop moved the layout
of the functions around it, and the profiled wheel read Python records up to
0.5% dearer, which out of line it does not.
`a_narrow_parsed_map_walks_a_value_no_scalar_test_reads` holds which objects take
that loop, and the repeat test above asks its rows of `dict[str, list[int]]` too.

Past `SMALL_OBJECT` the table is filled by the document: its keys are the
document's own, so it hashes them with `ahash`'s `RandomState`, keyed per process
by the OS's randomness, where every other map in the walk uses `rustc-hash`.
`rustc-hash` is unseeded, so its collisions are every process's, and a document
can carry keys computed to collide: 20,000 such keys, 0.74 MB, took half a second
where ordinary ones took 2 ms, four times as long for each doubling
(`test_a_documents_colliding_keys_are_read_in_linear_time`). The table holds
positions, and an insert hands back the position a repeat displaces -- the entry
the document does not mean -- so each key is hashed once. The entries are then
covered in the document's order, so the order the clauses are asked in is the
document's, not the seed's.

A key is found among a record's names on the same bound. Up to `SMALL_OBJECT`
fields it is compared with each name, its length first and its bytes in a loop
rather than through `memcmp` (`found_by_name`, `same_name`), and past it the
plan's map is asked, whose hash reads every byte; a record whose clause reads the
keys it does not declare asks its names by the comparison too, of an object wider
than `SMALL_OBJECT`, and reads a narrower one's off the search. A record declares
no name twice, so the name a key equals is the position the map holds for it,
and the bound shows in what a walk costs and never in what it answers: the
`NamesScanned` reading names which way a record took, so the rows that hold it
run either side of the bound and its comparison is a mutant a test kills.

The key half of the question is settled before it is asked where a *lone* clause
is keyed by `str` or by anything: a parsed object's keys are strings by
construction, so such a clause admits every one of them and only its value schema
is walked. That is a smaller saving than the table -- one key-schema walk per
undeclared key rather than one allocation per object -- and the two compose.
Both are on the comparison gate's JSON document (`scripts/compare_gate.py`),
and `scripts/perf_compare.json` holds what it reads.

The value half is a field's question (`field_holds`), so a scalar value is its
type test, read from the level the map holds rather than through `member`'s
dispatch. Past `SMALL_OBJECT`, a lone clause whose value is a scalar is first
asked of every entry no field declares, the entries a later one replaces among
them: a scalar's test runs no code, so asking it of an entry the document does
not mean is unseen, and where every one holds, the ones the document means
hold. The table is then not built; a refusal is read by the procedure above,
which finds the entries the document means, so a crafted document pays one
pass more and never a quadratic one. A predicate, or any value schema that
could run code, is never asked of a replaced entry
(`test_a_predicate_sees_only_what_a_parsed_document_holds`), and a map at the
walk's bound, or after a fatal signal, is the procedure's
(`a_wide_parsed_map_of_scalars_answers_as_the_dict_it_loads_to`).

The two readings count a parsed object's keys for a length bound too
(`distinct_keys`): the dict `json.loads` builds holds a repeated key once, so an
entry counts where no entry after it repeats its key.

The Python-dict path is untouched by both: a dict key is any object, and the
reason this reading holds is that a parsed key is not.

## Recursion is guarded by value identity

`check_ref` records `(object id, definition index)` on the path. A value that
contains itself fails with `recursion_loop` rather than looping, and a chain
deeper than the unfolding bound fails with `recursion_limit` rather than
descending.

A value with no parts cannot contain itself. Where its definition alone reads it --
every reference in the body stands below a list, a set, a tuple or a dict -- its walk
enters no other pair, so none is recorded for it, and where its type tells the
answer (`Body::told` in `check/memo.rs`) it is not walked. Both are taken only where
the walk would have answered: below the trail's bound, and with the levels the body
opens free. A refusal is walked where it is reported, for its message. At either
bound the scalar is refused as any other value is
(`test_a_scalar_past_the_recursion_bound_is_refused_there`).

Counting unfoldings is not counting frames, and the walk needs both. Every level
takes one native frame, and an unfolding descends the *whole definition body*, so
a body at the construction depth bound turns 128 unfoldings into thousands of
frames — more stack than a thread has. `Ctx::descend` therefore counts the levels
themselves and refuses past `MAX_WALK_DEPTH`, with the same `recursion_limit` the
unfolding bound gives, because it is the same fact about the value. The count is
a depth rather than a total because the level is released when the frame that
took it returns, so a wide value pays for its widest child and not for all of
them.

**A stack probe at every level of the walk is refused.** Levels are not
bytes, so a thread started with less stack than its platform's default can
overflow before the bound does, and [the limits page](../guides/limits.md) says
so: explained on a thread of 128 KiB, a value a hundred lists deep ends CPython
3.15 in a segmentation fault. Reading the stack itself beside `descend`, once a
step deeper as the walk asks PyPy's check, turns that overflow into
`recursion_limit`, and it is not in: taking the stack address where a walk is
entered and comparing it at each level reads the call boundary 14.42% dearer and
twenty-five nested lists 10.39% on the 3.15 instruction gate
(`scripts/perf_gate.py --binding-boundary --binding-deep`), seven times the
ceiling that script holds those shapes to. A probe
asked by level rather than by address -- the depth compared with a ceiling the
last answer raised -- costs nothing a level and is unsound: a sibling branch
whose frames are larger reaches the same level deeper on the stack, past what
the answer read. The thread's bounds are read before a predicate is called,
on CPython before 3.14 and off musl (`room_for_python` in `check/ctx.rs`),
where no interpreter check stands between two re-entries; that question is asked where the walk
calls into Python, which costs many times more, and past a walk's first
predicate it is one subtraction and one comparison against the thread's limit
the walk keeps (`short_of_the_reserve`). A proposal starts from the
test it must pass: a value at the depth bound on a 128 KiB thread raises
`recursion_limit` on every wheel platform, and the walk shapes stay inside the
perf gate's band.

**On PyPy the walk asks PyPy's own probe**, because there the stack a C-API
call may use is the interpreter's to size: `cpyext` sizes it by the recursion
limit, and a call past it ends the process, since fetching the error it raised
is such a call too. So `descend` asks `__pypy__.stack_almost_full`, keeps
`ROOM_RESERVE` bytes below the walk free for the frames of a level and the
Python it runs -- a predicate, an `isinstance` hook, the explaining walk's
rendering -- and for raising what that raises, and refuses at `recursion_limit`
where PyPy has none (`the_interpreter_has_room` in `check/ctx.rs`). Siblings at
one depth never ask. **A yes is worth a known number of bytes.** The check says
yes while less than fifteen sixteenths of the stack is in use, and a recursion
limit of N reserves N/1000 of 768 KB, so a yes leaves a sixteenth of that below
the frame it was asked from, 48 KB at the default limit and 1.8 KB at 37. The
walk spends three quarters of it before it asks again, and where a sixteenth is
less than the reserve, proves the reserve by questions asked below itself, each
half a sixteenth past the last answered frame (`asked_at`). It asks first once
it is `ROOM_STEP` below its entry, and what a question calls is imported when
the module loads, since an import is a question's deepest call.
On CPython the probe
compiles to nothing; before 3.14 and off musl the question asked there is the
predicate's (above).
`test_a_walk_under_a_lowered_recursion_limit_stops_where_pypy_has_room` in
`tests/test_adversarial_bounds.py` holds it.

## A definition is walked once at a value

A union's branches, a meet's members and a map's clauses each read one value in
turn, and two of them can reach the same recursive definition there:
`int | list[T] | list[T | str]` reads a list's element as `T` under both list
branches. Walked as it reads, each level of the value walks the level below
once per such member -- the members' count to the power of the depth, inside
the walk's bounds, which cap the depth and not the product. A value the second
member admits pays it as well as a refused one, and so does the explaining walk,
which explains each branch of a refused union: `validate_json` takes two seconds
that way to refuse a document of 44 bytes.

The reference arm of `member` answers a definition at a value from the walk that
answered it before (`remembered_ref`), keyed by the value's address and the
definition's index, in the call's `WalkState`: `Memo` in `check/memo.rs` is a
word, the definitions entered and two flags, and the tables (`Kept`) are boxed
beside the walk's fatal signal (`Rare` in `check/ctx.rs`), so a call that keeps
nothing writes one word for them and tests one at its end. The deciding and the
explaining walks keep apart, the second with the violations it reported and the
path's length where it began, so a later walk at another path reports them at
its own. Three conditions make a kept answer the value's:

- **A walk that stopped answers only a walk with no more room.** A walk that
  decided answers any later one, one with less room included: its answer is
  the value's, so where a walk with less room would stop, the memo decides
  instead. One that stopped and refused -- at a bound, at
  a value inside itself, at one that moved -- answered for the room it had: the
  walk levels open and the definitions unfolded where it began (`Room`). Every
  answer a walk decides it decides with more room as well, so a walk with no
  more room refuses too; the refusal is kept with its room and its stop, and
  said again with the stop, so a complement or a kept walk above reads it as it
  read the walk. A value nested past the bounds stops every walk of it, so
  without this nothing would be kept for it. A room is two counts, and two paths
  can each have more of one: a walk compared by levels alone would find a stop
  where the path reaching the pair has definitions to spare, and refuse a
  member, so each pair keeps the rooms of its stopped walks that no other
  covers (`Kept`).
  A pair is walked at most once for each room its paths reach it with, which
  the two bounds cap: nearly four thousand walks a level on a map whose three
  clauses read one key through two definitions, nested past the point the
  costliest of them stops, where a value inside the bounds on every path is
  walked once. A fatal signal keeps nothing.
- **For one call.** The memo is the call's and is dropped with it.
- **A reference to each Python value it keys.** User code the walk runs -- an
  `__eq__` behind a literal, a key's `__hash__` -- can replace a list's element
  at the same length, which no size check sees; freed, the element's address
  could be a later value's. A parsed document frees nothing while it is walked.

**A definition that runs a caller's code is kept as any other.** A predicate, or a
class whose metaclass answers `isinstance`, stands for a set given from outside
([the theory page](theory.md)), and the walk of a definition at a value reads it as
one set: asked once there, it answers for every member that reaches the pair. Left
out of the memo, a recursion holding one predicate would walk each level once per
such member: under `{"do": P} | {"first": T, "then?": T} | {"first": T, "else?": T}`,
a refused value 18 levels deep would take 44 ms, where kept it takes 4 us. A
predicate that answers one value two ways has no set, and either answer is one of
its own; the folds that would need one answer everywhere stay declined
([the schema IR page](schema-ir.md)).

**A scalar is walked again, not kept, where its definition alone reads it.** A
scalar of an exact builtin type has no part, so a body naming no definition at the
value itself (`MemoPlan::alone`) walks no reference there. Each list and dict is
walked once for a definition, and that walk reads its scalars as often as the body
names one, so the walk stays linear in the value with the containers alone kept.
Keeping a scalar costs a hash insert and a reference, more than reading it: a list
of three hundred lists of twenty integers under `int | list[T] | list[T | str]`,
refused in its last, takes 2.8 times as long with each integer kept. A definition
that hands its value to another by name, in a union, a meet, a complement, a
refinement or an attribute, keeps its scalars, since a chain of such names doubles
along itself at one value.

**Remembering is armed where a member can be met again.** A hash insert and a
reference a walk are dearer than the walk of `int | list[T]`, so nothing is kept
until a node walks a value by a member after the first: `member_again` and
`again` arm the memo for that member's walk where an earlier one entered a
definition (`Memo::entered`, a count the reference arm advances) and the node's
members reach a definition in common (`MemoPlan::shares`). A member
refused by its kind enters none, so the branches of a JSON schema -- whose
list and object branches share the element definition and never read one value
twice -- arm nothing, and a schema whose union has one branch reaching the
definition never meets a second member at all. Once armed, every later walk of
the call looks the memo up, which is what lets a first member's walk find what a
second kept below it.

**A meet no definition holds arms nothing for two members.** The first member is
walked unarmed, and what the second kept is found only by a walk that comes back to
the value. A recursion comes back, each level walking the level below by both
members, so a meet in a definition's body arms, or `int | (list[T] & list[T | str])`
would double its time with each level. A meet outside every definition is walked
once for each walk of the node around it, so where two of its members share a
definition the plan leaves it out (`Shares`), and the second costs what it
costs alone. A tree of scalars is then read by its types: `dict[str, J] & J`, for
`J` the JSON values, reads a document of five thousand lists of two scalars in 3.34
million instructions, where keeping each list takes 9.39. Meets written one inside
another read the levels below them again, one time each, so no path holds more than
`UNARMED_MEETS` of them unarmed: a deeper one arms at every meet. A third member
that reaches the definition finds what the second kept, and an explaining walk reads
a union's branches again, so both arm wherever they stand
(`a_meet_no_definition_holds_arms_nothing`).

**An explaining walk says a stopped report again where its deciding walk
stops.** Past the bounds each path reaches a value with its own room, and
explaining again for each copies the path of every violation: a report of a
chain past the bounds costs twelve times its deciding walk that way. A walk finding a
report kept where its walk stopped, with more room than that walk had, asks its
deciding walk here (`stopped_again`); where that refuses and stops too, the kept
report is said again, so `validate` refuses exactly where `is_valid` does, and
what the report names is where the first explaining walk met the stop.

**What it does not reach.** A meet's full
report holds each member's failures, and where both members read one child the
report itself doubles with each level: the memo shortens the walk, and the
report is the size it is. `memo_tests.rs` beside the walk holds the memo to the
walk without it, answer for answer and violation for violation, in every mode
inside the bounds, and holds the entries a walk makes to linear in the depth and
to a constant past the bounds.

## A leaf is decided by a value's type and number

A union, a meet or a complement of scalar kinds, refinements of `int` by order
bounds whose operands are exact `int`s a machine word holds, refinements of
`float` by order bounds and steps whose operands a float holds, and refinements of
the top by order bounds that are both is a leaf
(`Leaf` and `LeafPlan` in `check/index.rs`): JSON Schema's `integer`, `(int |
Annotated[float, MultipleOf(1)]) & ~bool`, is one, and its `number` another.
Of the exact builtin types only the numbers compare with such an operand, so
`Annotated[object, Ge(0)]` is the union of its `int` and its `float` readings.
Every node of one asks a value's type before anything in it, and for a value
of an exact builtin type none runs Python or reads past the number: a
complement's inner walk decides, and a refinement's comparison and step are the
two numbers' own (`floats_compared`, and `%` over two floats, which is the
remainder `fmod` leaves). So the plan specializes the leaf to each exact type
once a validator: each kind folds to the top or the bottom, which a meet and a
union absorb, and what is left is a constant, or the test of the number --
`integer` is `true` for an `int`, `false` for a `bool` and a step for a
`float`. The general walk spends a frame on each node around the same tests,
and for the complement a settling walk of its own.

What a union of ranges leaves of one exact type is one sorted list of disjoint
ranges, the form [LN26, §6.1] gives a component of intervals (`Leaf::gathered`, over
`Leaf::IntSpans` and `Leaf::FloatSpans`): ranges that overlap are joined, and so are two
of integers with none between them, so a number is looked up by halves where a range at a
time asks each. An open end of a range of floats is the float beside it, which the range
holds, so every end is closed. A step is no range and stays a test of its own
(`a_union_of_ranges_is_one_sorted_list`, `ranges_that_touch_are_one`).

A leaf the walk meets by itself -- the whole schema, a record's field, an attribute, a
branch, a position of a tuple -- is read the same way (`leaf_alone` in `walk/scalar.rs`).
The index holds the plan of the outermost leaf of each place (`LeafIndex`, filled by
`Leaves::hold`), a refinement's, a meet's and a complement's by its node's address, and a
union's by its members', since the union's tables are asked there. Only the arms of those
four nodes ask for a plan, behind one word that says whether the validator holds any, so a
scalar, a record and a list ask nothing. A leaf is read where the levels to its deepest
type test are free below its own, and an explaining walk takes only its *yes*: a refusal is
walked, which reports it. A union that begins with a scalar kind asks the kinds' type tests
first, and holds the plans of its other branches rather than one of the whole. A
refinement every value of a container is read against has the container's reader, and holds
none. `a_leaf_standing_alone_is_read_as_the_walk_reads_it` holds the reading to the walk at
the root, in a field, among tagged records and in an attribute, for every value of the
corpus below, in every mode and from starts near the walk's bound, and a parsed record's
answer beside them, and `a_leaf_in_a_field_is_read_where_it_stands` holds where it is
taken.

A list of a leaf is read by each element's exact type and, where the type
leaves it open, its number (`leaf_list_read` in `walk/sequence.rs`, asked from
the list arm's reader after the readers of a union of scalars and of a named
tuple decline, and only where the index holds a reading: a test of the
index's one word keeps those readers' tail calls for a validator holding
none, and a union of scalar kinds, which has its reader, holds no plan). An element the plan admits is admitted, as the walk
admits it and records nothing of it; one it refuses is refused where the walk
explains nothing; and every other -- a subclass, another type, an `int` past a
word whose number the leaf reads, a refusal a walk that explains reports -- is
walked at its position in the walk's own mode. The reader takes a list only
where the levels to the leaf's deepest type test are free below the list's
(`LeafPlan::levels`), so the walk could not stop on an element the plan
decides. `a_list_of_leaves_is_read_as_the_walk_reads_it` in
`check/walk/interpreter.rs` holds the verdict, the stop, the moves, a fatal
signal and the report to the general loop's for each leaf of a corpus over every
exact type, subclasses and numbers at the edges of a word, of the floats and of a
step, and a list that moves, and `a_list_of_leaves_is_read_where_its_levels_are_free`
where it declines. In `tests/test_universe.py`,
`test_a_list_of_numbers_holds_what_its_numbers_set_holds` holds a list of
every number set the universe's tests build to its members, computed from the set's
bounds, steps and connectives by Python's operators, and
`test_a_number_set_holds_its_values_wherever_it_stands` holds the set to them at the
root, in a field, at a position, among branches and in a container.

A parsed array of a leaf is read the same way (`leaf_array_read`, behind the
parsed array's test of its element's tag, a meet and a complement among the
tags): an item's tag is its exact type, as `json.loads` builds it, and its
number is in hand, so an integer past a machine word whose number the leaf
reads is the one item the walk takes. `a_parsed_array_of_leaves_is_read_as_the_walk_reads_it`
holds it to the general loop, and
`test_a_document_of_numbers_reads_as_the_list_it_parses_to` to the list the
document parses to. A parsed value is not read as a tree of scalars, though its
tags would serve: the reference's arm asks its value whether it is a Python one
before it asks the reading, and without that test the profiled wheel laid
`member` out anew, a list nested twenty-five deep, which enters no reference,
reading 12% more cycles on CPython 3.15, its frontend stalls three times as
many.

A mapping of `str` keys to a leaf, `dict[str, integer]`, is read the same way
too (`leaf_dict_read` in `walk/record.rs`): the index plans the value of a
mapping's one `str` clause as it plans a list's element, and each entry's key
is asked to be an instance of `str` and its value read by its type and number,
a value no type settles walked from the mapping's level, where the scan walks
it. A walk that explains reads the scan, which reports a refused entry by its
key and keeps what a union's deciding pass asks.
`a_mapping_of_leaves_is_read_as_the_walk_reads_it` holds it to the scan in every
mode, and `a_mapping_of_leaves_is_read_where_its_levels_are_free` where it reads.

One scalar kind under bounds, a refinement or a meet of them, is read once for a
mapping's values and for a parsed array's items too, as it is for a list's elements:
`Bounded` in `check/walk/scalar.rs` is that reading, a range of machine words, an
interval of floats, or a range of lengths beside one pattern, and `bounded_meet_list`,
`bounded_dict_scan` and `bounded_array_read` ask it of each value. A value it says
nothing of -- a subclass, another type, an integer past the word -- is walked from the
container's level, and the reading is taken where the three levels to the kind's type
test are free below that. A parsed object past `SMALL_OBJECT` entries is asked it of
every entry in one pass (`bounded_entries_hold`), as it is asked a scalar's test: a bound
runs no code, so an entry a later one repeats may be asked, and the table of the last
entries is built only where one is refused. A tuple's elements are left to their walk,
which the tests hold the readings to.
`a_mapping_of_bounds_is_read_as_the_walk_reads_it` holds a mapping to the walk of a tuple
of its values, `a_parsed_value_under_bounds_answers_as_the_object_it_loads_to` a parsed
value, alone and in each container, to the walk of what `json.loads` builds, and
`bounds_are_read_once_where_their_levels_are_free` where the reading is taken.

A leaf may hold a reference to a tree of scalars (`Leaf::Tree`): a keyword's guard
met with the JSON values is one, `(~NUMBER | Annotated[int, Ge(0)] |
Annotated[float, Ge(0)]) & J`, and so every `not`, `if` and `then` it writes. Over
a scalar the reference is the tree's leaves' answer, specialized with the rest of
the leaf, and over a list or a dict the tree reads on it is the walk's
(`Leaf::Walk`): an element the rest of the leaf does not settle without it is
walked at its position, and no number is read for it. The reference's own level
counts in the plan's levels. A reader takes such a plan only where the trail is
below its bound and no memo is armed (`leaf_reads_here` in `walk/scalar.rs`): the
tree's walk pushes a pair on the trail, which stops it at the bound, and an armed
walk keeps the tree's answer and the reach it notes. The list's and the parsed
array's readers hand such a plan to a loop of their own (`tree_leaf_list_read`,
`tree_leaf_array_read`, asking `tree_leaf_admits` and `tree_json_leaf_admits`):
the test of a container the tree reads on, inlined into the loop over a plan of
scalars alone, laid that loop out 4% dearer in cycles at the same instructions, a
list of a thousand integers against `integer` and of a thousand floats against
`number` alike, in two builds of one tree; the mapping's reader asks
`tree_leaf_admits` of every plan, and reads level. The reading enters no
definition, where the walk enters the tree at each element whose walk reaches the
reference; that count decides only which later member a walk keeps, which answers
alike either way. `a_list_of_leaves_holding_a_tree_is_read_as_the_walk_reads_it`
holds five such leaves to the general loop over the tree corpus -- every exact
type, subclasses, containers, cycles, chains to 128 deep, values that move, and
parsed arrays -- from starts at both bounds in every mode, and
`a_leaf_holding_a_tree_is_read_where_its_walk_could_not_stop` holds where each of
the three readers declines. In `tests/test_universe.py`,
`test_a_list_of_numbers_met_with_the_universe_holds_what_both_hold` holds a list of
every number set met with the JSON values, and its complement, to the members of both.

## A tree of scalars is read by each value's type

A definition whose body is a union of leaves refusing every list and dict, a
list of the definition and a mapping of `str` keys to it is a tree of scalars
(`TreePlan` in `check/index.rs`): the values `json.loads` returns,
`recursive(lambda j: None | bool | int | str | list[j] | dict[str, j] |
Annotated[float, Ge(-inf)])`, are one, the universes page's spelling with its
numbers a meet another, and `recursive(lambda t: int | list[t])` a third. Every
member asks a value's type before anything in it, so the general walk spends a
reference, its pair on the trail, the union's level and a branch per member
around a question the value's exact type answers, and a float walks both
containers' members before the refinement the union sorts last. `tree_member` in
`check/walk/tree.rs` asks the exact type once: a scalar is the leaves' answer
for its type and number, and a list or a dict enters its pair on the trail and
reads what it holds the same way, against the count its scan took. A leaf that
admitted a list or a dict would decide the container without reading it, so a
tree's leaves refuse both.

**Its answer is the walk's, because it settles only what the walk could not
stop on and runs no Python for.** A value of an exact builtin type is read here
where the levels to its deepest type test -- the union, and its leaves' own --
are free and its pair is below the trail's bound. Any
other value -- a subclass, a parsed value, a container inside itself, a value
near either bound -- is handed to the general walk at the level and with the trail
that walk would hold there, so it stops, records and runs Python as it would
have, and a container that moves is a move. The reference's arm asks for the
reading in the plain fast walk alone. A walk that explains or settles a
complement reads the definition generally. In a walk with a memo armed the
reading takes a scalar alone (`kept_scalar_read`): a kept walk reads how deep
the walks inside it reached, which the reading of a container does not count,
so kept beside it, an answer would claim a room no walk measured, and a deeper
walk of the same pair would take it where the walk stops. A scalar's walk
enters no reference below it, so its reach is its reference's own, which the
reading notes as `remembered_ref` notes it (`note_scalar_reach`); a container
is walked, so it is kept, and a deeper meet reaching the definition at it finds
it rather than reading it whole again. The index holds no plan on `PyPy`, where
a level the walk opens asks the stack probe the reading would pass.

`a_tree_of_scalars_is_read_as_the_walk_reads_it` in `check/walk/interpreter.rs`
holds the verdict, the stop, the moves, a fatal signal and the report to the
general walk's in every mode, for six trees, over a value of every exact type
and a subclass of each, at the root and inside each container, from starts at
both bounds; `an_armed_memo_reads_a_tree_of_scalars_as_the_walk_does` holds the
memo's half, `an_armed_memo_keeps_what_the_walk_keeps_where_the_readers_read`
every answer a kept walk over the readings leaves, its deepest room included,
to the general walk's, and `a_tree_of_scalars_is_read_as_far_as_the_bounds_let_it`
how far down a chain the reading reads, which no verdict shows.

**A list or a mapping of the definition is read the same way.** `list[J]`
and `dict[str, J]`, `J` the tree, are the arrays and the objects of the
JSON values, and there each value reached the reading through its own
reference's arm and the reading's entry. `tree_list_read` and
`tree_dict_read` ask the bounds once, as each value's reference would ask
them -- its level one below the container's and its pair below the trail's
bound -- and read each value as `tree_member` does at that level, a
mapping's key an instance of `str` as the scan asks it; a value the reading
declines is walked whole from the container's level, where the loop and the
scan walk it. They read the fast walk, as `tree_member` does, and a memo
armed for one value's walk is put back when it returns, so a list's reading
holds for every value. In a walk with a memo armed they read the scalars
alone (`kept_list_read`, `kept_dict_read`), noting the reach of the values'
references once for the container, and walk every other value. A union's
deciding pass keeps what a mapping's scan admitted, and it runs in a walk
that explains, which the mapping's reader declines.
`a_list_of_a_tree_is_read_as_the_walk_reads_it` and
`a_mapping_of_a_tree_is_read_as_the_walk_reads_it` hold both to the general
loop's and scan's answers in every mode from starts at both bounds, and
`a_list_of_a_tree_is_read_where_each_element_would_be` and
`a_mapping_of_a_tree_is_read_where_each_value_would_be` where each reads.
Each keeps the exact type of the last value its tree's leaf admits whatever
the number (`Seen`), so a list or a mapping of one such type pays one
comparison of a type pointer a value. A type whose number the leaf reads is
read every time, and the tree's own containers keep none: a value of a tree
is as often a container as a scalar, and the type missed at every other
value. `a_scan_admits_a_value_by_its_type_where_the_leaf_decides_it` holds
what it keeps.

## The limit

**JSON has no tuple.** `json.loads` produces a list, so the JSON path has no
tuple arm and a tuple schema rejects an array whatever its elements are. It is
the one place the two input paths deliberately decide differently, and it is
pinned by a case.

**The walk is where an accept can be wrong, and a line floor does not see
that.** Its adequacy is measured by mutation, over the value corpus in
`crates/valgebra-py/src/check/walk/interpreter.rs`, compiled under the
`interpreter-tests` feature that embeds the interpreter;
[the testing page](testing.md) owns what that measures and what it skips.
