# How inputs are checked

This page is for developers. A user needs only the rules in
[The Python port](port.md#which-numbers-are-taken): msoaxon takes plain
numbers and its own objects, and refuses everything else by name before
anything runs. This page says where each check is made, how the checks are
tested, and what they do not cover.

## msoaxon's own objects

An object that holds numbers is checked if it is an object of one of msoaxon's
own classes, the class itself: `Event`, `Inhibition`, `PairSource`, `Fixed`,
`SynParams`, `Relative`, `Spike`, `Multi` and `Two`. A number in it that is not
plain is refused before anything is computed with it, also one that was set
after the object was made. What is checked, and where:

- An `Event`: all five fields, by every function that computes with it,
  whatever holds the events: a list, a tuple, a deque, a named tuple, an
  iterator, an array of objects, what a source of your own hands back, or an
  object of a class of your own (a `SynParams`-like object, a source derived
  from `Fixed`, a list class). A `SynParams` and a `Fixed` also check the
  `Event`s that they are given when they are made, if a list or a tuple holds
  them (another holder may be an iterator, which a look would use up: its
  events are checked by the run or the call that reads them).
- A `SynParams`: its numbers when it is made, and again by every run.
- An `Inhibition`, a `PairSource` and a `Relative`: when made, when a
  function is given one, and where its fields are read (a `PairSource` at
  each call of it: a search calls it many times, and a function of yours may
  have changed it in between). An `Inhibition` itself is checked also when
  a source of a class of your own derived from `PairSource` holds it.
- A `Spike`: all three fields, by `site_fractions`.
- A `Multi` and a `Two`: when made. A cell is frozen; a `node` that was
  forced to another value afterwards is refused by the function that is
  given the cell.

Each function computes with what it read and checked, never with a second
look at the object. It
reads a `SynParams`, a `PairSource` (with its `Inhibition`) and a cell into a
copy of its own, checks the copy and uses the copy; it reads an `Event`, an
`Inhibition` in a source of yours, a `Relative` and a `Spike` field by field
into values of its own, checks those and uses those. So code of yours that
runs in between (a property of another object in the same list, a source
that a search calls) and changes the object does not reach the computation:
either what was read is used, or the next function that reads the object
refuses what it finds. `spike_probability` goes through what holds the
events twice, once for the onsets and once for the trial; an `Event` is then
read and checked at each of the two by itself, and nothing of one is paired
with the other. Every field of a `Multi` and of a `Two` (the `v0`, the `tol`,
the `node`, the `morph`, the `membrane=` and `params=` settings) is checked
again, as when the cell was made, by every function that is given the cell,
before a stored membrane is looked up.
Your object is never changed, and the events inside a
`SynParams` or a `Fixed` stay your objects. What a `Fixed` or a search hands
back for an `Event` are new `Event`s (with the amplitude or the jitter
applied).

## How the checks are tested

The rule for
[objects of your own classes](port.md#what-holds-for-objects-of-your-own-classes)
is tested, not only said. Of the 4,609 calls in
`tests/field_read_counts.py`, 830 are refusals with checks of their own.
`tests/test_field_read_counts.py` compares the other 3,779 with a stored record
of the result and the class of the error, and 1,907 of them also with the exact
number of readings of each field. The record was made twice, by the code before the checks of
this section (#431) and by the code with them:

- 416 calls with derived classes whose fields count their readings,
  look-alike classes and dataclasses (frozen and not), classes with a
  `__call__` of their own, one object given twice, cells and spikes of a
  derived class, and pools of threads and of processes. 409 of them are made
  four times: as they are; with every unused field raising; with every unused
  field changing the object; with dunder methods that raise. The 7 with a
  pool of processes are made once.
- 3,376 calls, each made once. 3,368 have one field set after the object was
  made: every field of every class, in a derived class and in a look-alike,
  set to a `Fraction`, `True`, text and a masked array, in every function
  that takes such an object. Eight give a class that says it is NumPy's or
  Python's own (`__module__`).
- 817 calls, each made once, with what is no object with fields (43 kinds:
  numbers, text, containers, iterators, functions, a module, a class, and
  stand-ins for a pandas Series and data frame) given as the `syn`, the
  `inh`, the `criterion`, the cell and one of the events.

Of the first 3,792, the result, the class of the error and the number of
readings of each field are the same without the checks and with them, also
in the 2,092 calls that fail on both, except in 552 calls, which end at one
of the refusals that
[The Python port](port.md#what-holds-for-objects-of-your-own-classes) names:

- A value of your object goes into an `Event` that msoaxon makes. A
  `PairSource` makes its EPSGs and its IPSG as `Event`s, of its own fields
  and of its `Inhibition`'s, and an `Event` refuses a number that is not
  plain: `(g of Event())`.
- A value of your object goes into a public function as a plain argument: a
  cell's `v0` and `tol` are the model's arguments of those names, and the
  criterion that a `Relative`'s `fraction` gives is the runs' criterion:
  `(tol of two_cpt())`.
- Where a number or a `Relative` is expected (`criterion`), an object that
  only looks like a `Relative` is refused when the call is entered, like any
  other value that is no plain number, with a `NotPlainError`.

In each of the 552 the error is the refusal of a value that is no plain
number, and it names that argument; each call's refusal (its class, the
argument, the function) is recorded and asserted for that call, and the
comparison fails for a difference anywhere else. In 129 of the 552 a field
is read less often, because the call ends earlier; in the other 423 every
field is read as often. In 482 more calls only the text of the error
differs: it ends with the function that you called, `... (events[0] of
step_fires())`. Its class is the same.

Of the 817 calls, 300 receive a named refusal for the `syn` (102), the `inh`
(80 and, with both `dt_inh` and `inh`, 22 more) or the `criterion` (96).
Every call in which it is the cell or one of the events has the same outcome
without the checks and with them, and so has every call with a
Python-defined function, a `functools.partial`, a module, a class or a list
iterator as the `syn` or the `inh`; as the `criterion` each of these is
refused by the rule for plain arguments above, with a `NotPlainError`.

For a run the record also holds where the trace spikes, exactly.
`tests/test_event_holders.py` gives an `Event` with a number that is not
plain to every function that takes events, in every kind of holder, and
wants the refusal each time; `tests/test_nested_own_objects.py` does the
same for an `Event`, an `Inhibition` and a `Spike` inside an object of a
class of the caller's, and changes an `Event` between its check and its use.
A further test reads msoaxon's source for every read of a field of an input
object, fails on one that is not listed with its reason, and counts that a
function which reads an object of msoaxon's own class reads each field once
(`tests/test_field_reads.py`).

## What is taken as a syn or an inh

Three things hold for msoaxon's own classes and plain values. Only `None`
is the default `syn` and the default `inh`: `""`, `0`, `{}` and `False` are
refused. What is refused as the `syn` of a
run (`msoaxon.run`, `mso_axon`, `two_cpt`) with "syn must be a SynParams",
and as the `inh` of `coincidence_window` and `spike_probability` with
"inh must be an Inhibition", is an object whose class is itself (not a
class derived from it, and not what a class says of itself) one of a
written list of kinds of Python's and NumPy's own. An object of such a
kind can hold no attribute and none can be read through it, so that none
could ever have had the fields: a number of any kind (a bool, an int, a
float, a complex number, a `Decimal`, a `Fraction`, a NumPy scalar), text,
bytes, a bytearray and a memoryview, a list, a tuple, a dict and its
views, a set, a frozenset, a `deque`, an `array.array`, a NumPy array, a
range, a slice, a built-in function, a bare `object()` and a generator.
The list of built-in kinds includes built-in functions and built-in
methods such as `[].append`. A bound method of a Python-defined function
is not on it: fields can be read through its function. The
six msoaxon input classes `Event`, `Fixed`, `Inhibition`, `PairSource`,
`Relative` and `SynParams` are handled separately. An object of one of
those exact classes given in the wrong role (an `Event` as the `inh`) is
refused by name.
Everything else is used as it is, whether it has the fields or not:
`syn or SynParams(...)`, then its fields are read. msoaxon asks nothing of
such an object before that, so none of your code runs earlier.
That includes every class derived from `SynParams` or `Inhibition`, a
function, a `functools.partial`, a module, a class and a bound method
(each can have the fields), a NumPy ufunc, every iterator but a generator
(of a list, a `map`, a `reversed`, one of your own), an array class of
your own, an object whose `__getattr__` supplies the fields, a class of
yours derived from `list` or `tuple` (a named tuple) and what pandas hands
out. What happens without the fields depends on the object: most fail
with Python's `AttributeError` for the
field that is missing (`iter([1.0])`, a function); one that says it is
false is replaced by the default and runs (an array class of yours with
one zero in it); an array class with two elements fails with NumPy's
`ValueError`, because it cannot say whether it is true. The
refusal by name is for these arguments only: `synaptic.synaptic(0)`
and a `PairSource(inh=0)` that is called fail with Python's
`AttributeError` for the field that is missing.
Events given
as an iterator in a `SynParams` or to `event_arrays` are read once, so the
check does not use the iterator up. And a field of a `SynParams` that the
chosen stimulus does not use decides nothing: a run with a step does not
fail for an `epsg_tau` that no EPSG could have.

## Known limits

The known limits of the checks, where code of your own can still run while an
error is written or an input is read (nothing of it reaches a result):

- An argument that is no number (a cell, a morphology, a model type or another
  option) is refused by its own check, and that may show the value as `repr()`
  writes it and compare it with `==`. `Multi(morph=0)`,
  `multi.membrane(-68.0, morph=0)` and `multi.mso_axon(..., morph=0)` refuse
  the argument. The same applies to an empty string. An object of a
  caller-defined class that evaluates to false selects the default.
- What holds input objects is read as Python reads it: a field by attribute
  access (a property of your class runs), a holder that is no list or tuple (a
  deque, a named tuple) by `tuple(...)`, and keywords by `dict(...)`. An error
  raised there comes out as it is, without the argument's name.
- An array of bools, complex numbers or text is shown as NumPy writes it,
  unless NumPy's print options name a `formatter` or an `override_repr`: then
  only its dtype and shape are shown.
- A list or an array that your own function changes in place while a search
  that was given it is running, and a change to msoaxon's own classes, are
  outside all of this.

## How a membrane and a morphology are checked

**The fields of a `Membrane` and of a `Morphology` are checked as plain
values** (#487), in an object of one of these two classes itself: when it is
made (by the class, by `dataclasses.replace`, by `multi.membrane()`,
`with_dendrites()` and `with_axon()`), and again by each public function that
is given one, because a field can be set on the object afterwards. Built-in
operations capture an exact cell and its exact morphology before revalidating
the cell's settings or consuming labels or events. In `run`, the library also
captures explicit membranes and morphologies before its keyword checks. Other
public functions can hash caller-defined keyword names in their
argument-validation decorators before capturing the cell (#519).
A morphology supplied both directly and through a membrane is read once. A
nested operation captures its own arguments independently.

Built-in work submitted to a caller's executor gets new exact membrane and
morphology objects with separate numeric storage. The cache can supply a
previous equal cell's morphology. A task can therefore retain another
caller's key objects or subclass instance. This can prevent process
submission or affect a later calculation (#519, for 2.1). Custom
callbacks receive the caller's own arguments.

*The limit of this.* The two paragraphs above cover what msoaxon is given
and what it hands on as arguments. They do not cover a change to an object while a run that was given it is in flight; code
that runs while Python itself binds a call's arguments, before msoaxon is
entered; objects reached through a traceback or a frame; or a change to
msoaxon's own module values, such as `multi.LUMPED`.

Numeric arrays are copied by value in C order, preserving their
dtype, shape and values. So are a 0-d array, the numbers in a list and
inside gate fits, and the three arrays of a scipy `csc_array`: the operation
computes with its own checked copy, and its cache keys use the copy's values,
so a change to the original object after an earlier use is seen by the
next call. A cached membrane may retain its checked
morphology. The cache tells an exact morphology from an object of a class of the
caller's by the identity of the class, a plain whole number: a class can
define hashing and equality of its own (in a metaclass), and the cache calls
neither, so no such method can receive the cached copy. A list, a tuple or a
named tuple nested more than 64 deep in a field (`fits`, `y0_gates`,
`settings`, `key`) is refused by name, when the object is made and when it is
read: none is used without being examined and copied. Every number, the
depth of nesting and the dtype of every array, of all the objects of a call
(a membrane's morphology too), are checked before anything is converted, and
so before any labels are read: an array of another dtype is refused by its
name whatever the labels do. A sparsity pattern is converted after these
checks, and that can follow the labels of another object of the same call.
A number given as a 0-d array is copied when the object is made:
the object holds an equal 0-d array of its own, not the one that was given.
The error names the field and the class (`rate of Membrane()`):

- a number field (`rate`, `ih_rate`, `v0`, `na_act_vhalf`, `na_act_k`,
  `ih_vhalf`, and `n` of a morphology) must be one plain number: a Python
  `int` or `float`, a NumPy integer or floating scalar, a 0-d
  `numpy.ndarray` of such a dtype, or `synaptic.DefaultTEnd`. Text (`rate="2"`), a `Fraction`, a
  `Decimal`, a complex number, an object with `__float__`, `True`, a masked
  value, a 0-d array of a class derived from `numpy.ndarray`, `None`, and a
  list, a tuple or an array of one number are refused. `n` must also be whole
  in value, judged in the number's own kind: `45.5` is refused, `45.0` is
  taken, and so is an `int` of any size. An accepted scalar keeps its original
  representation, including `synaptic.DefaultTEnd`. The check does not convert
  it to a Python `float` or `int`;
- an array field must be a `numpy.ndarray` itself, or a list or a tuple of
  plain numbers; its dtype is checked (float64, or integers for
  `parent`, `child`, `lateral` and `medial`, which number compartments),
  also for an array set on the object after it was made. A masked array, an
  array of a class derived from `numpy.ndarray`, a generator, text, and a list
  that holds `True` or a `Fraction` are refused. So is a `jac` that is no
  scipy sparse array or matrix and no plain array or list of numbers or bools,
  and a scipy `csc_array` whose `data`, `indices` or `indptr` is no plain
  array (a masked one), whose shape is no tuple of whole numbers, or that
  scipy cannot make again from those parts (index arrays that do not fit
  each other). Such a pattern is refused when the morphology is made, and
  when a membrane is made of a morphology that holds it.
  `None` is taken only where it is the field's default (`lateral`, `medial`,
  `g_m`, `v_rest`, `y0_gates`): a required array and the `jac` are refused as
  `None`;
- `reversals` and `y0_gates` must be a tuple or a list itself, or a
  `numpy.ndarray` itself of numbers: each of the reversals `None` (the marker
  of a reversal that was given) or one plain number, each of `y0_gates` as an
  array field. A deque, a generator, a masked array, an array of objects and
  a holder of a class of your own are refused before they are read. An
  array of reversals must have at least one dimension and one element per
  entry along its first axis. The number of reversals is not checked here;
- the numbers in `fits`, when it is a `constants.GateFits` itself, are plain
  numbers, with `None` only where the default fits hold it (`two_gate`, `e_h`,
  `ih_axon`). The `morph` of a membrane must be an object that can be a
  morphology: `0`, `""`, `False`, a list and `None` are refused by name, and
  a membrane is not made of a `Morphology` itself that would be refused;
- Where `mem` or `morph` is optional, only `None` selects the default. The
  cell and membrane builders, `multi.mso_axon`, and `msoaxon.run` with a
  `Multi` reject built-in values such as `0`, `False` and empty text by name.

An object of a class of the caller's, derived from `Membrane` or `Morphology`
or only like one, is outside this and is used as it is: its fields are not
checked, a field may be read more than once (a property of it runs each
time), it keeps every attribute of its own, and one that is false to
Python is taken as not given. `labels`, `key`, `settings` and `chain` are not
checked as numbers; a `fits` that is no `GateFits` itself is used as it is.
