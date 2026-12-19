import re

STOP = set("""a an the of to in on for and or is are was were be been it this that these those with as at by from
what which who whom how when where why do does did can could should would will you your i we they he she
about into over under than then there their its not no yes if""".split())

_tok = re.compile(r"[a-z0-9][a-z0-9\-_.]*[a-z0-9]|[a-z0-9]")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps identifiers like 'e-4021' or 'x200' whole."""
    return _tok.findall(text.lower())


def content_terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOP]
