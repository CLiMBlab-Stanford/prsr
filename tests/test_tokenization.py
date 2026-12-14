import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from prsr.tokenization import Ptb, PtbModelBlocks, Token, tokenizer

SED_SCRIPT = Path(
    os.environ.get(
        "PRSR_PTB_TOKENIZER_SED",
        "/juice6/u/nlp/climblab/code/extended_penn_tokenizer/ptb_tokenizer.sed",
    )
)

LINES = [
    'He said, "I can\'t go." ',
    "The U.S. economy grew 3.5% in 1989, to $1,234 (adjusted).",
    "Don't worry -- it's fine... isn't it?",
    "'Tis the season; we'd gone, they'll come, you're here, I've seen.",
    "O'Neill's '90s band, AT&T, and 3:30 p.m. meetings [sic] {x} <y>",
    "I cannot, gonna, gotta, lemme, wanna, gimme, more'n, d'ye, 'twas.",
    "WON'T THEY'RE WE'VE I'M HE'S YOU'LL",
    '"Quoted" (and "nested") text ends with Corp.',
    "a,1 y, z!",
    "tab\tinside and trailing.\t ",
    "  leading spaces",
    "",
    "don’t “curly” quotes",
    'end with quote."',
    "end with paren.)",
    "x''y ``z'' 'q'",
]


def sed(lines: list[str]) -> list[str]:
    result = subprocess.run(
        ["sed", "-f", str(SED_SCRIPT)],
        input="".join(f"{line}\n" for line in lines),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "LC_ALL": "C.UTF-8"},
    )
    return result.stdout.split("\n")[: len(lines)]


needs_sed = pytest.mark.skipif(
    shutil.which("sed") is None or not SED_SCRIPT.is_file(),
    reason="needs sed and ptb_tokenizer.sed (set PRSR_PTB_TOKENIZER_SED)",
)


def random_lines(count: int, seed: int = 0) -> list[str]:
    alphabet = list("aAnNtTsSdmlLrReEvV .,;:'\"`()[]{}<>?!-0123456789$%&@#\t") + [
        "'s",
        "n't",
        "'ll",
        "...",
        "--",
        "cannot",
        "Gonna",
        "'Tis",
        "U.S.",
    ]
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30))) for _ in range(count)]


@needs_sed
def test_ptb_mb_matches_sed_on_hand_written_lines():
    tok = PtbModelBlocks()
    assert [tok.sed(line) for line in LINES] == sed(LINES)


@needs_sed
def test_ptb_mb_matches_sed_on_random_lines():
    lines = random_lines(5000)
    tok = PtbModelBlocks()
    for line, expected in zip(lines, sed(lines), strict=True):
        assert tok.sed(line) == expected, line
        assert " ".join(tok.tokenize(line).forms) == expected.rstrip(" "), line


@pytest.mark.parametrize("kind", [PtbModelBlocks, Ptb])
@pytest.mark.parametrize("line", [*LINES, *random_lines(2000, seed=1), "a\nb c.\n\n'd"])
def test_tokens_rebuild_the_input_and_their_spans(kind, line):
    tokenization = kind().tokenize(line)
    assert tokenization.text() == line
    position = len(tokenization.prefix)
    for token in tokenization.tokens:
        assert token.start == position
        assert token.text == line[token.start : token.end]
        assert token.form
        assert token.end > token.start or token.form == "."
        position = token.end + len(token.suffix)
    assert position == len(line)


def test_ptb_mb_tokens():
    tokens = PtbModelBlocks().tokenize('He said, "I can\'t (go)."').tokens
    assert tokens == (
        Token(0, 2, "He", "He", " "),
        Token(3, 7, "said", "said", ""),
        Token(7, 8, ",", ",", " "),
        Token(9, 10, '"', "``", ""),
        Token(10, 11, "I", "I", " "),
        Token(12, 14, "ca", "ca", ""),
        Token(14, 17, "n't", "n't", " "),
        Token(18, 19, "(", "-LRB-", ""),
        Token(19, 21, "go", "go", ""),
        Token(21, 22, ")", "-RRB-", ""),
        Token(22, 23, ".", ".", ""),
        Token(23, 24, '"', "''", ""),
    )


def test_lines_are_tokenized_separately():
    tokenization = PtbModelBlocks().tokenize("  Corp. ran.\nIt rose.")
    assert tokenization.prefix == "  "
    assert tokenization.forms == ["Corp.", "ran", ".", "It", "rose", "."]
    assert tokenization.tokens[2].suffix == "\n"


def test_tokenizer_specs():
    tok = PtbModelBlocks()
    assert tok.spec() == {"name": "ptb-mb", "version": 1, "parameters": {}}
    assert isinstance(tokenizer(tok.spec()), PtbModelBlocks)
    assert isinstance(tokenizer("ptb-mb"), PtbModelBlocks)
    assert tokenizer(Ptb().spec()).spec() == {"name": "ptb", "version": 1, "parameters": {}}
    with pytest.raises(ValueError, match="unknown tokenizer"):
        tokenizer("nope")
    with pytest.raises(ValueError, match="version 2"):
        tokenizer({"name": "ptb-mb", "version": 2})


def ptb(line: str) -> list[str]:
    return Ptb().tokenize(line).forms


@pytest.mark.parametrize(
    ("line", "forms"),
    [
        # Quotes: direction from position, `` and '' forms.
        ('He said "go" now', ["He", "said", "``", "go", "''", "now"]),
        ("``Go,'' he said", ["``", "Go", ",", "''", "he", "said"]),
        ("'Hi,' she said", ["`", "Hi", ",", "'", "she", "said"]),
        # Word apostrophes stay; 'Tis splits as PTB does.
        ("O'Neill's '90s 'em 'cause", ["O'Neill", "'s", "'90s", "'em", "'cause"]),
        ("'Tis 'twas", ["'T", "is", "'t", "was"]),
        ("the players' union", ["the", "players", "'", "union"]),
        # Contractions and split words.
        (
            "I can't, we'd, they'll, you're, I've, I'm",
            [
                "I",
                "ca",
                "n't",
                ",",
                "we",
                "'d",
                ",",
                "they",
                "'ll",
                ",",
                "you",
                "'re",
                ",",
                "I",
                "'ve",
                ",",
                "I",
                "'m",
            ],
        ),
        (
            "WON'T cannot gonna gotta wanna gimme lemme more'n d'ye",
            [
                "WO",
                "N'T",
                "can",
                "not",
                "gon",
                "na",
                "got",
                "ta",
                "wan",
                "na",
                "gim",
                "me",
                "lem",
                "me",
                "more",
                "'n",
                "d'",
                "ye",
            ],
        ),
        # Commas: split at the end of a line and before digits, not inside numbers.
        ("a,1 y, $1,234 z,", ["a", ",", "1", "y", ",", "$", "1,234", "z", ","]),
        # & and : inside words and times stay; elsewhere they split.
        ("AT&T at 3:30: R & D", ["AT&T", "at", "3:30", ":", "R", "&", "D"]),
        ("a;b c?d #1 50% x@y", ["a", ";", "b", "c", "?", "d", "#", "1", "50", "%", "x", "@", "y"]),
        # URLs and e-mail addresses stay whole.
        (
            "see https://x.org/a?b=1&c=2, or me@x.com.",
            [
                "see",
                "https://x.org/a?b=1&c=2",
                ",",
                "or",
                "me@x.com",
                ".",
            ],
        ),
        # Any whitespace separates tokens.
        ("tab\tsep\u00a0nbsp", ["tab", "sep", "nbsp"]),
        # Unicode punctuation.
        (
            "don’t “quote” ‘single’ — dash… end",
            [
                "do",
                "n't",
                "``",
                "quote",
                "''",
                "`",
                "single",
                "'",
                "--",
                "dash",
                "...",
                "end",
            ],
        ),
        (
            "a--b (c) [d] {e}",
            ["a", "--", "b", "-LRB-", "c", "-RRB-", "-LSB-", "d", "-RSB-", "-LCB-", "e", "-RCB-"],
        ),
        # Only the final period splits; abbreviations keep theirs and gain a "." token.
        ("Mr. Smith went.", ["Mr.", "Smith", "went", "."]),
        ("He moved to the U.S.", ["He", "moved", "to", "the", "U.S.", "."]),
        ("He works at Acme Corp.", ["He", "works", "at", "Acme", "Corp", "."]),
        ("It opened at 9 a.m.", ["It", "opened", "at", "9", "a.m", "."]),
        # Currency prefixes, %-compounds, and the pound sign as WSJ writes them.
        ("US$5 and C$ 3, $4", ["US$", "5", "and", "C$", "3", ",", "$", "4"]),
        ("an 80%-owned unit, up 5%", ["an", "80%-owned", "unit", ",", "up", "5", "%"]),
        ("(£1.3bn) £20m", ["-LRB-", "#", "1.3bn", "-RRB-", "#", "20m"]),
        ('It ended."', ["It", "ended", ".", "''"]),
        ("Wait...", ["Wait", "..."]),
        ("placed by Acme Corp.:", ["placed", "by", "Acme", "Corp.", ":"]),
    ],
)
def test_ptb_rules(line, forms):
    assert ptb(line) == forms


def test_ptb_abbreviation_adds_a_zero_width_period():
    tokens = Ptb().tokenize("in the U.S.\n").tokens
    assert tokens[-2] == Token(7, 11, "U.S.", "U.S.", "")
    assert tokens[-1] == Token(11, 11, "", ".", "\n")


def test_ptb_lines_are_sentences():
    assert ptb("It rose.\nU.S. stocks fell.") == ["It", "rose", ".", "U.S.", "stocks", "fell", "."]
