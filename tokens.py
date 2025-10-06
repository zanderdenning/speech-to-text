import string

CHARSET = " " + string.ascii_lowercase
BLANK = len(CHARSET)
CHARACTERS = len(CHARSET) + 1
CHAR_LIST = list(CHARSET) + ["$"]

def text_to_ids(text: str) -> list[int]:
    return [(CHARSET.index(c) if c in CHARSET else 0) for c in text.lower()]

def ids_to_text(ids: list[int]) -> str:
    return "".join([CHARSET[i] for i in ids if i != BLANK])