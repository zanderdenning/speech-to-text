#!/usr/bin/env python3

from tokens import *

class PrefixFrequencyTrie:

    children: list["PrefixFrequencyTrie"]
    valid: bool

    def __init__(self):
        self.children = [self] + [None] * (len(CHARSET) - 2)
    
    def add(word: str):
        pass