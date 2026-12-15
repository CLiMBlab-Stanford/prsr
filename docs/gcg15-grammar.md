# The gcg15 grammar

Generalized categorial grammar as written by the ModelBlocks gcg15 reannotation.

Ruleset version `draft`, digest `6c158fffd81b`. This page is generated from the ruleset file; edit that file, not this page.

A category is a base followed by features. Each feature is a one-letter operator and an argument, written `-aN` or, when the argument has features of its own, `-b{I-aN}`.

## Bases

| Base | Subtype of | Description |
| --- | --- | --- |
| `''` |  | Closing quotation mark. |
| `,` |  | Comma. |
| `-LRB-` |  | Left bracket. |
| `-RRB-` |  | Right bracket. |
| `.` |  | Sentence-final punctuation. |
| `:` |  | Colon, semicolon, or dash. |
| `?` |  | Question mark. |
| `A` |  | Adjectival or predicative phrase. |
| `B` |  | Base-form verb phrase. |
| `C` |  | Complement clause, as introduced by 'that' (the complementizer is C-bV). |
| `D` |  | Determiner. |
| `De` |  | Determiner selected by a few nouns in fixed expressions; rare (one category in WSJ gcg15 output). |
| `F` |  | 'For' clause: 'for' (F-bI) with an infinitival clause. |
| `G` |  | Gerund phrase. |
| `I` |  | Infinitival phrase. |
| `L` |  | Participial phrase. |
| `N` |  | Noun phrase. |
| `Nc` | `N` | 'It' in an it-cleft. |
| `Ne` | `N` | Expletive 'it' with an extraposed argument. |
| `O` |  | 'Of' phrase: 'of' (O-bN) with its noun phrase. |
| `PBack` |  | Verb particle 'back', capitalized as written. |
| `PON` |  | Verb particle 'on', capitalized as written. |
| `POS` |  | Possessive apostrophe after a plural noun. |
| `PUP` |  | Verb particle 'up', capitalized as written. |
| `PUp` |  | Verb particle 'up', capitalized as written. |
| `Pabout` |  | Verb particle 'about'. |
| `Pacross` |  | Verb particle 'across'. |
| `Pahead` |  | Verb particle 'ahead'. |
| `Palong` |  | Verb particle 'along'. |
| `Papart` |  | Verb particle 'apart'. |
| `Paround` |  | Verb particle 'around'. |
| `Paside` |  | Verb particle 'aside'. |
| `Paway` |  | Verb particle 'away'. |
| `Pback` |  | Verb particle 'back'. |
| `Pbehind` |  | Verb particle 'behind'. |
| `Pby` |  | Verb particle 'by'. |
| `Pc` |  | Comma, as a punctuation argument. |
| `Pdown` |  | Verb particle 'down'. |
| `Peven` |  | Verb particle 'even'. |
| `Pfor` |  | Verb particle 'for'. |
| `Pforth` |  | Verb particle 'forth'. |
| `Pforward` |  | Verb particle 'forward'. |
| `Pin` |  | Verb particle 'in'. |
| `Pof` |  | Verb particle 'of'. |
| `Poff` |  | Verb particle 'off'. |
| `Pon` |  | Verb particle 'on'. |
| `Popen` |  | Verb particle 'open'. |
| `Pout` |  | Verb particle 'out'. |
| `Pover` |  | Verb particle 'over'. |
| `Ps` |  | Semicolon, as a punctuation argument. |
| `Pthrough` |  | Verb particle 'through'. |
| `Ptogether` |  | Verb particle 'together'. |
| `Pup` |  | Verb particle 'up'. |
| `Pupon` |  | Verb particle 'upon'. |
| `Pwith` |  | Verb particle 'with'. |
| `Pyet` |  | Verb particle 'yet'. |
| `Q` |  | Inverted (question) clause. |
| `R` |  | Adverbial phrase. |
| `S` |  | Sentence. |
| `V` |  | Finite verb phrase or clause. |
| `` `` `` |  | Opening quotation mark. |

## Wildcards

- `X`: Any category; used by conjunctions, as in X-cX-dX.

## Operators

| Operator | Argument | Properties | Description |
| --- | --- | --- | --- |
| `-a` | category |  | Initial argument, normally on the left. |
| `-b` | category |  | Final argument, on the right. |
| `-c` | category | unordered | Conjunct. |
| `-d` | category |  | Argument of a conjunction word. |
| `-p` | category | unordered | Punctuation argument. |
| `-g` | category | nonlocal | Gap. |
| `-h` | category | nonlocal | Nonlocal final argument. |
| `-r` | category | nonlocal | Relative pronoun antecedent. |
| `-i` | category | nonlocal | Interrogative. |
| `-v` | category | nonlocal | Passive argument. |
| `-l` | `A`, `M`, `C`, `N`, `S` | last feature | Attachment operator: how a node composes with its sibling. |
| `-lA` | | | Argument. |
| `-lM` | | | Modifier. |
| `-lC` | | | Conjunct. |
| `-lN` | | | Nonlocal argument or filler. |
| `-lS` | | | Sentence root. |

## Rules

A schema writes a composition as `left right => parent` and a type change as `child => parent`. `?X` is a variable over categories. A child's tag, such as `-lA`, selects the rule; the parent's own tag is ignored. Trailing nonlocal features of a child are set aside and passed to the parent. A binary node is licensed by one composition followed by up to 3 type changes, a unary node by type changes alone.

### Compositions

#### argument-left

A functor takes its initial argument on the left.

```
?Y-lA  ?X-a?Y  =>  ?X
```

Example, *kim sleeps*:

```
(S (N-lA kim) (V-aN sleeps))
```

#### argument-right

A functor takes its final argument on the right.

```
?X-b?Y  ?Y-lA  =>  ?X
```

Example, *sees pat*:

```
(V-aN (V-aN-bN sees) (N-lA pat))
```

#### initial-argument-right

A functor takes its initial argument on the right.

```
?X-a?Y  ?Y-lA  =>  ?X
```

Example, *said kim*:

```
(V-gS (V-aN-gS said) (N-lA kim))
```

#### modifier-left

A modifier on the left leaves the category of its head.

```
?M-lM  ?X  =>  ?X
```

Example, *red apple*:

```
(N-aD (A-aN-lM red) (N-aD apple))
```

#### modifier-right

A modifier on the right leaves the category of its head.

```
?X  ?M-lM  =>  ?X
```

Example, *sleeps soundly*:

```
(V-aN (V-aN sleeps) (R-aN-lM soundly))
```

#### conjunct-first

A first conjunct combines with the rest of a coordination.

```
?Y-lC  ?X-c?Y  =>  ?X
```

Example, *kim and pat*:

```
(N (N-lC kim) (N-cN (X-cX-dX and) (N-lC pat)))
```

#### conjunct-middle

A non-final conjunct combines with the rest of a coordination that still takes a conjunct.

```
?Y-lC  ?X-c?Y  =>  ?X-c?Y
```

Example, *kim pat and lee*:

```
(N (N-lC kim) (N-cN (N-lC pat) (N-cN (X-cX-dX and) (N-lC lee))))
```

#### punctuation-conjunction

A colon or semicolon joins two conjuncts.

```
:  ?Y-lC  =>  ?Y-c?Y-pPs
```

Example, *; pat left*:

```
(S-pPs-cS (: ;) (S-lC (N-lA pat) (V-aN left)))
```

#### conjunct-last

A conjunction word takes the last conjunct.

```
?X-d?Y  ?Y-lC  =>  ?X
```

Example, *and pat*:

```
(N-cN (X-cX-dX and) (N-lC pat))
```

#### nonlocal-argument-right

A functor takes a nonlocal final argument on the right.

```
?X-h?Y  ?Y-lN  =>  ?X
```

Example, *side of town*:

```
(N (N-hO (N-aD-bO side)) (O-lN (O-bN of) (N-lA town)))
```

#### filler-left

A filler on the left fills the gap of the clause on its right.

```
?Y-lN  ?X-g?Y  =>  ?X
```

Example, *who sleeps*:

```
(C-rN (N-rN-lN who) (V-gN (V-aN sleeps)))
```

#### relative-modifier-right

A relative clause modifies the phrase on its left.

```
?X  ?M-r?Z-lN  =>  ?X
```

Example, *kim who sleeps*:

```
(N (N kim) (C-rN-lN (N-rN-lN who) (V-gN (V-aN sleeps))))
```

#### relative-modifier-left

A relative clause modifies the phrase on its right.

```
?M-r?Z-lN  ?X  =>  ?X
```

Example, *when kim arrived pat left*:

```
(S (V-rN-lN (R-aN-rN-lN when) (V-g{R-aN} (N-lA kim) (V-aN arrived))) (S (N-lA pat) (V-aN left)))
```

#### gapped-modifier-right

A modifier with a gap modifies the phrase on its left.

```
?X  ?M-g?Z-lN  =>  ?X
```

Example, *place to sleep*:

```
(N-aD (N-aD place) (I-aN-g{R-aN}-lN (I-aN-b{B-aN} to) (B-aN-lA sleep)))
```

#### gapped-modifier-left

A modifier with a gap modifies the phrase on its right.

```
?M-g?Z-lN  ?X  =>  ?X
```

Example, *kim said pat left*:

```
(S (V-gS-lN (N-lA kim) (V-aN-gS said)) (S (N-lA pat) (V-aN left)))
```

### Type changes

#### bare-noun

A noun without a determiner is a noun phrase.

```
N-aD  =>  N
```

Example, *water*:

```
(N (N-aD water))
```

#### noun-modifier

A noun modifies a noun.

```
N-aD  =>  A-aN
```

Example, *stone wall*:

```
(N-aD (A-aN-lM (N-aD stone)) (N-aD wall))
```

#### noun-phrase-modifier

A noun phrase modifies a noun.

```
N  =>  A-aN
```

Example, *kim a friend*:

```
(N (N kim) (A-aN-lM (N-b{N-aD} a) (N-aD-lA friend)))
```

#### noun-phrase-adverbial

A noun phrase is used as an adverbial.

```
N  =>  R-aN
```

Example, *left this week*:

```
(V-aN (V-aN left) (R-aN-lM (N-b{N-aD} this) (N-aD-lA week)))
```

#### gerund-modifier

A gerund modifies a noun.

```
G-aN  =>  A-aN
```

Example, *running water*:

```
(N-aD (A-aN-lM (G-aN running)) (N-aD water))
```

#### adverbial-adjectival

An adverbial is used as an adjectival.

```
R-aN  =>  A-aN
```

Example, *is in town*:

```
(V-aN (V-aN-b{A-aN} is) (A-aN-lA (R-aN-bN in) (N-lA town)))
```

#### participle-modifier

A passive participle phrase is used as an adjectival.

```
L-aN-vN  =>  A-aN
```

Example, *broken glass*:

```
(N-aD (A-aN-lM (L-aN-bN broken)) (N-aD glass))
```

#### participle-adverbial

A passive participle phrase is used as an adverbial.

```
L-aN-vN  =>  R-aN
```

Example, *left annoyed*:

```
(V-aN (V-aN left) (R-aN-lM (L-aN-bN annoyed)))
```

#### implicit-subject

Passive of a verb that takes a clause or small clause, as in 'is expected to win': the embedded clause's subject is the passive trace, so its -aN becomes -v, which then passes up the tree.

```
?X-aN  =>  ?X-vN
```

`?X` has base `A`, `B`, `I`.

Example, *expected to win*:

```
(L-aN-vN (L-aN-bI expected) (I-vN-lA (I-aN-b{B-aN} to) (B-aN-lA win)))
```

#### passive

Passivization starts at a word whose final noun phrase argument is the passive trace; the argument becomes -v, which then passes up the tree. Applies to participles and to prepositions in pseudo-passives. Left general: it overgenerates, but narrowing it in the grammar would be thorny.

```
?X-bN  =>  ?X-vN
```

Example, *seen*:

```
(L-aN-vN (L-aN-bN seen))
```

#### nonlocal-final-argument

A final argument becomes nonlocal (extraposed).

```
?X-b?Y  =>  ?X-h?Y
```

Example, *side*:

```
(N-aD-hO (N-aD-bO side))
```

#### object-gap

A final argument becomes a gap.

```
?X-b?Y  =>  ?X-g?Y
```

Example, *saw*:

```
(V-aN-gN (V-aN-bN saw))
```

#### subject-gap

An initial argument becomes a gap.

```
?X-a?Y  =>  ?X-g?Y
```

Example, *saw kim*:

```
(V-gN (V-aN-bN saw) (N-lA kim))
```

#### initial-nonlocal-argument

An initial argument becomes nonlocal (extraposed).

```
?X-a?Y  =>  ?X-h?Y
```

Example, *ready*:

```
(A-hN (A-aN ready))
```

#### clause-gap-v

A finite clause argument becomes a sentence gap.

```
?X-bV  =>  ?X-gS
```

Example, *said*:

```
(V-aN-gS (V-aN-bV said))
```

#### clause-gap-c

A complement clause argument becomes a sentence gap.

```
?X-bC  =>  ?X-gS
```

Example, *said*:

```
(V-aN-gS (V-aN-bC said))
```

#### adjunct-gap

A phrase gains a gap for an extracted adverbial modifier, filled by a relative or interrogative adverbial.

```
?X  =>  ?X-g{R-aN}
```

`?X` has base `A`, `B`, `I`, `L`, `N`, `Q`, `R`, `V`.

Example, *saw kim*:

```
(V-aN-g{R-aN} (V-aN-bN saw) (N-lA kim))
```

#### question-inversion

A finite verb takes its subject on the right, as in a question.

```
V-aN-b?Y  =>  Q-b?Y-bN
```

Example, *did*:

```
(Q-b{B-aN}-bN (V-aN-b{B-aN} did))
```

#### predicative-inversion

A verb taking a predicate takes it first.

```
V-aN-b{A-aN}  =>  V-a{A-aN}-bN
```

Example, *is*:

```
(V-a{A-aN}-bN (V-aN-b{A-aN} is))
```

#### sentence

A finite clause is a sentence.

```
V  =>  S
```

Example, *kim sleeps*:

```
(S (N-lA kim) (V-aN sleeps))
```

#### complement-clause

A finite clause is a complement clause.

```
V  =>  C
```

Example, *kim sleeps*:

```
(C (N-lA kim) (V-aN sleeps))
```

#### comma-conjunct

A coordination expects a comma.

```
?X-c?Y  =>  ?X-c?Y-pPc
```

Example, *and pat*:

```
(N-cN-pPc (X-cX-dX and) (N-lC pat))
```

#### semicolon-conjunct

A coordination expects a semicolon.

```
?X-c?Y  =>  ?X-c?Y-pPs
```

Example, *and pat*:

```
(N-cN-pPs (X-cX-dX and) (N-lC pat))
```

#### punctuation-drop-comma

An expected comma is left unexpressed.

```
?X-pPc  =>  ?X
```

Example, *kim and pat*:

```
(N (N-lC kim) (N-pPc-cN (X-cX-dX and) (N-lC pat)))
```

#### punctuation-drop-semicolon

An expected semicolon is left unexpressed.

```
?X-pPs  =>  ?X
```

Example, *kim and pat*:

```
(N (N-lC kim) (N-pPs-cN (X-cX-dX and) (N-lC pat)))
```

#### infinitive-adverbial

An infinitival phrase is used as an adverbial.

```
I-aN  =>  R-aN
```

Example, *left to win*:

```
(V-aN (V-aN left) (R-aN-lM (I-aN-b{B-aN} to) (B-aN-lA win)))
```

#### gerund-adverbial

A gerund phrase is used as an adverbial.

```
G-aN  =>  R-aN
```

Example, *left carrying bags*:

```
(V-aN (V-aN left) (R-aN-lM (G-aN-bN carrying) (N-lA bags)))
```

#### gerund-noun-phrase

A gerund phrase is used as a noun phrase.

```
G-aN  =>  N
```

Example, *reading books helps*:

```
(S (N-lA (G-aN-bN reading) (N-lA books)) (V-aN helps))
```

#### gap-relative

A finite clause with a gap is a relative clause.

```
V-g?Y  =>  C-r?Y
```

Example, *book kim read*:

```
(N (N book) (C-rN-lN (N-lA kim) (V-aN-gN (V-aN-bN read))))
```

#### determiner-noun-phrase

A determiner is used as a noun phrase.

```
D  =>  N
```

Example, *kim 's*:

```
(N (N-lA kim) (D-aN 's))
```

#### imperative

A base-form verb phrase is an imperative sentence.

```
B-aN  =>  S
```

Example, *read books*:

```
(S (B-aN-bN read) (N-lA books))
```

#### interrogative-sentence

An inverted clause with an interrogative is a sentence.

```
Q-i?Y  =>  S
```

Example, *what did kim see*:

```
(S (N-iN-lN what) (Q-gN (Q-b{B-aN} (Q-b{B-aN}-bN (V-aN-b{B-aN} did)) (N-lA kim)) (B-aN-gN-lA (B-aN-bN see))))
```

#### adverbial-gap-relative

A finite clause with an adverbial gap is a relative clause on a noun phrase.

```
V-g{R-aN}  =>  C-rN
```

Example, *place kim sleeps*:

```
(N (N place) (C-rN-lN (N-lA kim) (V-aN-g{R-aN} (V-aN sleeps))))
```

#### clause-nonlocal-v

A finite clause argument becomes a nonlocal sentence argument.

```
?X-bV  =>  ?X-hS
```

Example, *said*:

```
(V-aN-hS (V-aN-bV said))
```

#### question-sentence

An inverted clause is a sentence (a yes-no question).

```
Q  =>  S
```

Example, *did kim leave*:

```
(S (Q-b{B-aN} (Q-b{B-aN}-bN (V-aN-b{B-aN} did)) (N-lA kim)) (B-aN-lA leave))
```

#### vp-ellipsis

An auxiliary's verb phrase argument is elided.

```
V-aN-b{B-aN}  =>  V-aN
```

Example, *did*:

```
(V-aN (V-aN-b{B-aN} did))
```

#### locative-inversion

A copula's fronted predicate is extracted as an adverbial modifier, leaving the subject after the verb; the copula may be finite or not.

```
?X-aN-b{A-aN}  =>  ?X-aN-g{R-aN}
```

Example, *is*:

```
(V-aN-g{R-aN} (V-aN-b{A-aN} is))
```

Example, *be*:

```
(B-aN-g{R-aN} (B-aN-b{A-aN} be))
```

#### predicate-gap

A copula's predicate is extracted as a noun phrase, as in what it used to be.

```
?X-aN-b{A-aN}  =>  ?X-aN-gN
```

Example, *be*:

```
(B-aN-gN (B-aN-b{A-aN} be))
```
