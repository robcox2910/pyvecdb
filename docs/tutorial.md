---
title: "Build your own vector database in Python, step by step"
description: "A hands-on tutorial: build a tiny vector database in about 70 lines of plain Python, with hand-made song vectors, cosine similarity, straight-line distance and a nearest-neighbour search."
---

# Build your own vector database, step by step

In this tutorial you'll write a small vector database from nothing, in
about 70 lines of plain Python. No libraries, nothing to install: just
Python 3.10 or newer and a text editor.

By the end it will hold a handful of songs, each described by a few
numbers, and answer the question "which songs are most like this one?"
Music apps, photo search and AI chatbots that look things up all lean on
that same question. PyVecDB, the full project these docs describe, is
the grown-up version of what you're about to write.

Make a new file called `tiny_vectors.py` and build it up as you go.

## Step 1: Describe Each Song With Numbers

A computer can't tell that two songs "feel the same", but it's very good
at comparing numbers. So give every song a score from 0 to 1 on three
things you can hear: energy, happiness and danceability. A list of
numbers like that is called a *vector*, and each number in it is one
*dimension*.

```python
import math

# Each song scored from 0 to 1 on: energy, happiness, danceability.
SONGS = {
    "disco-fever": [0.9, 0.9, 1.0],
    "rock-anthem": [1.0, 0.6, 0.4],
    "summer-pop": [0.8, 0.8, 0.9],
    "rainy-day": [0.2, 0.1, 0.1],
    "lullaby": [0.1, 0.6, 0.1],
    "campfire-singalong": [0.45, 0.35, 0.4],
    "marching-band": [0.8, 0.8, 0.3],
}
```

You can picture each song as a dot in a room. Energy is how far along
the floor it is, happiness is how far across, and danceability is how
high up. Songs that feel alike end up as dots near each other. Look at
`disco-fever` and `summer-pop`: their numbers are almost the same, so
they sit side by side. `rainy-day` is down in the corner, a long way
from both.

## Step 2: Measure How Alike Two Songs Are

A very common way to compare vectors is *cosine similarity*. Imagine
an arrow from the corner of the room to each song's dot. Cosine
similarity ignores how long the arrows are and only asks whether they
point the same way. It gives 1 for the same direction, 0 for arrows at
right angles, and -1 for arrows pointing opposite ways.

The maths is three sums. Multiply matching numbers together and add them
up (that's called the *dot product*), then divide by the lengths of the
two arrows. An arrow with no length has no direction, so that case just
scores 0:

```python
def cosine_similarity(a, b):
    """Score how much two vectors point the same way, from -1 to 1."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(x * x for x in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)
```

Try it on some arrows that are easy to picture:

```python
print(round(cosine_similarity([1, 0], [1, 0]), 3))
print(round(cosine_similarity([1, 0], [0, 1]), 3))
print(round(cosine_similarity([1, 0], [-1, 0]), 3))
print(round(cosine_similarity([3, 4], [6, 8]), 3))
```

```text
1.0
0.0
-1.0
1.0
```

The last one is worth a second look. `[6, 8]` is twice as long as
`[3, 4]`, but it points exactly the same way, so cosine similarity calls
them a perfect match.

## Step 3: A Second Ruler, Straight-Line Distance

Sometimes the size of the numbers matters too. *Euclidean distance* is
the length of a straight line between two dots, "as the crow flies". It
uses Pythagoras' theorem, which works in any number of dimensions:
square each difference, add them up, take the square root. Here smaller
is better, and 0 means the two dots are in the same place.

```python
def euclidean_distance(a, b):
    """Measure the straight-line distance between two vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
```

Compare the two rulers on that same pair:

```python
print(euclidean_distance([0, 0], [3, 4]))
print(euclidean_distance([3, 4], [6, 8]))
```

```text
5.0
5.0
```

Cosine similarity said `[3, 4]` and `[6, 8]` were identical, yet they're
5 apart in a straight line. Neither ruler is wrong. They're answering
different questions, and you'll see that matter in the final demo.

## Step 4: Keep the Vectors in a Database

Now for the database itself. It's a dictionary from each song's name to
its vector. It also remembers how many dimensions every vector must
have, and refuses one with the wrong number, because you can't compare a
dot in a room with a dot on a flat map.

```python
class VectorDatabase:
    """A tiny vector database: named vectors plus a nearest-neighbour search."""

    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.vectors = {}  # name -> list of numbers

    def add(self, name, vector):
        """Store a vector under a name, after checking it has the right length."""
        if len(vector) != self.dimensions:
            raise ValueError(f"{name} has {len(vector)} numbers, expected {self.dimensions}")
        self.vectors[name] = list(vector)
```

`list(vector)` stores a copy, so changing your list later won't quietly
change what's in the database.

## Step 5: Find the k Nearest Songs

Last, the search. Give it a query vector and it scores every stored
song against it, sorts them so the best match comes first, and keeps the
top `k`. Checking every single vector like this is called *brute-force*
nearest-neighbour search, or k-nearest neighbours (KNN for short). Add
this method to `VectorDatabase`:

<!-- fmt:off -->
```python
    def search(self, query, k=3, metric="cosine"):
        """Find the k stored vectors closest to the query, best match first."""
        if metric == "cosine":
            scored = [(name, cosine_similarity(query, v)) for name, v in self.vectors.items()]
            scored.sort(key=lambda pair: (-pair[1], pair[0]))  # biggest similarity first
        else:
            scored = [(name, euclidean_distance(query, v)) for name, v in self.vectors.items()]
            scored.sort(key=lambda pair: (pair[1], pair[0]))  # smallest distance first
        return scored[:k]
```
<!-- fmt:on -->

The two rulers sort in opposite directions. A high cosine similarity is
good, so it sorts by `-pair[1]` to put the biggest first. A low distance
is good, so it sorts by `pair[1]` to put the smallest first. Ties are
broken by name, so the order is always the same.

## The Whole Program

Here's everything together, with a demo at the bottom. It loads the
songs, searches for the ones most like a favourite song with each ruler,
finds something calm for bedtime, then tries to sneak in a vector of the
wrong size. Save it as `tiny_vectors.py` and run
`python tiny_vectors.py`:

<!-- tutorial:program:start -->
```python
import math

# Each song scored from 0 to 1 on: energy, happiness, danceability.
SONGS = {
    "disco-fever": [0.9, 0.9, 1.0],
    "rock-anthem": [1.0, 0.6, 0.4],
    "summer-pop": [0.8, 0.8, 0.9],
    "rainy-day": [0.2, 0.1, 0.1],
    "lullaby": [0.1, 0.6, 0.1],
    "campfire-singalong": [0.45, 0.35, 0.4],
    "marching-band": [0.8, 0.8, 0.3],
}


def cosine_similarity(a, b):
    """Score how much two vectors point the same way, from -1 to 1."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(x * x for x in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)


def euclidean_distance(a, b):
    """Measure the straight-line distance between two vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class VectorDatabase:
    """A tiny vector database: named vectors plus a nearest-neighbour search."""

    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.vectors = {}  # name -> list of numbers

    def add(self, name, vector):
        """Store a vector under a name, after checking it has the right length."""
        if len(vector) != self.dimensions:
            raise ValueError(f"{name} has {len(vector)} numbers, expected {self.dimensions}")
        self.vectors[name] = list(vector)

    def search(self, query, k=3, metric="cosine"):
        """Find the k stored vectors closest to the query, best match first."""
        if metric == "cosine":
            scored = [(name, cosine_similarity(query, v)) for name, v in self.vectors.items()]
            scored.sort(key=lambda pair: (-pair[1], pair[0]))  # biggest similarity first
        else:
            scored = [(name, euclidean_distance(query, v)) for name, v in self.vectors.items()]
            scored.sort(key=lambda pair: (pair[1], pair[0]))  # smallest distance first
        return scored[:k]


if __name__ == "__main__":
    db = VectorDatabase(dimensions=3)
    for name, vector in SONGS.items():
        db.add(name, vector)

    favourite = [0.9, 0.7, 0.8]
    for metric in ["cosine", "euclidean"]:
        print(f"Songs most like my favourite ({metric}):")
        for name, score in db.search(favourite, k=3, metric=metric):
            print(f"  {name} {round(score, 3)}")

    calm = [0.1, 0.5, 0.1]
    print("Bedtime picks:", [name for name, _ in db.search(calm, k=2, metric="euclidean")])

    try:
        db.add("mystery-song", [0.5, 0.5])
    except ValueError as error:
        print("Oops:", error)
```
<!-- tutorial:program:end -->

<!-- tutorial:output:start -->
```text
Songs most like my favourite (cosine):
  campfire-singalong 1.0
  disco-fever 0.994
  summer-pop 0.993
Songs most like my favourite (euclidean):
  summer-pop 0.173
  disco-fever 0.283
  rock-anthem 0.424
Bedtime picks: ['lullaby', 'rainy-day']
Oops: mystery-song has 2 numbers, expected 3
```
<!-- tutorial:output:end -->

That's a working vector database. Look at the two lists, though.
Cosine similarity put `campfire-singalong` top with a perfect score,
because its numbers are exactly half of the favourite's: the same mix of
energy, happiness and dancing, just much gentler. Straight-line distance
noticed it's far calmer and left it out, picking `summer-pop` instead.
Which ruler is right depends on what your numbers mean. Here, how lively
a song is really matters, so distance gives the better
answer.

## Make It Better

Your database works, but real ones do a lot more. PyVecDB shows several
of the next steps:

- More rulers. Manhattan distance counts "city blocks" instead of a
  straight line, and the dot product rewards long arrows. See
  [distance](concepts/distance.md) for all four and when to use each.
- Labels and filters. Attach extra information to each vector, like the
  artist, genre or year, then search for "songs like this, but only rock
  from after 2020". See [metadata](concepts/metadata.md).
- Many searches at once, and the speed limit. Brute force is fine for
  thousands of vectors, but real vector databases use indexes and
  approximate search to cope with millions. See
  [search](concepts/search.md).
- Real embeddings. Your songs have three numbers you chose by hand. AI
  models turn text, pictures and sounds into vectors called
  *embeddings*, often with hundreds or thousands of numbers each. See
  [vectors](concepts/vectors.md) and [similarity](concepts/similarity.md)
  for why cosine similarity is the usual choice for them.
- Remember the songs between runs. Save the database to a file without
  ever leaving half a file behind. See
  [saving safely](concepts/saving-safely.md).

Or install PyVecDB and compare its answers with yours:
`pip install fromscratch-pyvecdb`.

<!-- series:next-tutorial:start -->
## What's Next

Want to go deeper? The [PyVecDB docs](index.md) explain every idea from this tutorial in more detail and show what the full project can do.

Next tutorial: [PyColDB](https://robcox2910.github.io/pycoldb/tutorial/): you'll build a gradebook where each student's card has its own subjects, with newest-wins grades, tombstones, expiring notes and compaction.

Or pick any other tutorial from the [Build It Yourself](https://robcox2910.github.io/tutorials/) page. Each one stands on its own, so you can start wherever you like.
<!-- series:next-tutorial:end -->
