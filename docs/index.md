---
title: "Build your own vector database in Python"
description: "Build your own vector database in Python: vectors, distance metrics, cosine similarity, k-nearest neighbours search and metadata filtering, explained for learners."
---

# PyVecDB: Build your own vector database in Python

A vector database is like a music app that describes every song as a list of numbers and finds the songs whose numbers are closest to yours. PyVecDB is a small one written in plain Python, so you can see how it stores those lists and searches them.

## What You'll Learn

By building pyvecdb, you'll understand:

1. How vectors represent real-world things as numbers
2. How different distance metrics (ways of measuring how far apart two vectors are) measure similarity
3. How k-nearest neighbours (KNN) search finds the best matches
4. How metadata filtering narrows results
5. How to save your data to a file and load it back

## Where to Start

1. Build one yourself in the [step-by-step tutorial](tutorial.md): a working vector database in about 70 lines of plain Python, using songs scored on energy, happiness and danceability.
2. Read the first concept page, [Vectors: Coordinates on a Treasure Map](concepts/vectors.md).
3. Then follow the menu in order. Each page ends with a link to the next one.

## Install

You need Python 3.14 or newer. Install PyVecDB with pip, Python's package installer:

```bash
pip install fromscratch-pyvecdb
```

Then try it in Python:

```python
from pyvecdb import VectorStore, knn_search

store = VectorStore(dimensions=3)
store.insert("thunder", [0.9, 0.6, 0.7], metadata={"genre": "rock"})
store.insert("lullaby", [0.1, 0.8, 0.2], metadata={"genre": "classical"})
results = knn_search(store, query=[0.9, 0.7, 0.8], k=1)
print(results[0][0].record_id)  # thunder
```

Or get the whole series at once with `pip install fromscratch-pystack`.

To read the code or run the tests, clone it from [GitHub](https://github.com/robcox2910/pyvecdb). Working from a clone, you'll need [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs everything with `uv sync --all-extras`; then `uv run pytest` runs the tests.

## The "Finding Similar Songs" Analogy

Imagine you just discovered an amazing song. You love everything about it -- the beat, the energy, the mood. Now you want to find MORE songs just like it. How would a computer do that?

### Step 1: Turn Songs into Numbers

First, we describe each song as a list of numbers. Imagine rating each song on a few scales:

- **Energy**: 0 (calm) to 1 (pumped up)
- **Happiness**: 0 (sad) to 1 (happy)
- **Danceability**: 0 (sit still) to 1 (can't stop moving)

Your favourite song might be: `[0.9, 0.7, 0.8]` -- high energy, pretty happy, very danceable.

That list of numbers is called a **vector**. It's like a point in "taste-space" -- a magical 3D room where similar songs sit close together!

### Step 2: Store Lots of Vectors

A **vector database** stores thousands (or millions!) of these song vectors. Each one has:
- An **ID** (like "song-42")
- A **vector** (the list of numbers)
- **Metadata** (extra info like the artist name, genre, year)

### Step 3: Find the Closest Ones

When you search, you give the database your favourite song's vector and say "find me the 5 most similar." It measures the "distance" between your song and every other song in the database, then returns the 5 closest ones.

That's called **K-Nearest Neighbours (KNN)** search -- "K" is the number of results you want.

## Why Do Vector Databases Matter?

Vector databases are everywhere in modern AI:

- **Music apps** find similar songs
- **Image search** finds similar photos
- **AI chatbots** look up documents that help answer your question
- **Recommendation systems** suggest products you'll like

AI models can turn text, images, and audio into vectors called **embeddings**. A vector database stores these embeddings and finds the ones closest to a question.

This project is part of the [From scratch in Python](https://robcox2910.github.io/) series.
