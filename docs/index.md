---
title: "Build your own vector database in Python"
---

# PyVecDB: Build your own vector database in Python

## The "Finding Similar Songs" Analogy

Imagine you just discovered an amazing song. You love everything about it -- the beat, the energy, the mood. Now you want to find MORE songs just like it. How would a computer do that?

### Step 1: Turn Songs into Numbers

First, we describe each song as a list of numbers. Imagine rating each song on a few scales:

- **Energy**: 0 (calm) to 1 (pumped up)
- **Happiness**: 0 (sad) to 1 (happy)
- **Danceability**: 0 (sit still) to 1 (can't stop moving)

Your favorite song might be: `[0.9, 0.7, 0.8]` -- high energy, pretty happy, very danceable.

That list of numbers is called a **vector**. It's like a point in "taste-space" -- a magical 3D room where similar songs sit close together!

### Step 2: Store Lots of Vectors

A **vector database** stores thousands (or millions!) of these song vectors. Each one has:
- An **ID** (like "song-42")
- A **vector** (the list of numbers)
- **Metadata** (extra info like the artist name, genre, year)

### Step 3: Find the Closest Ones

When you search, you give the database your favorite song's vector and say "find me the 5 most similar." It measures the "distance" between your song and every other song in the database, then returns the 5 closest ones.

That's called **K-Nearest Neighbors (KNN)** search -- "K" is the number of results you want.

## Why Do Vector Databases Matter?

Vector databases are everywhere in modern AI:

- **Music apps** find similar songs
- **Image search** finds similar photos
- **AI chatbots** look up documents that help answer your question
- **Recommendation systems** suggest products you'll like

AI models can turn text, images, and audio into vectors called **embeddings**. A vector database stores these embeddings and finds the ones closest to a question.

## What You'll Learn

By building pyvecdb, you'll understand:

1. How vectors represent real-world things as numbers
2. How different distance metrics (ways of measuring how far apart two vectors are) measure similarity
3. How KNN search finds the best matches
4. How metadata filtering narrows results
5. How to save your data to a file and load it back

## Install

PyVecDB needs Python 3.14 or newer. Install it with pip, Python's package installer:

```bash
pip install fromscratch-pyvecdb
```

Or get the whole series at once with `pip install fromscratch-pystack`. To read the code or run the tests, clone it from [GitHub](https://github.com/robcox2910/pyvecdb).

## Where to Start

Want to build one yourself first? The
[step-by-step tutorial](tutorial.md) has you write a working vector
database in about 70 lines of plain Python, using songs scored on
energy, happiness and danceability.

Then read the concept pages in order, starting with
[Vectors](concepts/vectors.md).
