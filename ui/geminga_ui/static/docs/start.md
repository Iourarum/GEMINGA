# Start here: the interface in ten minutes

GEMINGA lets you look inside datasets far larger than your memory, and remembers what you
looked at. This page is the shortest path through the interface. Each step takes about a
minute; do them in order once and the rest of the interface will make sense.

If you only read one sentence: **press `Ctrl K` (or `/`) and type what you want** — a dataset's
name, a gene, a path, a command. Everything in the interface can be reached that way.

## The five words

| word | means |
|---|---|
| **ceiling** | the most memory GEMINGA may use, set in Settings. The strip at the top shows it. Nothing can go over it |
| **slice** | one dataset's share of the ceiling. A dataset can never take memory from another |
| **open / parked** | an *open* dataset is in your list with its place kept. A *parked* one has given its slice back and costs nothing; looking at it brings it back where it was |
| **project** | a name your reads and notes are filed under, so you can later ask "where did I use this, and for what?" |
| **trail** | what the journal knows about one dataset: when you visited, exactly where you looked, and your notes |

## 1. Tell it where your data is

The first time you open *Home* it asks **Where is your data?** Type the path of one folder
your datasets live under and press *Use this folder*. The path is on the machine GEMINGA runs
on (a server, if you reach it from a laptop). GEMINGA only ever reads inside the folders you
name; add more, or take one away, in *Settings → Folders*.

Every dataset under that folder then appears on *Home* as a star. Nothing has been read yet;
that list comes from file names and sizes.

## 2. Open one

Click a star, or press `Ctrl K` and type part of its name, or use *Open* to browse. The dataset
gets a slice and opens on the screen that fits it: a map for spatial data, a table for cells and
rows, slices for a volume, tiles for an image, reads for sequences.

You are never shown the whole file. You are shown a **window** at a **resolution** that fits its
slice, and the interface tells you what a larger window would cost before you ask for it.

## 3. Choose a project

Click the **project button** under the search box (it says *No project* at first). Type a name,
for example the paper or the grant, and press *Create and use*. From now on everything you read
and note is filed under it. Switch projects whenever you switch what you are working on.

## 4. Look around, and write a note

Pan, zoom, pick genes or columns. Every window you load is written to the journal by itself; you
do not have to do anything.

When you see something worth remembering, open the dataset's **Trail** tab, type a note, leave
*at the place on show now* ticked, and press *Write the note*. The note is now attached to that
exact window.

## 5. Come back to it

Close the dataset, or come back tomorrow. On *Home*, under *Where you were*, press **Reopen
where you were**: the dataset opens at the last window, at the same resolution. In its *Trail*
every earlier place is listed; click one to go there.

## 6. Open many

On *Datasets*, type a word to filter (a folder name, a donor, a format) and press **Open the N
shown**. Go to **Open datasets** (top of the dataset list in the rail). All of them are there.
Those there was room for hold memory; the rest are parked, and take their turn when you click
them. Tick a few rows to park, resume, resize or close them together.

## 7. Catalog your folders

*Catalog → Scan a folder.* In a second or two every dataset has an entry that says what its own
headers state: cells and genes, columns, voxel size, genome, instrument. Search it by organism
or tissue; fill in what the files do not say (donor, condition) by hand or with a spreadsheet
(*Set up → Fill a sheet in*).

## 8. Ask a model

*Console.* Choose a model (your own key, or a local one such as Ollama) and ask for datasets:
"Visium datasets of human glioblastoma". Every accession the model names lands in a basket,
where you can check it against its archive before you trust it. The model can also look at
*your* data through tools: what a file holds, where you looked in it, what you noted.

## When you are stuck

- **`F1`** or the **Help** button at the bottom of the rail opens the guide for the screen you
  are on.
- **`?`** lists the keys that work right now.
- **Docs**, beside Help at the bottom of the rail, is this whole guide, searchable.
- A red message always says what to change. If one does not, that is a bug: tell us.
