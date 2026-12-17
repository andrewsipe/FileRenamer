# FileRenamer

**Version 0.14.0** · [Docs](https://andrewsipe.github.io/FileRenamer/)

Font files often arrive with names like `font_final_2.otf` or `ABCD1234.ttf`, even though each font knows its own proper name. And once a collection grows, you end up with the same font saved three times under three names.

`fontrenamer` renames each font file from the name stored inside it. When several files want the same name, it keeps the best copy and labels the rest. Two smaller tools come with it: `fontorganizer` sorts a collection into folders, and `fontdeduper` sets aside exact duplicates.

## What it does

- **Renames fonts from their own names**, so `font_final_2.otf` becomes `Probe-Bold.otf`.
- **Keeps the best copy** when two files are the same font, judged by version, revision and how complete each one is. The others get `~001`, `~002`.
- **Leaves real differences alone.** Fonts that share a name but differ in weight or slant aren't treated as copies. A smaller cut of the same font, like a basic-Latin web subset, is a copy and gets `~001`.
- **Names variable fonts one consistent way**, from the font's own tables.
- **Sorts a collection into folders**, A to Z or by maker (`fontorganizer`).
- **Finds exact duplicates** and moves them to a trash folder you can restore from (`fontdeduper`).

## Install

You need [uv](https://docs.astral.sh/uv/), a small tool that installs Python command-line apps:

```bash
uv tool install "git+https://github.com/andrewsipe/FileRenamer.git"
```

To update later, run `uv tool upgrade fontrenamer`. This installs all three commands.

## Try it safely

fontrenamer renames your files in place, and fontorganizer moves them; neither keeps a backup. Work on a copy and preview first:

```bash
fontrenamer -n -r fonts/                   # preview the new names
fontrenamer -r fonts/                      # rename
fontrenamer --variable-only -r fonts/      # rename only the variable fonts
fontdeduper -n -r fonts/                   # preview which duplicates would be set aside
```

fontdeduper only moves duplicates to a trash folder, so you can always get them back.

## Part of a set of font tools

FileRenamer is one of a few small tools for collecting and cleaning up fonts. Each does one job, and they're meant to run in this order:

| Tool | What it does |
|---|---|
| [FontCatalyst](https://github.com/andrewsipe/FontCatalyst) | Turns web fonts (WOFF, WOFF2) back into fonts you can install |
| [Filename_Tools](https://github.com/andrewsipe/Filename_Tools) | Tidies filenames into one pattern |
| **FileRenamer** | Renames font files from the names inside them, and sets aside duplicates |
| [FontNameID](https://github.com/andrewsipe/FontNameID) | Fixes the names inside the fonts |
| [FontFixer](https://github.com/andrewsipe/FontFixer) | Fixes italic, bold and other technical settings |
| [Ebrium](https://github.com/andrewsipe/Ebrium) | Evens out line spacing across a family |

The [run order](https://andrewsipe.github.io/FontCore/run-order.html) page explains why. For variable fonts, [VarFontStudio](https://github.com/andrewsipe/VarFontStudio) is a Mac app for the step after these: planning instances and their names.

## Reference

### Where the new name comes from

By default, the font's PostScript name. `-N` picks another source:

| `-N` | Filename from |
|---|---|
| `ps` (default) | PostScript name (nameID 6) |
| `typo` | Typographic family and style (nameIDs 16 and 17) |
| `full` | Full name (nameID 4), spaces removed |
| `legacy` | Family and style (nameIDs 1 and 2) |
| `uid` | Unique ID (nameID 3), cleaned |
| `best` | The first of these that works for each file; otherwise the filename is kept |

A font whose PostScript name isn't valid is skipped unless you add `-ra`. If a run is stopped, with Ctrl-C for example, the original names are put back. If the run couldn't do that itself, `fontrenamer --recover` does it from the rename log the run leaves in the folder. Recovery never deletes a font: if another file has taken its old name, it comes back as `Name~recovered.ttf`.

### Which copy keeps the name

For real copies of one font, the best one keeps the name, decided in this order:

1. the higher revision;
2. the higher version (nameID 5);
3. more glyphs, languages and OpenType features;
4. the newer modification date, but only when the versions are the same;
5. the earlier filename, so the result doesn't depend on the order the files were found.

`--show-quality` shows each font's score, and `--explain-quality` says why one copy won.

### Organizing and deduplicating

`fontorganizer` moves fonts into folders (`sorted_fonts`, or `-o DIR`), renames each to its PostScript name, and puts fonts it can't read in `QUARANTINE`. `-vs` makes one folder per maker; `-vt`, `-nt` and `-ft` filter by vendor ID, name text or filename.

`fontdeduper` compares files byte for byte. `-s oldest|newest|first` picks which copy stays, and `--compare-dirs KEEP INCOMING` removes from the second folder what the first already has.

The [docs site](https://andrewsipe.github.io/FileRenamer/) has the details. Each command's `-h` lists its options.

## Development

```bash
uv pip install -e . pytest && pytest
```

The shared code in `FontCore/` is copied in from [FontCore](https://github.com/andrewsipe/FontCore); change it there, not here. Changes are listed in the [changelog](CHANGELOG.md).
