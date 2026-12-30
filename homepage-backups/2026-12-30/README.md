# Homepage before the December 30, 2026 redesign

- `index.original.html`: byte-for-byte copy of the former root `index.html`.
- `index.html`: viewable copy; only local asset paths and search-indexing metadata are adjusted for this directory.
- Original assets remain in `JunsongChen/`, `data/`, and `blog/`; no original asset was removed.
- Source commit: `e0d90234071808ebd7abdc16de2b9b2729d3766b`
- Original HTML SHA-256: `7e3b7a390291eea5c0457b20c600d0adb11aab17bb471259730d4506fb9266f2`

To restore the previous homepage from the repository root:

```sh
cp homepage-backups/2026-12-30/index.original.html index.html
```

The replacement academic homepage stores its stylesheet and script in `assets/academic/`.
