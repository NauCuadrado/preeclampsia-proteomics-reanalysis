# `data/processed/` — Derived pathway masks

These two files are derived artefacts produced by
`scripts/build_pathway_masks.py` from the Reactome flat files in
`data/external/reactome/` and the SOMAscan protein identifiers in the
Ghaemi registry. They are not redistributed in the repository because
they are reproducible from the upstream public sources.

```
data/processed/
├── pathway_masks.npz       Protein-by-pathway connectivity mask used
│                           by PathwayNet (Reactome-informed neural
│                           network). Generated from the three Reactome
│                           flat files in data/external/reactome/.
└── soma_to_uniprot.npz     Mapping from SOMAscan SOMAmer IDs to
                            UniProt accessions, used by the loader.
```

## Regenerating

1. Place the Reactome flat files in `data/external/reactome/`
   (see the README in that directory).
2. Place the Ghaemi Excel in `data/raw/`
   (see the README in that directory).
3. Run:

```bash
python scripts/build_pathway_masks.py
```

This writes `pathway_masks.npz` and `soma_to_uniprot.npz` into this
directory. The script is deterministic; given identical Reactome and
SOMAscan inputs, the masks are bit-for-bit reproducible.
