# `data/external/reactome/` — Reactome flat files

The Reactome flat files are public, licensed under
Creative Commons CC BY 4.0, and are not redistributed inside this
repository (one of them, `UniProt2Reactome_All_Levels.txt`, exceeds
GitHub's per-file size limit). Download the three files below from
the Reactome download portal and place them in this directory.

- **Source**: <https://reactome.org/download-data>
- **Required files**:

```
data/external/reactome/
├── ReactomePathways.txt              (~1.5 MB)
├── ReactomePathwaysRelation.txt      (~600 KB)
└── UniProt2Reactome_All_Levels.txt   (~115 MB)
```

After you place the three files here, run

```bash
python scripts/build_pathway_masks.py
```

to generate the protein-by-pathway masks under `data/processed/`.
