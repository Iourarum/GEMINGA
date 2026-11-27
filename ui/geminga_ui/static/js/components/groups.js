// How datasets are grouped for the sky and the gallery: the screen families, and genomic files.

export const GROUPS = [
  { id: "map", label: "Maps", icon: "map", what: "Stereo-seq chips, Visium and Xenium" },
  { id: "rows", label: "Cells and tables", icon: "rows", what: "h5ad, 10x, Parquet, tables" },
  { id: "image", label: "Images", icon: "image", what: "TIFF, OME-TIFF, Zarr" },
  { id: "volume", label: "Volumes", icon: "volume", what: "NIfTI, DICOM" },
  { id: "sequence", label: "Reads", icon: "sequence", what: "FASTQ, FASTA" },
  { id: "genome", label: "Genomic", icon: "gene", what: "VCF, BAM, BED, GFF, by region" },
  { id: "other", label: "Other", icon: "file", what: "identified, not opened here" },
];
export const groupOf = (e) => e.group || e.family || "other";
export const groupIcon = (id) => (GROUPS.find((g) => g.id === id) || GROUPS[GROUPS.length - 1]).icon;
