test_that("the journal is read and filtered without Python", {
  j <- tempfile(fileext = ".jsonl")
  recs <- c(
    '{"schema": "geminga.journal/1", "t": 1760000000.5, "op": "read_window", "dataset": {"path": "/data/chip.gef", "kind": "gef"}, "unit": "spots", "window": [1600, 3000, 1400, 2100], "level": {"bin": 50}, "genes": ["GFAP", "SOX2"], "units": 48213, "bytes": 578556, "seconds": 0.21, "via": "explorer"}',
    '{"schema": "geminga.journal/1", "t": 1760000100, "op": "load", "dataset": {"path": "/data/atlas.h5ad", "kind": "h5ad"}, "unit": "cells", "window": [0, 5000], "level": {}, "genes": [], "units": 5000, "bytes": 1200000, "seconds": 0.9, "via": "script"}',
    'not json at all',
    '{"schema": "something.else/1", "op": "load"}')
  writeLines(recs, j)
  all <- read_journal(j)
  expect_equal(nrow(all), 2)
  expect_equal(all$op, c("read_window", "load"))
  expect_equal(all$window[[1]], c(1600, 3000, 1400, 2100))
  expect_equal(all$level[[1]], "bin=50")
  expect_equal(all$genes[[1]], "GFAP; SOX2")
  expect_s3_class(all$t, "POSIXct")
  expect_equal(nrow(read_journal(j, gene = "GFAP")), 1)
  expect_equal(nrow(read_journal(j, dataset = "atlas")), 1)
  expect_equal(nrow(read_journal(j, op = "load")), 1)
  expect_equal(nrow(read_journal(j, since = as.POSIXct(1760000050, origin = "1970-01-01"))), 1)
  expect_error(read_journal(tempfile()), "no journal")
})

test_that("a sheet of datasets reads back as a data.frame", {
  f <- tempfile(fileext = ".csv")
  writeLines(c("id,title,accession,species,n_cells,check",
               "GSE131928,Neftel 2019,GSE131928,Homo sapiens,24000,found",
               "GSE999999,Made up,GSE999999,,,missing"), f)
  d <- read_leads(f)
  expect_equal(d$id, c("GSE131928", "GSE999999"))
  expect_equal(d$n_cells, c(24000, NA))
  expect_true(is.na(d$species[[2]]))
})

test_that("harvest folders written by GEMINGA are read: manifest, NDJSON, .npy, Parquet", {
  skip_on_os("windows")
  skip_if_not(nzchar(.python()) && .python_has("geminga"), "geminga (Python) is needed to write a harvest")
  folder <- tempfile("harvest-")
  script <- tempfile(fileext = ".py")
  writeLines(c(
    "import sys, numpy as np, pyarrow as pa, geminga as g",
    "h = g.harvest(sys.argv[1])",
    "t = pa.table({'x': np.arange(5, dtype=np.int64), 'gene': ['A','B','C','D','E'], 'v': np.linspace(0, 1, 5)})",
    "for fmt in ('parquet', 'ndjson'):",
    "    h.add_table(f'cells_{fmt}', t, fmt=fmt, source='test', note='from R tests')",
    "h.add_table('grid', np.arange(12, dtype=np.int64).reshape(3, 4), fmt='npy', source='test')",
    "h.add_table('mat', np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32), fmt='npy', source='test')",
    "h.write_manifest()"), script)
  rc <- system2(.python(), c(shQuote(script), shQuote(folder)), stdout = TRUE, stderr = TRUE)
  skip_if(!file.exists(file.path(folder, "manifest.json")), paste("could not write a harvest:", paste(rc, collapse = "\n")))
  h <- read_harvest(folder)
  expect_true(all(c("cells_parquet", "cells_ndjson", "grid", "mat") %in% h$name))
  expect_true(all(file.exists(h$file)))
  expect_match(attr(h, "manifest")$schema, "^geminga\\.harvest")
  nd <- harvest_region(folder, "cells_ndjson")
  expect_equal(nd$gene, c("A", "B", "C", "D", "E"))
  grid <- harvest_region(folder, "grid")
  expect_equal(dim(grid), c(3, 4))
  expect_equal(grid[2, 3], 6)                       # row-major, as NumPy wrote it
  mat <- harvest_region(folder, "mat")
  expect_equal(mat[2, 1], 3.5)
  if (requireNamespace("arrow", quietly = TRUE)) {
    pq <- harvest_region(folder, "cells_parquet")
    expect_equal(pq$x, 0:4)
  } else {
    expect_error(harvest_region(folder, "cells_parquet"), "install.packages")
  }
  expect_error(harvest_region(folder, "nope"), "no region")
  expect_error(read_harvest(tempdir()), "not a harvest folder")
})
