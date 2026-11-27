CHAT <- paste(
  "You said: single-cell and spatial datasets of human glioblastoma?",
  "",
  "Claude: 1. **Neftel et al. 2019** - Smart-seq2 of human glioblastoma, GSE131928, 24,000 cells.",
  "2. **Ren et al. 2023** - Visium of glioblastoma sections, PRJNA994130.",
  sep = "\n")

test_that("the tools answer from R, and what R keeps is credited to R", {
  skip_without_server()
  s <- start_server()
  on.exit(stop_server(s), add = TRUE)
  g <- geminga_connect(s$url, s$token)
  expect_s3_class(g, "geminga_client")
  expect_match(capture.output(print(g)), "interface")

  tools <- geminga_tools(g)
  expect_true(all(c("find_datasets", "pick_up_datasets", "keep_datasets", "check_accessions") %in% tools$name))

  picked <- pick_up_datasets(g, CHAT)
  expect_equal(picked$id, c("GSE131928", "PRJNA994130"))
  expect_equal(picked$organism[[1]], "Homo sapiens")
  expect_equal(picked$n_cells[[1]], 24000)

  ids <- keep_datasets(g, data.frame(accession = c("E-MTAB-8410", "GSE84465"),
                                     organism = c("mouse", "human"), assay = c("10x Chromium", "Smart-seq2"),
                                     n_cells = c(41000, NA)))
  expect_equal(ids, c("E-MTAB-8410", "GSE84465"))
  kept <- kept_datasets(g)
  expect_setequal(kept$id, c("GSE131928", "PRJNA994130", "E-MTAB-8410", "GSE84465"))
  expect_match(kept$sources[kept$id == "GSE84465"], "^r$")
  expect_equal(kept$organism[kept$id == "E-MTAB-8410"], "Mus musculus")

  convs <- conversations(g)
  expect_true("agents" %in% convs$id)
  expect_s3_class(convs$updated, "POSIXct")

  b <- basket(g, "agents")
  expect_equal(nrow(b), 4)
  expect_true(all(c("id", "accession", "species", "modalities", "check", "named_by") %in% names(b)))

  chk <- check_accessions(g, "EGAS00001004422")        # an archive that cannot be asked: no network needed
  expect_equal(chk$state, "unknown")
  expect_match(chk$url, "ega-archive.org")

  top <- dataset_topics(g)
  expect_gte(top$n_topics, 1)
  expect_true(nrow(top$topics) >= 1)

  found <- find_datasets(g, "anything")
  expect_s3_class(found, "data.frame")
  expect_true(all(c("type", "title") %in% names(found)))

  expect_error(geminga_call(g, "no_such_tool"), "no tool")
  expect_error(geminga_call(g, "look_inside"), "target")
  expect_error(geminga_connect(s$url, "wrong-token"), "401")
  expect_error(geminga_connect(s$url, ""), "token")
})
