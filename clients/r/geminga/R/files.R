# What GEMINGA writes to disk, read without Python and without a server.

#' Read a sheet of datasets written by GEMINGA (`write_sheet`, a basket's CSV)
#' @param path a CSV file.
#' @param text the CSV's contents, instead of a file.
#' @return a data.frame; facet columns (species, tissue, modalities …) stay "; "-joined text,
#'   split them with `strsplit(x, "; ")`.
read_leads <- function(path = NULL, text = NULL) {
  df <- if (!is.null(text)) utils::read.csv(text = text, stringsAsFactors = FALSE, check.names = FALSE,
                                            na.strings = c("", "NA"))
        else utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE, na.strings = c("", "NA"))
  df
}

#' Read the journal: every piece of a dataset GEMINGA streamed, with its exact coordinates
#'
#' Lines are filtered as text before they are parsed, so a large journal costs what the
#' matching lines cost.
#' @param path the journal; `GEMINGA_JOURNAL`, or ~/.geminga/journal.jsonl.
#' @param dataset keep records whose dataset path contains this text.
#' @param op keep these operations ("load", "chunks", "read_window", "overview", "select", …).
#' @param gene keep records that read this gene.
#' @param since keep records at or after this time (POSIXct, or something `as.POSIXct` reads).
#' @return a data.frame: t, op, path, kind, unit, window (list column), level, genes,
#'   units, bytes, seconds, via, note, host, session.
read_journal <- function(path = Sys.getenv("GEMINGA_JOURNAL", "~/.geminga/journal.jsonl"),
                         dataset = NULL, op = NULL, gene = NULL, since = NULL) {
  path <- path.expand(path)
  if (!file.exists(path)) stop(sprintf("no journal at %s", path), call. = FALSE)
  lines <- readLines(path, warn = FALSE, encoding = "UTF-8")
  lines <- lines[nzchar(lines)]
  if (!is.null(dataset)) lines <- lines[grepl(dataset, lines, fixed = TRUE)]
  if (!is.null(gene)) lines <- lines[grepl(paste0("\"", gene, "\""), lines, fixed = TRUE)]
  recs <- lapply(lines, function(l) tryCatch(jsonlite::fromJSON(l, simplifyVector = FALSE), error = function(e) NULL))
  recs <- Filter(function(r) !is.null(r) && identical(r$schema %||% "geminga.journal/1", "geminga.journal/1"), recs)
  if (!is.null(op)) recs <- Filter(function(r) (r$op %||% "") %in% op, recs)
  if (!is.null(dataset)) recs <- Filter(function(r) grepl(dataset, r$dataset$path %||% "", fixed = TRUE), recs)
  if (!is.null(gene)) recs <- Filter(function(r) gene %in% unlist(r$genes), recs)
  if (!is.null(since)) {
    t0 <- as.numeric(as.POSIXct(since))
    recs <- Filter(function(r) (r$t %||% 0) >= t0, recs)
  }
  chr <- function(k, sub = NULL) vapply(recs, function(r) {
    v <- if (is.null(sub)) r[[k]] else r[[k]][[sub]]
    if (is.null(v) || length(v) == 0) NA_character_ else paste(unlist(v), collapse = "; ")
  }, character(1))
  num <- function(k) vapply(recs, function(r) as.numeric(r[[k]] %||% NA_real_), numeric(1))
  df <- data.frame(
    t = as.POSIXct(num("t"), origin = "1970-01-01"),
    op = chr("op"), path = chr("dataset", "path"), kind = chr("dataset", "kind"), unit = chr("unit"),
    level = vapply(recs, function(r) {
      lv <- r$level
      if (is.null(lv) || !length(lv)) NA_character_
      else paste(names(lv), unlist(lv), sep = "=", collapse = ", ")
    }, character(1)),
    genes = chr("genes"), units = num("units"), bytes = num("bytes"), seconds = num("seconds"),
    via = chr("via"), note = chr("note"), host = chr("host"), session = chr("session"),
    stringsAsFactors = FALSE)
  df$window <- lapply(recs, function(r) as.numeric(unlist(r$window)))
  df
}

#' Read a harvest folder's manifest: the regions GEMINGA cut for other tools
#' @param folder a harvest folder (it holds manifest.json).
#' @return a data.frame, one row per region: name, kind, source, window, zoom, bin_size,
#'   genes, format, rows, bytes, sha256, file (its full path), targets, note.
read_harvest <- function(folder) {
  mp <- file.path(path.expand(folder), "manifest.json")
  if (!file.exists(mp)) stop(sprintf("%s holds no manifest.json: not a harvest folder", folder), call. = FALSE)
  m <- jsonlite::fromJSON(mp, simplifyVector = FALSE)
  if (!grepl("^geminga\\.harvest", m$schema %||% "")) {
    stop(sprintf("%s is not a GEMINGA harvest manifest (schema %s)", mp, m$schema %||% "missing"), call. = FALSE)
  }
  regs <- m$regions
  get <- function(k) vapply(regs, function(r) {
    v <- r[[k]]
    if (is.null(v) || !length(v)) NA_character_ else paste(unlist(v), collapse = "; ")
  }, character(1))
  getn <- function(k) vapply(regs, function(r) as.numeric(r[[k]] %||% NA_real_), numeric(1))
  files <- vapply(regs, function(r) {
    p <- r$path %||% ""
    if (!nzchar(p)) NA_character_ else if (grepl("^(/|[A-Za-z]:)", p)) p else file.path(path.expand(folder), p)
  }, character(1))
  df <- data.frame(name = get("name"), kind = get("kind"), source = get("source"), window = get("window"),
                   zoom = getn("zoom"), bin_size = getn("bin_size"), genes = get("genes"), format = get("format"),
                   rows = getn("rows"), bytes = getn("bytes"), sha256 = get("sha256"), file = files,
                   targets = get("targets"), note = get("note"), stringsAsFactors = FALSE)
  attr(df, "manifest") <- m[setdiff(names(m), "regions")]
  df
}

#' Read one region of a harvest folder into R
#'
#' Parquet and Arrow regions need the `arrow` package; NDJSON regions are read with jsonlite.
#' The file's SHA-256 is checked against the manifest when `verify = TRUE` (needs `digest`
#' or `openssl`, whichever is installed; skipped with a message otherwise).
#' @return a data.frame (or an Arrow Table with `as_data_frame = FALSE`).
#' @inheritParams read_harvest
#' @param name the region's name.
#' @param as_data_frame for Parquet and Arrow: a data.frame, or the Arrow Table.
#' @param verify check the file's SHA-256 against the manifest first.
harvest_region <- function(folder, name, as_data_frame = TRUE, verify = FALSE) {
  h <- read_harvest(folder)
  row <- h[h$name == name, , drop = FALSE]
  if (!nrow(row)) stop(sprintf("no region %s in %s; there are: %s", name, folder, paste(h$name, collapse = ", ")),
                       call. = FALSE)
  f <- row$file[[1]]
  if (verify && !is.na(row$sha256[[1]])) .verify_sha256(f, row$sha256[[1]])
  fmt <- row$format[[1]]
  if (fmt %in% c("parquet", "arrow", "ipc", "feather")) {
    if (!requireNamespace("arrow", quietly = TRUE)) {
      stop(sprintf("region %s is %s: install.packages(\"arrow\") to read it", name, fmt), call. = FALSE)
    }
    if (fmt == "parquet") return(arrow::read_parquet(f, as_data_frame = as_data_frame))
    return(arrow::read_feather(f, as_data_frame = as_data_frame))
  }
  if (fmt %in% c("ndjson", "jsonl")) return(jsonlite::stream_in(file(f), verbose = FALSE))
  if (fmt == "csv") return(utils::read.csv(f, stringsAsFactors = FALSE))
  if (fmt == "npy") return(read_npy(f))
  stop(sprintf("region %s is %s, which this client does not read", name, fmt), call. = FALSE)
}

.verify_sha256 <- function(path, want) {
  got <- if (requireNamespace("digest", quietly = TRUE)) digest::digest(file = path, algo = "sha256")
         else if (requireNamespace("openssl", quietly = TRUE)) paste(openssl::sha256(file(path)))
         else { message("install digest or openssl to verify checksums; not verified"); return(invisible(NA)) }
  if (!identical(tolower(got), tolower(want))) stop(sprintf("%s: checksum does not match the manifest", path), call. = FALSE)
  invisible(TRUE)
}

#' Read a NumPy .npy file (little-endian numbers, C or Fortran order) into a vector or array
#' @param path a .npy file.
#' @return a vector, matrix or array.
read_npy <- function(path) {
  con <- file(path, "rb")
  on.exit(close(con))
  magic <- readBin(con, "raw", 6)
  if (!identical(magic, as.raw(c(0x93, charToRaw("NUMPY"))))) stop(sprintf("%s is not a .npy file", path), call. = FALSE)
  ver <- as.integer(readBin(con, "raw", 2))
  hlen <- if (ver[1] == 1) readBin(con, "integer", 1, size = 2, signed = FALSE, endian = "little")
          else readBin(con, "integer", 1, size = 4, endian = "little")
  header <- rawToChar(readBin(con, "raw", hlen))
  descr <- sub(".*'descr':\\s*'([^']+)'.*", "\\1", header)
  fortran <- grepl("'fortran_order':\\s*True", header)
  shape_txt <- sub(".*'shape':\\s*\\(([^)]*)\\).*", "\\1", header)
  shape <- as.integer(Filter(nzchar, trimws(strsplit(shape_txt, ",")[[1]])))
  n <- if (length(shape)) prod(shape) else 1L
  spec <- switch(descr,
    "<f8" = list("double", 8, TRUE), "<f4" = list("double", 4, TRUE),
    "<i8" = list("integer", 8, TRUE), "<i4" = list("integer", 4, TRUE), "<i2" = list("integer", 2, TRUE),
    "<u2" = list("integer", 2, FALSE), "|u1" = list("integer", 1, FALSE), "|i1" = list("integer", 1, TRUE),
    "<u4" = list("double", 4, FALSE), "|b1" = list("logical", 1, TRUE),
    stop(sprintf("%s: dtype %s is not read by this client", path, descr), call. = FALSE))
  if (descr == "<i8") {
    v <- readBin(con, "double", n, size = 8, endian = "little")   # read the bits, then reinterpret
    v <- .int64_from_double_bits(v)
  } else if (descr == "<u4") {
    lo <- readBin(con, "integer", n, size = 4, endian = "little")
    v <- ifelse(lo < 0, lo + 2^32, lo)
  } else if (descr == "|b1") {
    v <- as.logical(readBin(con, "integer", n, size = 1, signed = FALSE))
  } else {
    v <- readBin(con, spec[[1]], n, size = spec[[2]], signed = spec[[3]], endian = "little")
  }
  if (length(shape) <= 1) return(v)
  if (fortran) return(array(v, dim = shape))
  aperm(array(v, dim = rev(shape)), rev(seq_along(shape)))
}

# int64 values carried in doubles' bits, back to numbers (exact up to 2^53)
.int64_from_double_bits <- function(x) {
  raw <- writeBin(x, raw(), size = 8, endian = "little")
  m <- matrix(as.integer(raw), nrow = 8)
  lo <- colSums(m[1:4, , drop = FALSE] * c(1, 256, 65536, 16777216))
  hi <- colSums(m[5:8, , drop = FALSE] * c(1, 256, 65536, 16777216))
  neg <- hi >= 2^31
  ifelse(neg, (hi - 2^32) * 2^32 + lo, hi * 2^32 + lo)
}
