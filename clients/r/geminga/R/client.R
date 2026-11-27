# The HTTP client: GEMINGA's tools as R functions, against a running `geminga-ui`.
#
# Every call sends the server's token as a Bearer token and says it comes from R
# (X-Geminga-Caller: r), so what R keeps shows in the basket as named by R.

#' Connect to a running geminga-ui
#'
#' @param url the interface's address; `GEMINGA_UI_URL` or http://127.0.0.1:8765 by default.
#' @param token the token in the link geminga-ui printed; `GEMINGA_UI_TOKEN` by default.
#'   Start the server with `geminga-ui --token <yours>` to keep it the same between runs.
#' @return a client to pass to the other functions.
geminga_connect <- function(url = Sys.getenv("GEMINGA_UI_URL", "http://127.0.0.1:8765"),
                            token = Sys.getenv("GEMINGA_UI_TOKEN")) {
  if (!nzchar(token)) {
    stop("give the token in the link geminga-ui printed (token = , or GEMINGA_UI_TOKEN)", call. = FALSE)
  }
  client <- structure(list(url = sub("/+$", "", url), token = token), class = "geminga_client")
  hello <- .request(client, "GET", "/api/hello")
  client$versions <- c(geminga = hello$geminga, geminga_ui = hello$ui)
  client
}

#' Print a client
#' @param x a client.
#' @param ... ignored.
#' @export
print.geminga_client <- function(x, ...) {
  cat(sprintf("<geminga %s, interface %s at %s>\n", x$versions[["geminga"]],
              x$versions[["geminga_ui"]], x$url))
  invisible(x)
}

.request <- function(client, method, path, body = NULL, query = NULL, as = "json") {
  h <- curl::new_handle()
  headers <- list(Authorization = paste("Bearer", client$token), `X-Geminga-Caller` = "r",
                  `User-Agent` = "geminga-r")
  if (!is.null(body)) {
    headers[["Content-Type"]] <- "application/json"
    curl::handle_setopt(h, customrequest = method,
                        postfields = jsonlite::toJSON(body, auto_unbox = TRUE, null = "null", na = "null"))
  } else {
    curl::handle_setopt(h, customrequest = method)
  }
  do.call(curl::handle_setheaders, c(list(h), headers))
  url <- paste0(client$url, path)
  if (length(query)) {
    query <- query[!vapply(query, is.null, logical(1))]
    if (length(query)) {
      url <- paste0(url, "?", paste(names(query), vapply(query, function(v) curl::curl_escape(as.character(v)), ""),
                                    sep = "=", collapse = "&"))
    }
  }
  res <- tryCatch(curl::curl_fetch_memory(url, handle = h), error = function(e) {
    stop(sprintf("cannot reach geminga-ui at %s: %s", client$url, conditionMessage(e)), call. = FALSE)
  })
  text <- rawToChar(res$content)
  Encoding(text) <- "UTF-8"
  if (res$status_code >= 400) {
    msg <- tryCatch(jsonlite::fromJSON(text)$error, error = function(e) NULL)
    stop(sprintf("geminga-ui answered %d: %s", res$status_code, if (is.null(msg)) text else msg), call. = FALSE)
  }
  if (as == "text") return(text)
  if (!nzchar(text)) return(NULL)
  jsonlite::fromJSON(text, simplifyVector = FALSE)
}

# a list of records (each a named list) as a data.frame; list cells are joined with "; "
.frame <- function(records, columns = NULL) {
  if (!length(records)) {
    if (is.null(columns)) return(data.frame())
    return(as.data.frame(setNames(replicate(length(columns), character(0), simplify = FALSE), columns),
                         stringsAsFactors = FALSE))
  }
  cols <- columns %||% unique(unlist(lapply(records, names)))
  out <- lapply(cols, function(k) {
    vals <- lapply(records, function(r) r[[k]])
    flat <- vapply(vals, function(v) {
      if (is.null(v) || length(v) == 0) NA_character_
      else if (is.list(v)) paste(vapply(v, function(x) paste(unlist(x), collapse = ":"), ""), collapse = "; ")
      else if (length(v) > 1) paste(v, collapse = "; ")
      else as.character(v)
    }, character(1))
    num <- suppressWarnings(as.numeric(flat))
    if (all(is.na(flat) | !is.na(num)) && any(!is.na(flat)) &&
        all(vapply(vals, function(v) is.null(v) || is.numeric(v), logical(1)))) num else flat
  })
  names(out) <- cols
  as.data.frame(out, stringsAsFactors = FALSE, check.names = FALSE)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

#' The tools geminga-ui offers
#' @return a data.frame: name, title, read_only, description.
#' @param client a client from `geminga_connect()`.
geminga_tools <- function(client) {
  r <- .request(client, "GET", "/api/tools")
  .frame(r$tools, c("name", "title", "read_only", "description"))
}

#' Call any tool by name
#'
#' @param tool a tool's name (see `geminga_tools()`).
#' @param ... its arguments, as named R values.
#' @param conversation keep what the tool keeps in this Console conversation (default: "From agents").
#' @return the tool's result as a list.
#' @inheritParams geminga_tools
geminga_call <- function(client, tool, ..., conversation = NULL) {
  args <- list(...)
  if (!length(args)) args <- structure(list(), names = character(0))
  .request(client, "POST", paste0("/api/tools/", tool), body = args, query = list(conversation = conversation))
}

#' Find datasets already on the machine geminga-ui runs on
#' @return a data.frame: type, title, sub (where), kind, family, state, id.
#' @inheritParams geminga_tools
#' @param query words, a file name, an accession or a gene.
#' @param limit at most this many results (1 to 50).
find_datasets <- function(client, query, limit = 10) {
  r <- geminga_call(client, "find_datasets", query = query, limit = limit)
  .frame(r$found, c("type", "title", "sub", "kind", "family", "state", "id"))
}

#' The first or last records of a dataset: a path, a URL (read in place) or an accession
#' @return a list: format, title, what_it_is, facts, blocks.
#' @inheritParams geminga_tools
#' @param target a path under geminga-ui's folders, an http(s)/ftp URL, or an accession.
#' @param end "head" (the first records) or "tail" (the last).
#' @param n how many records (1 to 30).
#' @param region a genomic region (chr2:1,000,000-2,000,000), a modality or a sheet name.
look_inside <- function(client, target, end = c("head", "tail"), n = 8, region = NULL) {
  end <- match.arg(end)
  args <- list(target = target, end = end, n = n)
  if (!is.null(region)) args$region <- region
  do.call(geminga_call, c(list(client, "look_inside"), args))
}

.lead_columns <- c("id", "title", "repository", "organism", "tissue", "assay", "disease", "platform",
                   "n_cells", "n_samples", "year", "authors", "doi", "other_accessions", "sources", "topic")

#' The datasets a text names: a chat with Claude, Gemini or ChatGPT, a list, a paragraph
#' @param keep also keep them in a basket (`conversation`, or "From agents").
#' @return a data.frame, one row per dataset.
#' @inheritParams geminga_call
#' @param text the text to read (a character vector is joined with newlines).
pick_up_datasets <- function(client, text, keep = TRUE, conversation = NULL) {
  r <- geminga_call(client, "pick_up_datasets", text = paste(text, collapse = "\n"), keep = keep,
                    conversation = conversation)
  .frame(r$datasets, .lead_columns)
}

#' Ask each archive whether accessions exist and what they are
#' @return a data.frame: accession, state (found, missing, private, unknown), repository,
#'   title, organism, url, note.
#' @inheritParams geminga_call
#' @param accessions a character vector of accessions (any number; asked ten at a time).
check_accessions <- function(client, accessions, conversation = NULL) {
  accessions <- as.character(accessions)
  out <- list()
  for (i in seq(1, length(accessions), by = 10)) {          # the tool takes ten at a time
    part <- accessions[i:min(i + 9, length(accessions))]
    r <- geminga_call(client, "check_accessions", accessions = as.list(part), conversation = conversation)
    out <- c(out, r$checked)
  }
  .frame(out, c("accession", "state", "repository", "title", "organism", "url", "note"))
}

#' Keep datasets in a basket
#' @param datasets a data.frame with an `accession` column and any of title, organism,
#'   tissue, assay, disease, platform, n_cells, n_samples, notes.
#' @return the ids kept (the main accession of each).
#' @inheritParams geminga_call
keep_datasets <- function(client, datasets, conversation = NULL) {
  if (is.character(datasets)) datasets <- data.frame(accession = datasets, stringsAsFactors = FALSE)
  if (!"accession" %in% names(datasets)) stop("datasets needs an accession column", call. = FALSE)
  allowed <- c("accession", "title", "organism", "tissue", "assay", "disease", "platform", "n_cells",
               "n_samples", "notes")
  rows <- lapply(seq_len(nrow(datasets)), function(i) {
    r <- lapply(intersect(names(datasets), allowed), function(k) datasets[[k]][[i]])
    names(r) <- intersect(names(datasets), allowed)
    r <- r[!vapply(r, function(v) is.null(v) || (length(v) == 1 && is.na(v)), logical(1))]
    for (k in c("n_cells", "n_samples")) if (!is.null(r[[k]])) r[[k]] <- as.integer(r[[k]])
    r
  })
  r <- geminga_call(client, "keep_datasets", datasets = rows, conversation = conversation)
  unlist(r$kept)
}

#' The datasets kept in a basket
#' @return a data.frame, with `check` (what the archive said) when they were checked.
#' @inheritParams geminga_tools
#' @param conversation a Console conversation's id; "agents" is "From agents".
kept_datasets <- function(client, conversation = "agents") {
  r <- geminga_call(client, "list_kept_datasets", conversation = conversation)
  rows <- lapply(r$datasets, function(d) {
    if (!is.null(d$check)) {
      d$check_state <- d$check$state
      d$archive_title <- d$check$title %||% NA_character_
      d$check <- NULL
    }
    d
  })
  .frame(rows, c(.lead_columns, "check_state", "archive_title"))
}

#' Keywords and LDA topics over a basket
#' @return a list: n_topics, topics (a data.frame: label, share, words, datasets), keywords.
#' @inheritParams kept_datasets
#' @param n_topics fix the number of topics (1 to 8); chosen from the data otherwise.
dataset_topics <- function(client, conversation = "agents", n_topics = NULL) {
  args <- list(client, "dataset_topics", conversation = conversation)
  if (!is.null(n_topics)) args$n_topics <- as.integer(n_topics)
  r <- do.call(geminga_call, args)
  list(n_topics = r$n_topics, topics = .frame(r$topics, c("label", "share", "words", "datasets")),
       keywords = unlist(r$keywords))
}

#' Every route to an accession's files, with sizes and cost; nothing is downloaded
#' @return a list: files, total_bytes, cheapest_cost_usd, streamable, best_route, explain.
#' @inheritParams geminga_tools
#' @param accession GSE…, SRR…, PRJNA…, E-MTAB-…, a Zenodo DOI …
#' @param offline price from what is known without asking the archives.
plan_fetch <- function(client, accession, offline = FALSE) {
  geminga_call(client, "plan_fetch", accession = accession, offline = offline)
}

#' The Console's conversations
#' @return a data.frame: id, title, datasets, found, messages, updated (POSIXct), model.
#' @inheritParams geminga_tools
conversations <- function(client) {
  r <- .request(client, "GET", "/api/console/conversations")
  df <- .frame(r$conversations, c("id", "title", "datasets", "found", "messages", "updated", "model"))
  if (nrow(df)) df$updated <- as.POSIXct(df$updated, origin = "1970-01-01")
  df
}

#' A basket as the CSV the Inventory reads, with topics and what the archives said
#' @return a data.frame, one row per dataset.
#' @inheritParams kept_datasets
basket <- function(client, conversation = "agents") {
  text <- .request(client, "GET", paste0("/api/console/conversations/", curl::curl_escape(conversation),
                                         "/sheet.csv"), as = "text")
  read_leads(text = text)
}
