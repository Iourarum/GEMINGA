# A geminga-ui started for the tests, on a free port, with a home of its own.

.repo_root <- function() normalizePath(file.path(testthat::test_path(), "..", "..", "..", "..", ".."), mustWork = FALSE)

.python <- function() {
  py <- Sys.getenv("GEMINGA_TEST_PYTHON", Sys.which("python3"))
  if (!nzchar(py)) return("")
  py
}

.pythonpath <- function() {
  ui <- file.path(.repo_root(), "ui")
  old <- Sys.getenv("PYTHONPATH")
  if (dir.exists(file.path(ui, "geminga_ui"))) paste(c(ui, if (nzchar(old)) old), collapse = .Platform$path.sep) else old
}

.python_has <- function(module) {
  py <- .python()
  if (!nzchar(py)) return(FALSE)
  out <- suppressWarnings(system2(py, c("-c", shQuote(paste("import", module))), stdout = FALSE, stderr = FALSE,
                                  env = paste0("PYTHONPATH=", .pythonpath())))
  identical(out, 0L)
}

skip_without_server <- function() {
  skip_on_os("windows")
  skip_if_not(nzchar(.python()), "no python3 to run geminga-ui")
  skip_if_not(.python_has("geminga_ui"), "geminga_ui is not importable")
}

start_server <- function() {
  home <- tempfile("geminga-r-")
  dir.create(file.path(home, "data"), recursive = TRUE)
  port <- 18000 + sample.int(2000, 1)
  token <- paste0("r-test-", paste(sample(c(letters, 0:9), 20, TRUE), collapse = ""))
  env <- sprintf("GEMINGA_UI_HOME=%s GEMINGA_JOURNAL=%s PYTHONPATH=%s", shQuote(file.path(home, "ui")),
                 shQuote(file.path(home, "journal.jsonl")), shQuote(.pythonpath()))
  cmd <- sprintf("%s %s -m geminga_ui --port %d --token %s --no-browser --no-index --root %s > %s 2>&1 & echo $!",
                 env, shQuote(.python()), port, token, shQuote(file.path(home, "data")),
                 shQuote(file.path(home, "server.log")))
  pid <- as.integer(system(cmd, intern = TRUE))
  url <- sprintf("http://127.0.0.1:%d", port)
  for (i in 1:150) {
    ok <- tryCatch({ geminga_connect(url, token); TRUE }, error = function(e) FALSE)
    if (ok) break
    Sys.sleep(0.2)
  }
  if (!ok) stop("geminga-ui did not start: ", paste(readLines(file.path(home, "server.log")), collapse = "\n"))
  list(url = url, token = token, pid = pid, home = home)
}

stop_server <- function(s) {
  tools::pskill(s$pid)
  unlink(s$home, recursive = TRUE)
}
