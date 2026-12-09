# CellChat v2 native scores on a bench_ccc_export cache (environment: cellchat).
#
# Per unit u and group g (cells of that subset only; slides are CellChat samples):
#   data       log1p(counts / lib * 1e4), lib = total counts over all genes (cache obs)
#   database   the cache's seeded pairs, pathway_name = program, annotation "Cell-Cell Contact"
#   genes      identifyOverExpressedGenes(do.DE = FALSE, min.cells = MIN_CELLS) (authors' advice
#              for small panels), identifyOverExpressedInteractions
#   spatial    ratio 1 (coordinates in micrometres), tol = half the minimum 1-NN distance of the
#              slide (authors' CosMx advice); computeCommunProb(truncatedMean, trim 0.1,
#              distance.use = FALSE, interaction.range = 250, contact.dependent = TRUE,
#              contact.range = cache contact range, nboot 100, seed 1) as in the authors'
#              multi-sample spatial tutorial; filterCommunication(min.cells = MIN_CELLS);
#              computeCommunProbPathway(thresh 0.05)
#   score      netP$prob[s, r, program] (0 where the program has no significant pair); only
#              types with >= MIN_CELLS cells in the subset are written (others become NaN)
#
# Output: <scores>/<run>/cellchat/native_long.csv.gz (u, g, s, r, d, value) and info_r.json;
# bench_ccc_tools.py --tool cellchat converts it to native.npz.
#
# Usage: Rscript bench_ccc_cellchat.R <cache_run_dir> <scores_root> <jobs>

suppressPackageStartupMessages({
  library(CellChat)
  library(Matrix)
  library(jsonlite)
  library(parallel)
})

MIN_CELLS <- 10
NORM_TARGET <- 1e4
INTERACTION_RANGE <- 250
TRIM <- 0.1
NBOOT <- 100
SEED <- 1L
PVAL <- 0.05

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("usage: Rscript bench_ccc_cellchat.R <cache_run_dir> <scores_root> <jobs>")
run_dir <- args[1]
scores_root <- args[2]
jobs <- as.integer(args[3])
t0 <- Sys.time()

meta <- fromJSON(file.path(run_dir, "meta.json"))
lr <- read.csv(file.path(run_dir, "lr.csv"), stringsAsFactors = FALSE)
var <- readLines(file.path(run_dir, "slides", "var.txt"))
type_names <- meta$type_names
program_names <- meta$program_names
contact_range <- meta$contact_range_um
if (!all(lr$pathway %in% program_names)) stop("lr.csv pathway not in meta program_names")
if (!all(c(lr$ligand, lr$receptor) %in% var)) stop("seeded feature missing from var.txt")

db <- updateCellChatDB(
  db = data.frame(ligand = lr$ligand, receptor = lr$receptor, pathway_name = lr$pathway,
                  annotation = "Cell-Cell Contact", stringsAsFactors = FALSE),
  gene_info = data.frame(Symbol = var, stringsAsFactors = FALSE))
if (nrow(db$interaction) != nrow(lr)) stop("CellChat database lost seeded pairs")

# ---------------------------------------------------------------------------- load all slides
slides <- setdiff(list.dirs(file.path(run_dir, "slides"), full.names = FALSE, recursive = FALSE), "")
X_list <- list(); obs_list <- list(); tol <- c()
for (s in slides) {
  d <- file.path(run_dir, "slides", s)
  X <- as(readMM(gzfile(file.path(d, "X.mtx.gz"))), "CsparseMatrix")
  obs <- read.csv(file.path(d, "obs.csv"), stringsAsFactors = FALSE)
  if (ncol(X) != nrow(obs) || nrow(X) != length(var)) stop("slide ", s, ": shape mismatch")
  obs$slide <- s
  colnames(X) <- paste0("c", obs$cell)
  rownames(X) <- var
  nn <- BiocNeighbors::findKNN(as.matrix(obs[, c("x", "y")]), k = 1,
                               BNPARAM = BiocNeighbors::KmknnParam())$distance[, 1]
  tol[s] <- min(nn[nn > 0]) / 2
  X_list[[s]] <- X
  obs_list[[s]] <- obs
}
X <- do.call(cbind, X_list)
obs <- do.call(rbind, obs_list)
rownames(obs) <- colnames(X)
if (any(obs$lib <= 0 & Matrix::colSums(X) > 0)) stop("cells with counts but non-positive lib")
norm <- X %*% Diagonal(x = NORM_TARGET / pmax(obs$lib, 1e-12))
norm@x <- log1p(norm@x)
dimnames(norm) <- dimnames(X)

subset_scores <- function(task) {
  u <- task$u; g <- task$g
  keep <- obs$unit == u & obs$group == g
  ct <- table(obs$cell_type[keep])
  types <- names(ct)[ct >= MIN_CELLS]
  if (length(types) == 0) return(NULL)
  idx <- which(keep & obs$cell_type %in% types)
  o <- obs[idx, ]
  smp <- unique(o$slide)
  m <- data.frame(labels = factor(o$cell_type, levels = sort(types)),
                  samples = factor(o$slide, levels = smp), row.names = rownames(o))
  coords <- as.matrix(o[, c("x", "y")]); rownames(coords) <- rownames(o)
  sf <- data.frame(ratio = rep(1, length(smp)), tol = unname(tol[smp]), row.names = smp)
  cc <- suppressMessages(createCellChat(object = norm[, idx, drop = FALSE], meta = m,
                                        group.by = "labels", datatype = "spatial",
                                        coordinates = coords, spatial.factors = sf))
  cc@DB <- db
  cc <- subsetData(cc)
  cc <- identifyOverExpressedGenes(cc, do.DE = FALSE, min.cells = MIN_CELLS)
  cc <- identifyOverExpressedInteractions(cc)
  out <- expand.grid(s = levels(m$labels), r = levels(m$labels), d = program_names,
                     stringsAsFactors = FALSE)
  out$value <- 0
  if (nrow(cc@LR$LRsig) > 0) {
    cc <- computeCommunProb(cc, type = "truncatedMean", trim = TRIM, distance.use = FALSE,
                            interaction.range = INTERACTION_RANGE, scale.distance = NULL,
                            contact.dependent = TRUE, contact.range = contact_range,
                            nboot = NBOOT, seed.use = SEED)
    cc <- filterCommunication(cc, min.cells = MIN_CELLS)
    cc <- computeCommunProbPathway(cc, thresh = PVAL)
    P <- cc@netP$prob
    for (p in intersect(cc@netP$pathways, program_names)) {
      sel <- out$d == p
      val <- P[cbind(out$s[sel], out$r[sel], p)]
      val[is.na(val)] <- 0
      out$value[sel] <- val
    }
  }
  out$u <- u; out$g <- g
  out
}

tasks <- list()
for (u in sort(unique(obs$unit))) for (g in sort(unique(obs$group))) {
  if (any(obs$unit == u & obs$group == g)) tasks[[length(tasks) + 1]] <- list(u = u, g = g)
}
res <- mclapply(tasks, function(t) tryCatch(subset_scores(t), error = function(e) e),
                mc.cores = jobs, mc.preschedule = FALSE)
errs <- Filter(function(x) inherits(x, "error"), res)
if (length(errs) > 0) stop("CellChat failed on ", length(errs), " subsets; first: ",
                           conditionMessage(errs[[1]]))
long <- do.call(rbind, res)

out_dir <- file.path(scores_root, meta$run, "cellchat")
unlink(out_dir, recursive = TRUE)
dir.create(out_dir, recursive = TRUE)
long$s <- match(long$s, type_names) - 1L
long$r <- match(long$r, type_names) - 1L
long$d <- match(long$d, program_names) - 1L
if (anyNA(long[, c("s", "r", "d", "value")])) stop("unmapped type/program or NA score")
gz <- gzfile(file.path(out_dir, "native_long.csv.gz"), "w")
write.csv(long[, c("u", "g", "s", "r", "d", "value")], gz, row.names = FALSE)
close(gz)
write_json(list(tool = "cellchat", run = meta$run, cache_md5 = meta$md5,
                params = list(MIN_CELLS = MIN_CELLS, NORM_TARGET = NORM_TARGET,
                              INTERACTION_RANGE = INTERACTION_RANGE, TRIM = TRIM, NBOOT = NBOOT,
                              SEED = SEED, PVAL = PVAL, contact_range = contact_range,
                              distance.use = FALSE, do.DE = FALSE, tol = as.list(tol)),
                versions = list(CellChat = as.character(packageVersion("CellChat")),
                                R = R.version.string),
                n_subsets = length(tasks), jobs = jobs,
                runtime_s = as.numeric(difftime(Sys.time(), t0, units = "secs")),
                timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
           file.path(out_dir, "info_r.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
cat("cellchat done", meta$run, length(tasks), "subsets\n")
