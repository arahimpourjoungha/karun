# E17 reference fits: the same synthetic data sets as precisionwear, fitted by
# established R implementations. Called by e17_r_agreement.py as
#   Rscript e17_reference.R <data_dir> <out_csv>
# Every data set is <case>_<rep>.csv in <data_dir>; the output is a long table
# case, rep, quantity, value with the quantity names used on the Python side.
suppressPackageStartupMessages({
  library(nlme)
  library(lme4)
  library(vars)
  library(psych)
})

args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]
out_csv <- args[2]

rows <- list()
put <- function(case, rep, q, v) {
  rows[[length(rows) + 1]] <<- data.frame(case = case, rep = rep, quantity = q, value = as.numeric(v))
}
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5),
                    check.conv.singular = "ignore")
# The reference side gets every chance to find its optimum: several optimisers,
# and the fit with the highest (restricted) likelihood is kept.
best_lmer <- function(fm, d) {
  fits <- lapply(c("bobyqa", "Nelder_Mead", "nloptwrap"), function(o)
    tryCatch(lmer(fm, data = d, REML = TRUE,
                  control = lmerControl(optimizer = o, check.conv.singular = "ignore",
                                        calc.derivs = FALSE)), error = function(e) NULL))
  fits <- Filter(Negate(is.null), fits)
  fits[[which.max(sapply(fits, function(m) as.numeric(logLik(m))))]]
}
best_lme <- function(...) {
  fits <- lapply(c("optim", "nlminb"), function(o)
    tryCatch(lme(..., control = lmeControl(maxIter = 500, msMaxIter = 500, opt = o)),
             error = function(e) NULL))
  fits <- Filter(Negate(is.null), fits)
  fits[[which.max(sapply(fits, function(m) as.numeric(logLik(m))))]]
}

for (f in sort(list.files(data_dir, pattern = "\\.csv$", full.names = TRUE))) {
  stem <- sub("\\.csv$", "", basename(f))
  case <- sub("_[0-9]+$", "", stem)
  rep <- as.integer(sub("^.*_", "", stem))
  d <- read.csv(f)

  if (case == "lmm_slope") {
    m <- best_lmer(y ~ x + (1 + x | subject), d)
    b <- fixef(m); se <- sqrt(diag(as.matrix(vcov(m)))); vc <- VarCorr(m)$subject
    put(case, rep, "beta_intercept", b[1]); put(case, rep, "beta_x", b[2])
    put(case, rep, "se_intercept", se[1]); put(case, rep, "se_x", se[2])
    put(case, rep, "var_intercept", vc[1, 1]); put(case, rep, "var_x", vc[2, 2])
    put(case, rep, "cov_intercept_x", vc[1, 2]); put(case, rep, "sigma2", sigma(m)^2)
    put(case, rep, "loglik", as.numeric(logLik(m)))

  } else if (case %in% c("lmm_car1", "lmm_ar1")) {
    cor <- if (case == "lmm_car1") corCAR1(form = ~ time | subject) else corAR1(form = ~ order | subject)
    m <- best_lme(y ~ x, random = ~ 1 | subject, correlation = cor, data = d, method = "REML")
    b <- fixef(m); se <- sqrt(diag(vcov(m)))
    put(case, rep, "beta_intercept", b[1]); put(case, rep, "beta_x", b[2])
    put(case, rep, "se_intercept", se[1]); put(case, rep, "se_x", se[2])
    put(case, rep, "var_intercept", as.numeric(getVarCov(m)[1, 1]))
    put(case, rep, "sigma2", m$sigma^2)
    put(case, rep, "rho", coef(m$modelStruct$corStruct, unconstrained = FALSE))
    put(case, rep, "loglik", as.numeric(logLik(m)))

  } else if (case == "gls_hetero") {
    for (meth in c("REML", "ML")) {
      m <- gls(y ~ x, weights = varExp(form = ~ z), data = d, method = meth)
      tag <- tolower(meth)
      b <- coef(m); se <- sqrt(diag(vcov(m)))
      # nlme scales ML standard errors by sqrt(N / (N - p)); put them on the ML scale
      if (meth == "ML") se <- se * sqrt((nrow(d) - length(b)) / nrow(d))
      t <- coef(m$modelStruct$varStruct, unconstrained = FALSE)
      # varExp: sd multiplier exp(t z), so log var = log sigma^2 + 2 t z
      put(case, rep, paste0(tag, "_beta_x"), b[2]); put(case, rep, paste0(tag, "_se_x"), se[2])
      put(case, rep, paste0(tag, "_scale_intercept"), log(m$sigma^2))
      put(case, rep, paste0(tag, "_scale_z"), 2 * t)
      put(case, rep, paste0(tag, "_loglik"), as.numeric(logLik(m)))
    }

  } else if (case == "lmm_hetero") {
    m <- best_lme(y ~ x, random = ~ 1 | subject, weights = varExp(form = ~ z), data = d, method = "ML")
    b <- fixef(m); se <- sqrt(diag(vcov(m)))
    t <- coef(m$modelStruct$varStruct, unconstrained = FALSE)
    put(case, rep, "beta_x", b[2]); put(case, rep, "se_x", se[2])
    put(case, rep, "var_intercept", as.numeric(getVarCov(m)[1, 1]))
    put(case, rep, "scale_intercept", log(m$sigma^2)); put(case, rep, "scale_z", 2 * t)
    put(case, rep, "loglik", as.numeric(logLik(m)))

  } else if (case == "var1") {
    v <- VAR(as.matrix(d[, c("v1", "v2", "v3")]), p = 1, type = "const")
    for (i in 1:3) {
      cf <- coef(v$varresult[[i]]); se <- sqrt(diag(vcov(v$varresult[[i]])))
      for (j in 1:3) {
        put(case, rep, sprintf("coef_%d%d", i, j), cf[j])
        put(case, rep, sprintf("se_%d%d", i, j), se[j])
      }
      put(case, rep, sprintf("intercept_%d", i), cf[4])
    }

  } else if (case == "mlvar") {
    # the design precisionwear builds: lagged predictors centred on the person mean
    for (i in 1:2) {
      d$yy <- d[[paste0("y", i)]]
      for (cor in c("correlated", "independent")) {
        fm <- if (cor == "correlated") yy ~ x1 + x2 + (1 + x1 + x2 | subject)
              else yy ~ x1 + x2 + (1 + x1 + x2 || subject)
        m <- best_lmer(fm, d)
        put(case, rep, sprintf("%s_loglik_%d", cor, i), as.numeric(logLik(m)))
        b <- fixef(m); se <- sqrt(diag(as.matrix(vcov(m))))
        for (j in 1:2) {
          put(case, rep, sprintf("%s_fixed_%d%d", cor, i, j), b[j + 1])
          put(case, rep, sprintf("%s_se_%d%d", cor, i, j), se[j + 1])
        }
      }
    }

  } else if (case == "gtheory") {
    m <- lmer(y ~ 1 + (1 | person) + (1 | person_session) + (1 | element) + (1 | person_element),
              data = d, REML = TRUE, control = ctrl)
    vc <- as.data.frame(VarCorr(m))
    get <- function(g) vc$vcov[vc$grp == g]
    put(case, rep, "var_person", get("person"))
    put(case, rep, "var_personSession", get("person_session"))
    put(case, rep, "var_channel", get("element"))
    put(case, rep, "var_personChannel", get("person_element"))
    put(case, rep, "var_residual", get("Residual"))

  } else if (case == "icc") {
    M <- as.matrix(d)
    put(case, rep, "icc21", ICC(M, lmer = FALSE)$results$ICC[2])
  }
}
write.csv(do.call(rbind, rows), out_csv, row.names = FALSE)
