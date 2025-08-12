#!/usr/bin/env python3
import argparse, io, json, sys, hashlib, warnings, os
from typing import List, Dict
import numpy as np, pandas as pd, requests
from lifelines.utils import concordance_index
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURES_17 = ["trt","age","sex","ascites","hepato","spiders","edema","bili","chol","albumin","copper","alk.phos","ast","trig","platelet","protime","stage"]

def ensure_dirs():
    os.makedirs("figures", exist_ok=True)

def download_pbc():
    urls = [
        "https://vincentarelbundock.github.io/Rdatasets/csv/survival/pbc.csv",
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbc.csv",
    ]
    last_err = None
    for url in urls:
        try:
            r = requests.get(url, timeout=30); r.raise_for_status()
            raw = r.content
            df = pd.read_csv(io.BytesIO(raw))
            first = df.columns[0].lower()
            if first in ("unnamed: 0","x1","rowname","row.names","rowname","rownames"):
                df = df.drop(columns=df.columns[0])
            if "rownames" in df.columns:
                df = df.drop(columns=["rownames"])
            sha = hashlib.sha256(raw).hexdigest()
            return df, url, sha
        except Exception as e:
            last_err = e
    raise RuntimeError(f"download failed: {last_err}")

def build_pbc276(df: pd.DataFrame):
    cols = ["time","status"] + FEATURES_17
    missing = [c for c in cols if c not in df.columns]
    if missing: raise ValueError(f"missing columns: {missing}")
    sub = df[cols].dropna(subset=cols).copy()
    time = sub["time"].astype(float).to_numpy()
    event = (sub["status"] == 2).astype(int).to_numpy()
    y_lower = time.copy()
    y_upper = np.where(event == 1, time, np.inf)
    X = sub.drop(columns=["time","status"])
    return X, y_lower, y_upper, time, event, sub.shape[0]

def _ohe_kwargs():
    kw = {}
    if "sparse_output" in OneHotEncoder.__init__.__code__.co_varnames:
        kw["sparse_output"] = False
    else:
        kw["sparse"] = False
    kw["handle_unknown"] = "ignore"
    return kw

def fit_preprocess(X_fit: pd.DataFrame, X_transform_list: List[pd.DataFrame]):
    cat_cols = [c for c in X_fit.columns if X_fit[c].dtype == "object"]
    for c in ["trt","stage"]:
        if c in X_fit.columns and c not in cat_cols and X_fit[c].nunique(dropna=True) <= 8:
            X_fit[c] = X_fit[c].astype("category")
            cat_cols.append(c)
            for Xt in X_transform_list:
                if c in Xt.columns: Xt[c] = Xt[c].astype("category")
    num_cols = [c for c in X_fit.columns if c not in cat_cols]
    pre = ColumnTransformer([("cat", OneHotEncoder(**_ohe_kwargs()), cat_cols),
                             ("num", "passthrough", num_cols)])
    Xs = [pre.fit_transform(X_fit)] + [pre.transform(Xt) for Xt in X_transform_list]
    Xs = [np.asarray(X, dtype=np.float32) for X in Xs]
    return Xs, cat_cols, num_cols, pre

def dmatrix_from(X: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray):
    d = xgb.DMatrix(np.asarray(X, dtype=np.float32), missing=np.nan)
    d.set_float_info("label_lower_bound", y_lower.astype(np.float32))
    d.set_float_info("label_upper_bound", y_upper.astype(np.float32))
    return d

def train_xgb_aft(Xtr, yl_tr, yu_tr, params, rounds, seed):
    p = dict(params); p["seed"] = int(seed)
    bst = xgb.train(params=p, dtrain=dmatrix_from(Xtr, yl_tr, yu_tr),
                    num_boost_round=rounds, evals=[(dmatrix_from(Xtr, yl_tr, yu_tr),"train")],
                    verbose_eval=False)
    return bst, p

def predict_mu(bst, X):
    return bst.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32), missing=np.nan)).ravel()

def orient_risk_on_train(mu_tr, t_tr, e_tr):
    c1 = float(concordance_index(event_times=t_tr, predicted_scores=mu_tr, event_observed=e_tr))
    c2 = float(concordance_index(event_times=t_tr, predicted_scores=-mu_tr, event_observed=e_tr))
    return (+1, c1) if c1 >= c2 else (-1, c2)

def cindex(scores, times, events):
    return float(concordance_index(event_times=times, predicted_scores=scores, event_observed=events))

def F_standard(z, dist: str):
    d = (dist or "normal").lower()
    if d == "logistic": return 1.0/(1.0+np.exp(-z))
    if d == "extreme":  return np.exp(-np.exp(-z))
    return norm.cdf(z)

def ibs_ipcw(times_eval, events_eval, mu_eff, eval_times, sigma, aft_dist: str):
    from lifelines import KaplanMeierFitter
    km = KaplanMeierFitter()
    cens = (events_eval == 0).astype(int)
    km.fit(durations=times_eval, event_observed=cens)
    def G(u): 
        g = float(km.predict(u))
        return 1e-6 if (not np.isfinite(g) or g <= 0) else g
    G_T = np.array([G(tt) for tt in times_eval])
    bs = []
    for t in eval_times:
        z = (np.log(np.clip(t, 1e-8, None)) - mu_eff) / sigma
        S_it = 1.0 - F_standard(z, aft_dist)
        m1 = (times_eval <= t) & (events_eval == 1)
        m2 = (times_eval > t)
        part1 = np.where(m1, (1.0 - S_it)**2 / np.maximum(1e-6, G_T), 0.0)
        part2 = np.where(m2, (S_it)**2 / G(t), 0.0)
        bs.append(np.mean(part1 + part2))
    bs = np.asarray(bs, float)
    return float(np.trapz(bs, eval_times) / (eval_times[-1] - eval_times[0])) if len(eval_times)>1 else float(bs[0])

def compute_numeric_stats(X_df: pd.DataFrame, num_cols: List[str]):
    X_num = X_df[num_cols].astype(float).to_numpy()
    means = np.nanmean(X_num, axis=0)
    stds = np.nanstd(X_num, axis=0)
    stds = np.where(stds == 0.0, 1e-8, stds)
    mins = np.nanmin(X_num, axis=0); maxs = np.nanmax(X_num, axis=0)
    return means, stds, mins, maxs

def standardize_num(X_df: pd.DataFrame, num_cols: List[str], means: np.ndarray, stds: np.ndarray):
    return (X_df[num_cols].astype(float).to_numpy() - means) / stds

def unstandardize_num(Z: np.ndarray, means: np.ndarray, stds: np.ndarray):
    return Z * stds + means

def define_concepts_train(X_train_df: pd.DataFrame):
    q75_bili = X_train_df["bili"].astype(float).quantile(0.75)
    q75_alp  = X_train_df["alk.phos"].astype(float).quantile(0.75)
    q75_prot = X_train_df["protime"].astype(float).quantile(0.75)
    q75_age  = X_train_df["age"].astype(float).quantile(0.75)
    q25_alb  = X_train_df["albumin"].astype(float).quantile(0.25)
    c = {}
    c["cholestasis"] = ((X_train_df["bili"].astype(float) >= q75_bili) &
                        (X_train_df["alk.phos"].astype(float) >= q75_alp)).astype(int).to_numpy()
    c["coagulopathy"] = (X_train_df["protime"].astype(float) >= q75_prot).astype(int).to_numpy()
    c["low_albumin"]  = (X_train_df["albumin"].astype(float) <= q25_alb).astype(int).to_numpy()
    c["older_age"]    = (X_train_df["age"].astype(float) >= q75_age).astype(int).to_numpy()
    comp = ((X_train_df["ascites"].astype(float) > 0.5) |
            (X_train_df["edema"].astype(float) > 0.0) |
            (X_train_df["spiders"].astype(float) > 0.5)).astype(int)
    c["clinical_complications"] = comp.to_numpy()
    return c

def train_cav_probes(Z_num_train: np.ndarray, concepts: Dict[str, np.ndarray]):
    cav = {}
    for name, y in concepts.items():
        if y.mean() == 0.0 or y.mean() == 1.0: continue
        lr = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                                solver="liblinear", max_iter=200)
        lr.fit(Z_num_train, y)
        w = lr.coef_.ravel()
        n = np.linalg.norm(w)
        if n == 0.0: continue
        cav[name] = w / n
    return cav

def gen_alpha_grid(h: float):
    return np.array([-5*h, -2*h, -h, -0.5*h, 0.5*h, h, 2*h, 5*h], dtype=float)

def predict_mu_smoothed(bst, pre, X_df, num_cols, means, stds, mins, maxs,
                        sigma=0.04, K=80, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X_df); mu_acc = np.zeros(n, dtype=float)
    Z0 = standardize_num(X_df, num_cols, means, stds)
    for _ in range(K):
        noise = rng.normal(0.0, sigma, size=Z0.shape)
        Zp = Z0 + noise
        Xp_num = np.minimum(np.maximum(unstandardize_num(Zp, means, stds), mins), maxs)
        Xp = X_df.copy(); Xp.loc[:, num_cols] = Xp_num
        Xp_enc = pre.transform(Xp).astype(np.float32)
        mu_acc += predict_mu(bst, Xp_enc)
    return mu_acc / float(K)

def tcav_mu_slope_smoothed(bst, pre, X_val_df, num_cols, means, stds, mins, maxs,
                           w_hat, h=0.02, sigma=0.04, K=80, seed=0):
    rng = np.random.default_rng(seed)
    alphas = gen_alpha_grid(h)
    mu_list = []
    for a in alphas:
        Xs = X_val_df.copy()
        Z0 = standardize_num(Xs, num_cols, means, stds)
        Zp = Z0 + a * w_hat
        Xs.loc[:, num_cols] = np.minimum(np.maximum(unstandardize_num(Zp, means, stds), mins), maxs)
        mu_s = predict_mu_smoothed(bst, pre, Xs, num_cols, means, stds, mins, maxs,
                                   sigma=sigma, K=K, seed=rng.integers(0, 1_000_000))
        mu_list.append(mu_s)
    mu_mat = np.vstack(mu_list)
    A = np.vstack([np.ones_like(alphas), alphas]).T
    slope = np.linalg.pinv(A) @ mu_mat
    return slope[1, :]

def winsorize(x: np.ndarray, p: float = 10.0) -> np.ndarray:
    if len(x) == 0: return x
    lo, hi = np.percentile(x, [p, 100.0 - p]); return np.clip(x, lo, hi)

def trimmed_mean(x: np.ndarray, proportion_to_cut: float = 0.10) -> float:
    if len(x) == 0: return float("nan")
    k = int(np.floor(proportion_to_cut * len(x))); xs = np.sort(x)
    if 2*k >= len(x): return float(np.mean(xs))
    return float(np.mean(xs[k:len(xs)-k]))

def bootstrap_ci(x: np.ndarray, fn, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed); vals = []; n = len(x)
    for _ in range(n_boot):
        samp = x[rng.integers(0, n, size=n)]; vals.append(fn(samp))
    lower, upper = np.percentile(vals, [100*alpha/2.0, 100*(1-alpha/2.0)])
    return float(lower), float(upper)

def plot_validation_metrics(c_list, ibs_list, outpath: str):
    c = np.array(c_list, float)
    ibs = np.array(ibs_list, float)
    fig = plt.figure(figsize=(9,4))
    ax1 = fig.add_subplot(1,2,1)
    ax1.hist(c, bins=10)
    ax1.set_title("C-index across runs")
    ax1.set_xlabel("C-index")
    ax1.set_ylabel("Count")
    ax2 = fig.add_subplot(1,2,2)
    ax2.scatter(c, ibs, s=20)
    ax2.set_title("IBS vs C-index (validation)")
    ax2.set_xlabel("C-index")
    ax2.set_ylabel("IBS")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_tcav_bar(rows: pd.DataFrame, outpath: str):
    order = rows.sort_values("dmu_es").index
    x = np.arange(len(order))
    y = rows.loc[order, "dmu_es"].to_numpy()
    ylo = rows.loc[order, "dmu_es_lo"].to_numpy()
    yhi = rows.loc[order, "dmu_es_hi"].to_numpy()
    labels = rows.loc[order, "concept"].tolist()
    yerr = np.vstack([y - ylo, yhi - y])
    plt.figure(figsize=(9,5))
    plt.bar(x, y, yerr=yerr, capsize=4)
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Δμ / SD(μ)")
    plt.title("Surv-TCAV directional effects (last split)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def parse_args():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--repeats", type=int, default=25)
    ap.add_argument("--val_size", type=float, default=0.20)
    ap.add_argument("--rounds", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--print_ibs", action="store_true", default=True)
    ap.add_argument("--aft_dist", type=str, default="extreme")
    ap.add_argument("--aft_scale", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--max_depth", type=int, default=10)
    ap.add_argument("--min_child_weight", type=float, default=5.0)
    ap.add_argument("--subsample", type=float, default=0.6)
    ap.add_argument("--colsample_bytree", type=float, default=0.6)
    ap.add_argument("--lambda_", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--tcav_trim", type=float, default=0.10)
    ap.add_argument("--tcav_winsor", type=float, default=10.0)
    ap.add_argument("--tcav_boot", type=int, default=1000)
    ap.add_argument("--tcav_h", type=float, default=0.02)
    ap.add_argument("--tcav_sigma", type=float, default=0.04)
    ap.add_argument("--tcav_K", type=int, default=80)
    ap.add_argument("--no_shap", action="store_true")
    ap.add_argument("--fig_validation", type=str, default="figures/validation_metrics.png")
    ap.add_argument("--fig_treeshap", type=str, default="figures/treeshap_summary.png")
    ap.add_argument("--fig_tcav", type=str, default="figures/tcav_bar.png")
    return ap.parse_args()

def main():
    warnings.filterwarnings("ignore")
    ensure_dirs()
    args = parse_args()
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": args.aft_dist,
        "aft_loss_distribution_scale": args.aft_scale,
        "tree_method": "gpu_hist" if args.gpu else "hist",
        "learning_rate": args.lr,
        "max_depth": args.max_depth,
        "min_child_weight": args.min_child_weight,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "lambda": args.lambda_,
        "alpha": args.alpha,
    }

    df_raw, src_url, src_sha = download_pbc()
    X_all, yl_all, yu_all, t_all, e_all, n_rows = build_pbc276(df_raw)
    print(json.dumps({"dataset":"PBC-276","source":src_url,"sha256":src_sha,"n_rows":n_rows,"features":len(FEATURES_17)}, ensure_ascii=False))

    c_vals, ibs_vals = [], []
    last_bst = last_pre = last_train_df = None
    last_num_cols = None; last_num_stats = None

    for i in range(args.repeats):
        seed = args.seed + i
        X_tr, X_va, yl_tr, yl_va, yu_tr, yu_va, t_tr, t_va, e_tr, e_va = train_test_split(
            X_all, yl_all, yu_all, t_all, e_all, test_size=args.val_size,
            random_state=seed, stratify=e_all
        )
        (Xtr, Xva), cat_cols, num_cols, pre = fit_preprocess(X_tr.copy(), [X_va.copy()])
        bst, used = train_xgb_aft(Xtr, yl_tr, yu_tr, params, args.rounds, seed)
        mu_tr = predict_mu(bst, Xtr); mu_va = predict_mu(bst, Xva)
        sign, c_tr_best = orient_risk_on_train(mu_tr, t_tr, e_tr)
        c_va = cindex(sign * mu_va, t_va, e_va); c_vals.append(c_va)
        if args.print_ibs:
            lo, hi = np.percentile(t_va, [10,90])
            grid = np.linspace(max(lo,1e-8), max(hi, lo+1e-3), 50)
            mu_va_eff = -(sign * mu_va)
            ibs_val = ibs_ipcw(t_va, e_va, mu_va_eff, grid,
                               sigma=used["aft_loss_distribution_scale"],
                               aft_dist=used.get("aft_loss_distribution","normal"))
            ibs_vals.append(ibs_val)
            print(f"[run {i+1:02d} seed={seed}] C-index train={c_tr_best:.3f}  val={c_va:.3f} | IBS_val={ibs_val:.3f}")
        else:
            print(f"[run {i+1:02d} seed={seed}] C-index train={c_tr_best:.3f}  val={c_va:.3f}")
        last_bst, last_pre, last_train_df = bst, pre, X_tr.copy()
        last_num_cols = num_cols.copy()
        last_num_stats = compute_numeric_stats(last_train_df, last_num_cols)

    c_mean, c_std = np.mean(c_vals), np.std(c_vals, ddof=1) if len(c_vals)>1 else 0.0
    print("=== FAIR COMPARISON SUMMARY (PBC-276, 25 train/val) ===")
    print(f"C-index (val): {c_mean:.3f} ± {c_std:.3f}")
    if args.print_ibs and ibs_vals:
        print(f"IBS (val):     {np.mean(ibs_vals):.3f} ± {np.std(ibs_vals, ddof=1):.3f}")
    print(f"Params: {json.dumps(params)}  |  rounds={args.rounds}  |  split=80/20  |  repeats={args.repeats}")
    try:
        plot_validation_metrics(c_vals, ibs_vals, args.fig_validation)
    except Exception as e:
        print(f"[warn] validation plot skipped: {e}")

    if not args.no_shap and last_bst is not None:
        try:
            import shap
            Xtrain_enc = last_pre.transform(last_train_df).astype(np.float32)
            cat_trf = last_pre.named_transformers_.get("cat", None)
            try:
                cat_input = last_pre.transformers_[0][2] if len(last_pre.transformers_)>0 else None
                cat_names = list(cat_trf.get_feature_names_out(cat_input)) if (cat_trf is not None and hasattr(cat_trf,"get_feature_names_out")) else []
            except Exception:
                cat_names = []
            feat_names = cat_names + (last_num_cols or [])
            if len(feat_names) != Xtrain_enc.shape[1]:
                feat_names = [f"f{i}" for i in range(Xtrain_enc.shape[1])]
            explainer = shap.TreeExplainer(last_bst)
            shap_values = explainer.shap_values(Xtrain_enc)
            plt.figure(figsize=(9,6))
            shap.summary_plot(shap_values, Xtrain_enc, feature_names=feat_names, show=False)
            plt.tight_layout()
            plt.savefig(args.fig_treeshap, dpi=200)
            plt.close()
            print(f"[info] TreeSHAP saved to {args.fig_treeshap}")
        except Exception as e:
            print(f"[warn] SHAP skipped: {e}")

    print("=== Surv-TCAV (last split) — directional effect on μ ===")
    if last_bst is None or last_pre is None or last_train_df is None:
        print("TCAV skipped"); sys.exit(0)

    concepts = define_concepts_train(last_train_df)
    means, stds, mins, maxs = last_num_stats
    seed_last = args.seed + (args.repeats - 1)
    X_tr_tmp, X_va_last, *_ = train_test_split(X_all, yl_all, yu_all, t_all, e_all,
                                               test_size=args.val_size, random_state=seed_last, stratify=e_all)

    Z_num_train = standardize_num(last_train_df, last_num_cols, means, stds)
    cav_dirs = train_cav_probes(Z_num_train, concepts)

    Xb_val = last_pre.transform(X_va_last).astype(np.float32)
    mu_val_base = predict_mu(last_bst, Xb_val)
    sd_mu_val = float(np.std(mu_val_base, ddof=1)) or 1.0

    rows = []
    for name, w_hat in cav_dirs.items():
        pos_rate = float(concepts[name].mean())
        if pos_rate <= 0.0 or pos_rate >= 1.0:
            print(f"[{name}] skip"); continue
        slope_mu = tcav_mu_slope_smoothed(
            last_bst, last_pre, X_va_last.copy(), last_num_cols, means, stds, mins, maxs,
            w_hat, h=args.tcav_h, sigma=args.tcav_sigma, K=args.tcav_K, seed=seed_last
        )
        slope_mu_w = winsorize(slope_mu, p=args.tcav_winsor)
        dmu = trimmed_mean(slope_mu_w, proportion_to_cut=args.tcav_trim)
        dmu_lo, dmu_hi = bootstrap_ci(slope_mu_w, lambda v: trimmed_mean(v, args.tcav_trim),
                                      n_boot=args.tcav_boot, seed=seed_last)
        dmu_es = dmu / sd_mu_val
        dmu_es_lo, dmu_es_hi = dmu_lo / sd_mu_val, dmu_hi / sd_mu_val
        rows.append({"concept":name,"dmu":dmu,"dmu_lo":dmu_lo,"dmu_hi":dmu_hi,"dmu_es":dmu_es,"dmu_es_lo":dmu_es_lo,"dmu_es_hi":dmu_es_hi,"pos_rate":pos_rate})
        print(f"[TCAV] {name:20s}  h={args.tcav_h:.4f}  σ={args.tcav_sigma:.3f}  K={args.tcav_K}  "
              f"Δμ = {dmu:+.6f} ({dmu_lo:+.6f},{dmu_hi:+.6f})  "
              f"Δμ/SD(μ) = {dmu_es:+.3f} ({dmu_es_lo:+.3f},{dmu_es_hi:+.3f})  "
              f"pos_rate={pos_rate:.2f}")

    try:
        df_tcav = pd.DataFrame(rows)
        if not df_tcav.empty:
            plot_tcav_bar(df_tcav, args.fig_tcav)
            print(f"[info] TCAV bar saved to {args.fig_tcav}")
    except Exception as e:
        print(f"[warn] TCAV plot skipped: {e}")

if __name__ == "__main__":
    main()
