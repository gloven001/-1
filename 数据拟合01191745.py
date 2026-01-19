# app.py
# -*- coding: utf-8 -*-

import re
import io
import math
import time
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import curve_fit
from scipy.stats import t as t_dist

import streamlit as st


# ======================
# Models
# ======================
def model_single(t, y0, a, b):
    return y0 + a * (1.0 - np.exp(-b * t))

def model_double(t, y0, a1, b1, a2, b2):
    return y0 + a1 * (1.0 - np.exp(-b1 * t)) + a2 * (1.0 - np.exp(-b2 * t))


def model_weibull(t, y0, a, k, n):
    """Cumulative DH Weibull model: y0 + a*(1-exp(-(k*t)^n)).
    NOTE: t should be non-negative (use relative time within a phase).
    """
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    kt = np.maximum(k * t, 0.0)
    return y0 + a * (1.0 - np.exp(-np.power(kt, n)))


# ======================
# Utils
# ======================
def safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(name))

def set_chinese_font():
    plt.rcParams["axes.unicode_minus"] = False
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "PingFang SC", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for f in candidates:
        if f in available:
            plt.rcParams["font.family"] = [f]
            return f
    return None

def r2_rmse(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = np.nan if ss_tot == 0 else 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return r2, rmse, ss_res

def param_ci(popt, pcov, n_obs, alpha=0.05):
    p = len(popt)
    dof = max(int(n_obs - p), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    se = np.sqrt(np.maximum(np.diag(pcov), 0.0))
    lo = popt - tval * se
    hi = popt + tval * se
    return lo, hi, dof

def curve_ci_single(t_grid, popt, pcov, n_obs, alpha=0.05):
    yhat = model_single(t_grid, *popt)
    y0, a, b = popt
    exp_term = np.exp(-b * t_grid)
    J = np.column_stack([
        np.ones_like(t_grid),
        (1.0 - exp_term),
        (a * t_grid * exp_term),
    ])
    var = np.einsum("ij,jk,ik->i", J, pcov, J)
    se = np.sqrt(np.maximum(var, 0.0))
    dof = max(int(n_obs - len(popt)), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    lo = yhat - tval * se
    hi = yhat + tval * se
    return yhat, lo, hi

def curve_ci_double(t_grid, popt, pcov, n_obs, alpha=0.05):
    yhat = model_double(t_grid, *popt)
    y0, a1, b1, a2, b2 = popt
    exp1 = np.exp(-b1 * t_grid)
    exp2 = np.exp(-b2 * t_grid)
    J = np.column_stack([
        np.ones_like(t_grid),
        (1.0 - exp1),
        (a1 * t_grid * exp1),
        (1.0 - exp2),
        (a2 * t_grid * exp2),
    ])
    var = np.einsum("ij,jk,ik->i", J, pcov, J)
    se = np.sqrt(np.maximum(var, 0.0))
    dof = max(int(n_obs - len(popt)), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    lo = yhat - tval * se
    hi = yhat + tval * se
    return yhat, lo, hi



def curve_ci_weibull(t_grid, popt, pcov, n_obs, alpha=0.05):
    """Delta-method CI for Weibull cumulative curve.
    popt = (y0, a, k, n)
    t_grid should be non-negative (relative time).
    """
    yhat = model_weibull(t_grid, *popt)
    y0, a, k, n = popt
    t = np.maximum(np.asarray(t_grid, dtype=float), 0.0)
    kt = np.maximum(k * t, 1e-12)
    z = np.power(kt, n)
    exp_term = np.exp(-z)

    # Jacobian
    dy0 = np.ones_like(t)
    da = (1.0 - exp_term)
    # dz/dk = n*(k*t)^(n-1) * t
    dz_dk = n * np.power(kt, n - 1.0) * t
    dk = a * exp_term * dz_dk
    # dz/dn = (k*t)^n * ln(k*t)
    dz_dn = z * np.log(kt)
    dn = a * exp_term * dz_dn

    J = np.column_stack([dy0, da, dk, dn])
    var = np.einsum('ij,jk,ik->i', J, pcov, J)
    se = np.sqrt(np.maximum(var, 0.0))
    dof = max(int(n_obs - len(popt)), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    lo = yhat - tval * se
    hi = yhat + tval * se
    return yhat, lo, hi


def reorder_fast_slow(popt, pcov):
    # enforce b1>=b2 for interpretability
    y0, a1, b1, a2, b2 = popt
    if b1 >= b2:
        return popt, pcov
    perm = [0, 3, 4, 1, 2]
    return popt[perm], pcov[np.ix_(perm, perm)]

def fig_to_png_bytes(fig, dpi=300):
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    bio.seek(0)
    return bio.getvalue()


# ======================
# Read CSV: wide -> long
# ======================
def read_wide_csv_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    # header is on 2nd row => header=1
    df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", header=1)
    df = df.rename(columns={df.columns[0]: "time"})
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    # keep first continuous block
    if df["time"].isna().any():
        first_nan = df["time"].isna().idxmax()
        df = df.iloc[:first_nan].copy()
    return df

def build_protein_groups(columns):
    cols = list(columns)
    if cols[0] != "time":
        raise ValueError("First column must be 'time'.")
    groups = {}
    i = 1
    while i < len(cols):
        name = str(cols[i])
        if name.strip() != "" and (not name.startswith("Unnamed")):
            if i + 2 >= len(cols):
                raise ValueError(f"Protein '{name}' does not have 3 replicate columns.")
            groups[name] = [cols[i], cols[i + 1], cols[i + 2]]
            i += 3
        else:
            i += 1
    if not groups:
        raise ValueError("No protein groups detected. Check the header format.")
    return groups

def wide_to_long(df_wide: pd.DataFrame) -> pd.DataFrame:
    groups = build_protein_groups(df_wide.columns)
    recs = []
    for protein, rep_cols in groups.items():
        for ridx, c in enumerate(rep_cols, start=1):
            tmp = df_wide[["time", c]].copy()
            tmp = tmp.rename(columns={c: "DH"})
            tmp["protein"] = protein
            tmp["replicate"] = ridx
            recs.append(tmp)
    long_df = pd.concat(recs, ignore_index=True)
    long_df["DH"] = pd.to_numeric(long_df["DH"], errors="coerce")
    long_df = long_df.dropna(subset=["time", "DH"]).reset_index(drop=True)
    return long_df


# ======================
# Fitting
# ======================
def fit_single(x, y, alpha, maxfev=60000):
    y0_0 = float(np.mean(y[x == 0])) if np.any(x == 0) else float(np.min(y))
    a_0 = float(max(np.max(y) - y0_0, 1e-6))
    b_0 = 0.05
    bounds = ([0.0, 0.0, 0.0], [np.inf, np.inf, np.inf])
    popt, pcov = curve_fit(model_single, x, y, p0=[y0_0, a_0, b_0], bounds=bounds, maxfev=maxfev)
    yhat = model_single(x, *popt)
    r2, rmse, ss_res = r2_rmse(y, yhat)
    lo, hi, dof = param_ci(popt, pcov, len(y), alpha=alpha)
    return popt, pcov, lo, hi, dof, r2, rmse

def fit_double(x, y, alpha, a_fracs, b_fast_list, b_slow_list, maxfev=120000):
    y0_0 = float(np.mean(y[x == 0])) if np.any(x == 0) else float(np.min(y))
    amp_total = float(max(np.max(y) - y0_0, 1e-6))
    bounds = ([0.0, 0.0, 0.0, 0.0, 0.0], [np.inf, np.inf, np.inf, np.inf, np.inf])

    best = None
    for frac in a_fracs:
        for bf in b_fast_list:
            for bs in b_slow_list:
                p0 = [y0_0, amp_total * frac, bf, amp_total * (1 - frac), bs]
                try:
                    popt, pcov = curve_fit(model_double, x, y, p0=p0, bounds=bounds, maxfev=maxfev)
                    popt, pcov = reorder_fast_slow(popt, pcov)
                    yhat = model_double(x, *popt)
                    _, _, ss_res = r2_rmse(y, yhat)
                    if (best is None) or (ss_res < best["ss_res"]):
                        best = {"popt": popt, "pcov": pcov, "ss_res": ss_res}
                except Exception:
                    pass

    if best is None:
        raise RuntimeError("Double-phase fit failed for all starting values.")
    popt, pcov = best["popt"], best["pcov"]
    yhat = model_double(x, *popt)
    r2, rmse, _ = r2_rmse(y, yhat)
    lo, hi, dof = param_ci(popt, pcov, len(y), alpha=alpha)
    return popt, pcov, lo, hi, dof, r2, rmse




def fit_weibull(x, y, alpha, k_list, n_list, n_bounds=(0.2, 10.0), maxfev=120000):
    """Fit Weibull cumulative DH: y0 + a*(1-exp(-(k*t)^n)).
    x should be relative time within a phase (start at 0).
    """
    y0_0 = float(np.mean(y[x == 0])) if np.any(x == 0) else float(np.min(y))
    amp_total = float(max(np.max(y) - y0_0, 1e-6))

    bounds = ([0.0, 0.0, 0.0, float(n_bounds[0])], [np.inf, np.inf, np.inf, float(n_bounds[1])])

    best = None
    for k0 in k_list:
        for n0 in n_list:
            p0 = [y0_0, amp_total, float(k0), float(n0)]
            try:
                popt, pcov = curve_fit(model_weibull, x, y, p0=p0, bounds=bounds, maxfev=maxfev)
                yhat = model_weibull(x, *popt)
                _, _, ss_res = r2_rmse(y, yhat)
                if (best is None) or (ss_res < best['ss_res']):
                    best = {'popt': popt, 'pcov': pcov, 'ss_res': ss_res}
            except Exception:
                pass

    if best is None:
        raise RuntimeError('Weibull fit failed for all starting values.')

    popt, pcov = best['popt'], best['pcov']
    yhat = model_weibull(x, *popt)
    r2, rmse, _ = r2_rmse(y, yhat)
    lo, hi, dof = param_ci(popt, pcov, len(y), alpha=alpha)
    return popt, pcov, lo, hi, dof, r2, rmse


# ======================
# Plot (per protein)
# ======================
def base_scatter_mean(ax, df_sub, show_points=True, show_mean=True):
    if show_points:
        ax.scatter(df_sub["time"], df_sub["DH"], s=10, alpha=0.55, color="0.35", label="replicates")
    if show_mean:
        mean_df = df_sub.groupby("time", as_index=False)["DH"].mean()
        ax.plot(mean_df["time"], mean_df["DH"], marker="o", markersize=3.5, linewidth=1.0,
                color="black", label="mean")

def plot_single_fig(df_sub, protein, fit_pack, t_min, t_max, n_grid, alpha, t_shift=0.0, phase_label="0–120 min", show_points=True, show_mean=True):
    popt, pcov, r2, n_obs = fit_pack
    t_grid = np.linspace(t_min, t_max, n_grid)
    t_rel = t_grid - float(t_shift)
    yhat, lo, hi = curve_ci_single(t_rel, popt, pcov, n_obs, alpha=alpha)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base_scatter_mean(ax, df_sub, show_points, show_mean)
    ax.plot(t_grid, yhat, linewidth=2.0, color="tab:blue", label=f"single (R²={r2:.3f})")
    ax.fill_between(t_grid, lo, hi, alpha=0.22, color="tab:blue", linewidth=0)

    ax.set_title(f"{protein} - 单相拟合 ({phase_label})")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("DH")
    ax.set_xlim(t_min, t_max)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, (t_grid, yhat, lo, hi)

def plot_double_fig(df_sub, protein, fit_pack, t_min, t_max, n_grid, alpha, t_shift=0.0, phase_label="0–120 min", show_points=True, show_mean=True):
    popt, pcov, r2, n_obs = fit_pack
    t_grid = np.linspace(t_min, t_max, n_grid)
    t_rel = t_grid - float(t_shift)
    yhat, lo, hi = curve_ci_double(t_rel, popt, pcov, n_obs, alpha=alpha)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base_scatter_mean(ax, df_sub, show_points, show_mean)
    ax.plot(t_grid, yhat, linewidth=2.0, color="tab:orange", label=f"double (R²={r2:.3f})")
    ax.fill_between(t_grid, lo, hi, alpha=0.22, color="tab:orange", linewidth=0)

    ax.set_title(f"{protein} - 双相拟合 ({phase_label})")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("DH")
    ax.set_xlim(t_min, t_max)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, (t_grid, yhat, lo, hi)




def plot_weibull_fig(df_sub, protein, fit_pack, t_min, t_max, n_grid, alpha, t_shift=0.0, phase_label="0–120 min", show_points=True, show_mean=True):
    popt, pcov, r2, n_obs = fit_pack
    t_grid = np.linspace(t_min, t_max, n_grid)
    t_rel = t_grid - float(t_shift)
    yhat, lo, hi = curve_ci_weibull(t_rel, popt, pcov, n_obs, alpha=alpha)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base_scatter_mean(ax, df_sub, show_points, show_mean)
    ax.plot(t_grid, yhat, linewidth=2.0, color="tab:green", label=f"weibull (R²={r2:.3f})")
    ax.fill_between(t_grid, lo, hi, alpha=0.22, color="tab:green", linewidth=0)

    ax.set_title(f"{protein} - Weibull拟合 ({phase_label})")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("DH")
    ax.set_xlim(t_min, t_max)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, (t_grid, yhat, lo, hi)


# ======================
# Plot (summary)
# ======================
def plot_summary_fig(curves_dict, title, t_min, t_max, show_ci=False, model_color=None):
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    for protein, (t_grid, yhat, lo, hi) in curves_dict.items():
        line, = ax.plot(t_grid, yhat, linewidth=1.8, label=protein,
                        color=(model_color.get(protein) if model_color else None))
        if show_ci:
            ax.fill_between(t_grid, lo, hi, alpha=0.12, color=line.get_color(), linewidth=0)
    ax.set_title(title)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("DH (fitted)")
    ax.set_xlim(t_min, t_max)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_group_grid(proteins, plotter_func, ncols=3):
    n = len(proteins)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.6*ncols, 3.4*nrows))
    axes = np.array(axes).reshape(nrows, ncols)

    for i, protein in enumerate(proteins):
        r = i // ncols
        c = i % ncols
        ax = axes[r, c]
        plotter_func(ax, protein)

    for i in range(n, nrows*ncols):
        r = i // ncols
        c = i % ncols
        axes[r, c].axis("off")

    fig.tight_layout()
    return fig


# ======================

# Streamlit App
# ======================
st.set_page_config(page_title="胃期/肠期拟合交互作图", layout="wide")
font_used = set_chinese_font()

st.title("胃期 & 肠期（可选时间段）单相/双相/Weibull 拟合交互作图")

with st.sidebar:
    st.header("1) 数据输入")
    up = st.file_uploader("上传 CSV（童志胜 水解度.csv）", type=["csv"])
    st.caption("要求：每行=时间点；每3列=同一蛋白的3个重复。")

    st.header("2) 选择阶段与时间范围")
    phase = st.radio("阶段", ["胃期(0–120)", "肠期(125–240)"], horizontal=True)
    if phase.startswith("胃期"):
        phase_key = "gastric"
        default_min, default_max = 0.0, 120.0
    else:
        phase_key = "intestinal"
        default_min, default_max = 125.0, 240.0

    t_min = st.number_input("开始(min)", value=default_min, key=f"t_min_{phase_key}")
    t_max = st.number_input("结束(min)", value=default_max, key=f"t_max_{phase_key}")

    st.header("3) 拟合参数")
    alpha = st.number_input("显著性α（95%CI=0.05）", value=0.05, min_value=0.001, max_value=0.2, step=0.01)
    n_grid = st.slider("曲线插值点数", 100, 800, 300, 50)

    st.subheader("模型开关")
    enable_double = st.checkbox("双相指数（两指数）", value=(phase_key == "gastric"))
    enable_weibull = st.checkbox("Weibull（可出现先慢后快/峰值）", value=(phase_key == "intestinal"))

    if enable_double:
        st.subheader("双相多起点搜索（越大越慢）")
        a_fracs = st.multiselect("a分配比例 a_fracs", options=[0.7, 0.6, 0.5, 0.4, 0.3], default=[0.7, 0.5, 0.3])
        b_fast = st.multiselect("快相 b_fast_list", options=[0.30, 0.20, 0.15, 0.10, 0.08, 0.05], default=[0.20, 0.10, 0.05])
        b_slow = st.multiselect("慢相 b_slow_list", options=[0.03, 0.02, 0.015, 0.01, 0.008, 0.005], default=[0.02, 0.01, 0.005])
        maxfev_double = st.number_input("double maxfev", value=120000, step=10000)
    else:
        a_fracs, b_fast, b_slow, maxfev_double = [0.7, 0.5, 0.3], [0.20, 0.10, 0.05], [0.02, 0.01, 0.005], 120000

    if enable_weibull:
        with st.expander("Weibull 多起点 & 约束", expanded=False):
            k_list = st.multiselect("k0 列表", options=[0.005, 0.01, 0.02, 0.03, 0.05, 0.08], default=[0.01, 0.03, 0.05])
            n_list = st.multiselect("n0 列表", options=[0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0], default=[1.0, 1.5, 2.0])
            n_min = st.number_input("n 下界", value=0.2, min_value=0.01, max_value=5.0, step=0.1)
            n_max = st.number_input("n 上界", value=10.0, min_value=1.0, max_value=30.0, step=1.0)
            maxfev_weibull = st.number_input("weibull maxfev", value=120000, step=10000)
    else:
        k_list, n_list, n_min, n_max, maxfev_weibull = [0.01, 0.03, 0.05], [1.0, 1.5, 2.0], 0.2, 10.0, 120000

    st.header("4) 显示/导出")
    show_points = st.checkbox("单蛋白图显示散点(3重复)", value=True)
    show_mean = st.checkbox("单蛋白图显示均值点", value=True)
    summary_show_ci = st.checkbox("汇总图显示CI带（很多蛋白会很糊）", value=False)

    st.divider()
    run_btn = st.button("开始拟合并生成图", type="primary")


if up is None:
    st.info("先在左侧上传 CSV 文件。")
    st.stop()

# Load & parse
try:
    df_wide = read_wide_csv_from_bytes(up.getvalue())
    df_long = wide_to_long(df_wide)
except Exception as e:
    st.error(f"读取/解析CSV失败：{e}")
    st.stop()

# Phase filter
phase_label = f"{phase} min"
t_min_f = float(t_min)
t_max_f = float(t_max)
if t_max_f <= t_min_f:
    st.error("结束时间必须大于开始时间")
    st.stop()

df_phase = df_long[(df_long["time"] >= t_min_f) & (df_long["time"] <= t_max_f)].copy()
proteins_all = sorted(df_phase["protein"].unique().tolist())

if len(proteins_all) == 0:
    st.error("在设定时间范围内没有数据，请检查时间范围或数据。")
    st.stop()

st.caption(f"已识别蛋白数量：{len(proteins_all)}；字体：{font_used if font_used else '未找到中文字体(可能会方块)'}")

# Session state storage
if "fits_done" not in st.session_state:
    st.session_state.fits_done = False
if "cache_key" not in st.session_state:
    st.session_state.cache_key = None
if "fit_cache" not in st.session_state:
    st.session_state.fit_cache = {}  # protein -> dict(model)
if "curves" not in st.session_state:
    st.session_state.curves = {}  # model -> dict(protein -> curve)
if "tables" not in st.session_state:
    st.session_state.tables = {}


def make_cache_key():
    # key should change when inputs change
    return (
        phase_key,
        round(t_min_f, 6),
        round(t_max_f, 6),
        round(float(alpha), 6),
        int(n_grid),
        bool(enable_double),
        bool(enable_weibull),
        tuple(a_fracs),
        tuple(b_fast),
        tuple(b_slow),
        int(maxfev_double),
        tuple(k_list),
        tuple(n_list),
        round(float(n_min), 6),
        round(float(n_max), 6),
        int(maxfev_weibull),
        # basic file signature
        len(up.getvalue()),
    )


cache_key = make_cache_key()
if st.session_state.cache_key != cache_key:
    st.session_state.fits_done = False


def do_fitting():
    progress = st.progress(0.0, text="拟合中...")
    r2_rows, single_rows, double_rows, weibull_rows = [], [], [], []
    fit_cache = {}
    curves = {"single": {}, "double": {}, "weibull": {}}

    # distinct colors for summary
    cmap = plt.get_cmap("tab20")
    color_map = {p: cmap(i % 20) for i, p in enumerate(proteins_all)}

    t0 = time.perf_counter()
    t_shift = t_min_f  # use phase start as 0 for fitting

    for i, protein in enumerate(proteins_all, 1):
        sub = df_phase[df_phase["protein"] == protein].copy()
        x_abs = sub["time"].to_numpy(float)
        x = x_abs - t_shift  # relative time (start at 0)
        y = sub["DH"].to_numpy(float)
        n_obs = len(y)

        fit_cache[protein] = {}

        # single
        popt_s, pcov_s, lo_s, hi_s, dof_s, r2_s, rmse_s = fit_single(x, y, alpha=float(alpha))
        fit_pack_s = (popt_s, pcov_s, r2_s, n_obs)
        fit_cache[protein]["single"] = fit_pack_s

        # curves for summary
        t_grid_abs = np.linspace(t_min_f, t_max_f, int(n_grid))
        t_grid_rel = t_grid_abs - t_shift
        yhat_s, lo_curve_s, hi_curve_s = curve_ci_single(t_grid_rel, popt_s, pcov_s, n_obs, alpha=float(alpha))
        curves["single"][protein] = (t_grid_abs, yhat_s, lo_curve_s, hi_curve_s)

        r2_row = {
            "protein": protein,
            "n_obs": n_obs,
            "R2_single": r2_s,
            "RMSE_single": rmse_s,
        }

        single_rows.append({
            "protein": protein, "n_obs": n_obs, "dof": dof_s,
            "y0": popt_s[0], "y0_ci_lo": lo_s[0], "y0_ci_hi": hi_s[0],
            "a": popt_s[1],  "a_ci_lo":  lo_s[1], "a_ci_hi":  hi_s[1],
            "b": popt_s[2],  "b_ci_lo":  lo_s[2], "b_ci_hi":  hi_s[2],
        })

        # double (optional)
        if enable_double:
            popt_d, pcov_d, lo_d, hi_d, dof_d, r2_d, rmse_d = fit_double(
                x, y, alpha=float(alpha),
                a_fracs=a_fracs, b_fast_list=b_fast, b_slow_list=b_slow, maxfev=int(maxfev_double)
            )
            fit_pack_d = (popt_d, pcov_d, r2_d, n_obs)
            fit_cache[protein]["double"] = fit_pack_d

            yhat_d, lo_curve_d, hi_curve_d = curve_ci_double(t_grid_rel, popt_d, pcov_d, n_obs, alpha=float(alpha))
            curves["double"][protein] = (t_grid_abs, yhat_d, lo_curve_d, hi_curve_d)

            r2_row.update({"R2_double": r2_d, "RMSE_double": rmse_d})
            double_rows.append({
                "protein": protein, "n_obs": n_obs, "dof": dof_d,
                "y0": popt_d[0], "y0_ci_lo": lo_d[0], "y0_ci_hi": hi_d[0],
                "a1": popt_d[1], "a1_ci_lo": lo_d[1], "a1_ci_hi": hi_d[1],
                "b1": popt_d[2], "b1_ci_lo": lo_d[2], "b1_ci_hi": hi_d[2],
                "a2": popt_d[3], "a2_ci_lo": lo_d[3], "a2_ci_hi": hi_d[3],
                "b2": popt_d[4], "b2_ci_lo": lo_d[4], "b2_ci_hi": hi_d[4],
            })

        # weibull (optional)
        if enable_weibull:
            popt_w, pcov_w, lo_w, hi_w, dof_w, r2_w, rmse_w = fit_weibull(
                x, y, alpha=float(alpha),
                k_list=k_list, n_list=n_list, n_bounds=(float(n_min), float(n_max)), maxfev=int(maxfev_weibull)
            )
            fit_pack_w = (popt_w, pcov_w, r2_w, n_obs)
            fit_cache[protein]["weibull"] = fit_pack_w

            yhat_w, lo_curve_w, hi_curve_w = curve_ci_weibull(t_grid_rel, popt_w, pcov_w, n_obs, alpha=float(alpha))
            curves["weibull"][protein] = (t_grid_abs, yhat_w, lo_curve_w, hi_curve_w)

            r2_row.update({"R2_weibull": r2_w, "RMSE_weibull": rmse_w})
            weibull_rows.append({
                "protein": protein, "n_obs": n_obs, "dof": dof_w,
                "y0": popt_w[0], "y0_ci_lo": lo_w[0], "y0_ci_hi": hi_w[0],
                "a": popt_w[1],  "a_ci_lo":  lo_w[1], "a_ci_hi":  hi_w[1],
                "k": popt_w[2],  "k_ci_lo":  lo_w[2], "k_ci_hi":  hi_w[2],
                "n": popt_w[3],  "n_ci_lo":  lo_w[3], "n_ci_hi":  hi_w[3],
            })

        r2_rows.append(r2_row)
        progress.progress(i / len(proteins_all), text=f"拟合中... {i}/{len(proteins_all)}：{protein}")

    progress.empty()

    df_r2 = pd.DataFrame(r2_rows).sort_values("protein")
    df_s = pd.DataFrame(single_rows).sort_values("protein")
    df_d = pd.DataFrame(double_rows).sort_values("protein") if enable_double else None
    df_w = pd.DataFrame(weibull_rows).sort_values("protein") if enable_weibull else None

    st.session_state.fit_cache = fit_cache
    st.session_state.curves = curves
    st.session_state.tables = {"r2": df_r2, "single": df_s, "double": df_d, "weibull": df_w, "color_map": color_map}
    st.session_state.fits_done = True
    st.session_state.cache_key = cache_key

    st.success(f"拟合完成，用时 {time.perf_counter() - t0:.2f}s")


if run_btn or (not st.session_state.fits_done):
    with st.spinner("正在拟合（双相/Weibull 可能较慢）..."):
        do_fitting()

# =====================
# UI Tabs
# =====================
models_available = ["单相"]
if enable_double:
    models_available.append("双相")
if enable_weibull:
    models_available.append("Weibull")


tab1, tab2, tab3 = st.tabs(["单蛋白图（可下载）", "自选组图合成（可下载）", "结果表（R²/CI，可下载）"])

with tab1:
    st.subheader(f"单蛋白拟合（{phase_label}）")

    colA, colB = st.columns([1, 2])
    with colA:
        model_choice = st.radio("选择模型图类型", models_available, horizontal=True)
        chosen = st.multiselect("选择要查看的蛋白（可多选）", proteins_all, default=proteins_all[:min(6, len(proteins_all))])
        st.caption("提示：蛋白很多时，先少选几个，后面再换。")

    with colB:
        if not chosen:
            st.info("请在左侧选择至少一个蛋白。")
        else:
            want_zip = st.checkbox("把当前选择的图打包成ZIP下载", value=False)

            zip_bytes = io.BytesIO()
            zf = zipfile.ZipFile(zip_bytes, mode="w", compression=zipfile.ZIP_DEFLATED)

            for protein in chosen:
                sub = df_phase[df_phase["protein"] == protein].copy()
                pack = st.session_state.fit_cache[protein]

                if model_choice == "单相":
                    fit_pack = pack["single"]
                    fig, _ = plot_single_fig(sub, protein, fit_pack, t_min_f, t_max_f, int(n_grid), float(alpha),
                                            t_shift=t_min_f, phase_label=phase_label, show_points=show_points, show_mean=show_mean)
                    png = fig_to_png_bytes(fig)
                    fname = f"{safe_filename(protein)}_{phase_key}_single.png"

                elif model_choice == "双相":
                    fit_pack = pack["double"]
                    fig, _ = plot_double_fig(sub, protein, fit_pack, t_min_f, t_max_f, int(n_grid), float(alpha),
                                            t_shift=t_min_f, phase_label=phase_label, show_points=show_points, show_mean=show_mean)
                    png = fig_to_png_bytes(fig)
                    fname = f"{safe_filename(protein)}_{phase_key}_double.png"

                else:
                    fit_pack = pack["weibull"]
                    fig, _ = plot_weibull_fig(sub, protein, fit_pack, t_min_f, t_max_f, int(n_grid), float(alpha),
                                             t_shift=t_min_f, phase_label=phase_label, show_points=show_points, show_mean=show_mean)
                    png = fig_to_png_bytes(fig)
                    fname = f"{safe_filename(protein)}_{phase_key}_weibull.png"

                st.image(png, caption=f"{protein} - {model_choice} - {phase_label}", use_container_width=True)
                st.download_button(
                    label=f"下载：{protein}（{model_choice}图）",
                    data=png,
                    file_name=fname,
                    mime="image/png"
                )

                if want_zip:
                    zf.writestr(fname, png)

                st.divider()

            if want_zip:
                zf.close()
                zip_bytes.seek(0)
                st.download_button(
                    "下载当前选择的图（ZIP）",
                    data=zip_bytes.getvalue(),
                    file_name=f"selected_{phase_key}_{model_choice}.zip",
                    mime="application/zip"
                )

with tab2:
    st.subheader("自选组图：勾选蛋白 → 生成 grid 组图 → 下载")

    c1, c2 = st.columns([1, 2])
    with c1:
        grid_model = st.radio("组图类型", models_available, horizontal=True)
        grid_proteins = st.multiselect("选择要合成组图的蛋白", proteins_all, default=proteins_all[:min(8, len(proteins_all))])
        ncols = st.slider("组图列数 ncols", 2, 6, 4, 1)
        st.caption("组图会按选择顺序排列。")

    with c2:
        if not grid_proteins:
            st.info("请选择至少一个蛋白。")
        else:
            def plotter(ax, protein):
                sub = df_phase[df_phase["protein"] == protein].copy()
                base_scatter_mean(ax, sub, show_points, show_mean)

                t_grid_abs = np.linspace(t_min_f, t_max_f, int(n_grid))
                t_grid_rel = t_grid_abs - t_min_f

                if grid_model == "单相":
                    popt, pcov, r2, n_obs = st.session_state.fit_cache[protein]["single"]
                    yhat, lo, hi = curve_ci_single(t_grid_rel, popt, pcov, n_obs, alpha=float(alpha))
                    ax.plot(t_grid_abs, yhat, linewidth=2.0, color="tab:blue")
                    ax.fill_between(t_grid_abs, lo, hi, alpha=0.22, color="tab:blue", linewidth=0)
                elif grid_model == "双相":
                    popt, pcov, r2, n_obs = st.session_state.fit_cache[protein]["double"]
                    yhat, lo, hi = curve_ci_double(t_grid_rel, popt, pcov, n_obs, alpha=float(alpha))
                    ax.plot(t_grid_abs, yhat, linewidth=2.0, color="tab:orange")
                    ax.fill_between(t_grid_abs, lo, hi, alpha=0.22, color="tab:orange", linewidth=0)
                else:
                    popt, pcov, r2, n_obs = st.session_state.fit_cache[protein]["weibull"]
                    yhat, lo, hi = curve_ci_weibull(t_grid_rel, popt, pcov, n_obs, alpha=float(alpha))
                    ax.plot(t_grid_abs, yhat, linewidth=2.0, color="tab:green")
                    ax.fill_between(t_grid_abs, lo, hi, alpha=0.22, color="tab:green", linewidth=0)

                ax.set_title(protein, fontsize=10)
                ax.set_xlim(t_min_f, t_max_f)
                ax.grid(alpha=0.25)

            fig = plot_group_grid(grid_proteins, plotter_func=plotter, ncols=int(ncols))
            png = fig_to_png_bytes(fig)

            st.image(png, caption=f"{grid_model} 组图（{phase_label}, n={len(grid_proteins)}）", use_container_width=True)
            st.download_button(
                "下载组图 PNG",
                data=png,
                file_name=f"group_{phase_key}_{grid_model}_{len(grid_proteins)}.png",
                mime="image/png"
            )

with tab3:
    st.subheader("结果表：R² & 参数95%CI（可下载 CSV）")

    df_r2 = st.session_state.tables["r2"]
    df_s = st.session_state.tables["single"]
    df_d = st.session_state.tables["double"]
    df_w = st.session_state.tables["weibull"]
    color_map = st.session_state.tables["color_map"]

    st.markdown("### R² 对比")
    st.dataframe(df_r2, use_container_width=True)

    st.markdown("### 单相参数 + 95%CI")
    st.dataframe(df_s, use_container_width=True)

    if enable_double and df_d is not None:
        st.markdown("### 双相参数 + 95%CI")
        st.dataframe(df_d, use_container_width=True)

    if enable_weibull and df_w is not None:
        st.markdown("### Weibull 参数 + 95%CI")
        st.dataframe(df_w, use_container_width=True)

    def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.download_button("下载 R2 CSV", data=df_to_csv_bytes(df_r2), file_name=f"{phase_key}_R2_comparison.csv", mime="text/csv")
    with c2:
        st.download_button("下载 单相参数CI CSV", data=df_to_csv_bytes(df_s), file_name=f"{phase_key}_single_params_CI.csv", mime="text/csv")
    with c3:
        if enable_double and df_d is not None:
            st.download_button("下载 双相参数CI CSV", data=df_to_csv_bytes(df_d), file_name=f"{phase_key}_double_params_CI.csv", mime="text/csv")
    with c4:
        if enable_weibull and df_w is not None:
            st.download_button("下载 Weibull参数CI CSV", data=df_to_csv_bytes(df_w), file_name=f"{phase_key}_weibull_params_CI.csv", mime="text/csv")

    st.divider()
    st.markdown("### 汇总曲线图（可下载）")

    # render summary plots for enabled models
    model_blocks = []
    model_blocks.append(("single", "单相", "summary_single"))
    if enable_double:
        model_blocks.append(("double", "双相", "summary_double"))
    if enable_weibull:
        model_blocks.append(("weibull", "Weibull", "summary_weibull"))

    cols = st.columns(len(model_blocks))
    for col, (mkey, mname, fname_key) in zip(cols, model_blocks):
        with col:
            fig_sum = plot_summary_fig(
                st.session_state.curves[mkey],
                title=f"{phase_label} {mname} 拟合曲线汇总",
                t_min=t_min_f, t_max=t_max_f,
                show_ci=summary_show_ci,
                model_color=color_map
            )
            png = fig_to_png_bytes(fig_sum)
            st.image(png, use_container_width=True)
            st.download_button(
                f"下载：汇总{mname} PNG",
                data=png,
                file_name=f"{phase_key}_{fname_key}_all.png",
                mime="image/png"
            )
